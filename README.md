# Company Documents Assistant Agent

A document-grounded RAG pipeline that answers questions about company documents, traces every claim to the exact sentence or table row it came from, and blocks any answer that cannot be verified against the source material.

---

## How it works

The system is a six-stage pipeline. Each stage is a standalone module; they communicate through plain Python objects and a shared `config.yaml`. The chat interface in `app.py` wires them together at runtime.

### Stage 1 — PDF Parsing (`stage1_parse.py`)

Uses [Docling](https://github.com/DS4SD/docling) to extract structured content from PDFs. Unlike simple text extraction, Docling reconstructs table row/column structure as Markdown pipe tables, preserving the relationship between headers and data cells. This matters because financial data lives in tables, and a flattened row loses its meaning.

Three parsing modes are available via `config.yaml`:

```yaml
parsing:
  mode: "standard"   # fast, text-layer PDFs
  # mode: "vlm"      # SmolDocling-256M, better for complex layouts
  # mode: "glmocr"   # GLM-OCR, for scanned/image PDFs
```

Output is a JSON file per document containing page-level text blocks and table objects.

### Stage 2 — Chunking (`stage2_chunk.py`)

Converts parsed output into retrieval chunks. Two rules govern this:

**Tables are atomic.** A table is never split across chunks regardless of size. Splitting a table breaks the relationship between a header row and its data — the LLM can no longer read the row correctly. Each table is one chunk.

**Text uses token-aware sliding windows.** Text blocks are split at sentence boundaries with a configurable overlap (`overlap_tokens` in `config.yaml`) so that context at chunk boundaries is not lost.

Every chunk is prefixed with a spatial label before indexing:

```
Page 36 | Section: RESULTS OF OPERATIONS | Type: table
```

This prefix — attached to every chunk's stored content — gives the LLM structural context and makes citation parsing reliable. When the model writes `[Source: report.pdf, Page 36]`, the provenance system can match it to the exact chunk.

### Stage 3 — Indexing (`stage3_index.py`)

Builds two parallel indexes:

- **Dense index**: bge-m3 embeddings stored in ChromaDB. bge-m3 (XLM-RoBERTa base) handles multi-lingual and financial vocabulary better than general-purpose encoders.
- **BM25 index**: keyword index stored alongside ChromaDB as a pickle file. BM25 catches exact financial terms (`$4.2B`, `Q3 2024`, department names) that dense embeddings may under-weight.

Financial notation is normalised before BM25 indexing — `FY2023 → fiscal 2023`, `Q1 → first quarter`, `$5B → 5 billion` — so queries and documents use the same surface form.

### Stage 4 — Retrieval (`stage4_retrieve.py`)

For each question, retrieval runs in four steps:

1. **Dense + BM25 retrieval**: Both indexes return their top-K candidates independently.
2. **Reciprocal Rank Fusion (RRF)**: The two ranked lists are merged. RRF assigns each candidate a score of `1/(k + rank)` per list and sums them, promoting items that rank well in both. This is more robust than score-based fusion because it is scale-invariant.
3. **Cross-encoder reranking**: `ms-marco-MiniLM-L-6-v2` re-scores the fused pool by reading each `(question, chunk)` pair together, giving it access to the full chunk text rather than just an embedding distance.
4. **Forced section pinning**: Critical financial statement tables (income statement, balance sheet, cash flows, segment breakdowns) are identified by keyword matching against the question and injected into the final context regardless of cross-encoder score. This is necessary because cross-encoders trained on web Q&A systematically rank prose above Markdown pipe tables, even when the table is the correct answer.

```python
# stage4_retrieve.py — pinning logic
pinned   = [c for c in ranked_with_score if c["id"] in forced_ids]
unpinned = [c for c in ranked_with_score if c["id"] not in forced_ids]
remaining_k = max(0, self.top_k_rerank - len(pinned))
regular     = _diverse_select(unpinned, k=remaining_k, max_per_page=2)
results     = pinned + regular
```

A diversity filter caps the contribution of any single page at 2 chunks, preventing the final context from being dominated by overlapping fragments from one dense section.

### Stage 5 — Answer Generation (`stage5_answer.py`)

The retrieved chunks are assembled into a context block and passed to an LLM with a strict system prompt. The prompt enforces:

- Every factual claim must be followed immediately by `[Source: filename, Page N]`
- No arithmetic workings shown — state the result and its meaning only
- Answer only what the retrieved excerpts directly support; silently omit unanswerable parts
- Use the exact refusal phrase if nothing in the question can be answered

Four LLM providers are supported and swappable via `config.yaml`:

| Provider | Notes |
|---|---|
| `groq` | Groq cloud API. Fast inference, free tier available. Requires `GROQ_API_KEY`. |
| `claude` | Anthropic API. Requires `ANTHROPIC_API_KEY`. |
| `huggingface_api` | HuggingFace Serverless Inference. Requires `HF_TOKEN`. |
| `local` | Local model via `transformers`. Requires `HF_TOKEN` for gated models. |

To switch providers, change one line in `config.yaml`:
```yaml
llm:
  provider: "groq"   # change to "claude", "huggingface_api", or "local"
```

### Stage 6 — Provenance (`stage6_provenance.py`)

The LLM's answer is parsed for inline citations. Each citation is resolved back to the source chunk, and an evidence span is extracted — the specific sentence or table row most likely to have grounded the claim.

**For text chunks**: the span is the sentence with the highest key-term overlap with the cited claim, after normalising financial notation (`$51.2B → 51200`, removing commas from large numbers).

**For table chunks**: the span is the data row with the highest overlap. The position label `Row N of M` is computed and surfaced in the UI.

Groundedness is scored as the overlap ratio between the claim's key terms and the extracted span's terms. This is shown as a three-level rubric rather than a raw percentage — raw percentages carry false precision given the approximate nature of term matching:

- 🟢 **High** — score ≥ 0.70
- 🟡 **Medium** — score 0.35–0.69
- 🔴 **Low** — score < 0.35

### Chat UI (`app.py`)

Built on [Chainlit](https://chainlit.io). For each question:

1. Retrieved sections are listed in a collapsible step with page numbers.
2. The answer is displayed as clean prose (citations stripped from display text).
3. Each cited source opens as a side panel showing the exact passage, its position in the document, and the groundedness rating.
4. A **Reasoning** panel shows which sources contributed which claims and how they combine.
5. **Provenance gate**: if the LLM's answer contains zero traceable citations, the response is blocked and the user is told the answer could not be verified.
6. **Nearest match fallback**: if the LLM returns a refusal but relevant document sections were retrieved, the closest contextually relevant passage is shown with a match score — distinguishing "topic exists but specific answer not found" from "topic is entirely out of scope."
7. **Context switch detection**: consecutive questions are compared by their retrieved (page, section) sets. Zero overlap triggers a context-shift notice.

---

## Setup

```bash
pip install -r requirements.txt
```

**API key required.** Set one of the following depending on the provider configured in `config.yaml`:

```bash
export GROQ_API_KEY=...          # for provider: groq
export ANTHROPIC_API_KEY=...     # for provider: claude
export HF_TOKEN=...              # for provider: huggingface_api or local
```

### Adding documents

Drop PDF files into the `documents/` folder. This is the only input the pipeline reads from. Any PDF — annual reports, earnings releases, internal memos — works without configuration changes.

```
documents/
├── company_annual_report_2024.pdf
├── earnings_q3_2024.pdf
└── ...
```

Run the ingestion pipeline once per document set:

```bash
python -m src.stage1_parse
python -m src.stage3_index
```

Then start the chat interface:

```bash
GROQ_API_KEY=your_key chainlit run app.py
```

To replace the index with a new document set, delete `chroma_db/` and `parsed/` and re-run.

### Example — Nike 10-K

A sample document is included in `sample_docs/`. To test with it:

```bash
cp sample_docs/nike_10k_2023.pdf documents/
python -m src.stage1_parse
python -m src.stage3_index
GROQ_API_KEY=your_key chainlit run app.py
```

Try questions like:
- *"What was Nike's total revenue for fiscal 2023?"*
- *"What are the key risks in Nike's international operations?"*
- *"What was Nike's cash flow from operations?"*

Run the evaluation suite against the Nike document:
```bash
GROQ_API_KEY=your_key python -m tests.test_nike_10k --skip-ingest
```

---

## Design Choices

**Atomic tables.** Tables are never split across chunks. A split table loses column context — the LLM reads a row of numbers without knowing what they represent. Keeping each table as a single chunk is the simplest way to preserve this structure.

**Forced section pinning.** Cross-encoders trained on web Q&A corpora (like ms-marco-MiniLM) systematically rank fluent narrative text above sparse Markdown tables, even when the table is the direct answer. Rather than fine-tune the cross-encoder, financial statement sections are identified by keyword matching and pinned into the final context regardless of reranker score. This is a deliberate trade-off: lower generality in exchange for reliable financial table retrieval.

**Hybrid retrieval.** Dense retrieval handles semantic similarity but misses exact financial notation (`$52.3B`, `Q3`). BM25 catches exact terms but misses paraphrases. RRF combines both without needing to calibrate score scales.

**Inline citations over post-hoc grounding.** The LLM is instructed to cite every claim inline as it generates the answer. This is more reliable than asking the model to attribute claims after the fact, because the citation intent is coupled to the generation of the claim rather than being a separate recall step.

**Provenance gate.** Any answer with zero traceable citations is blocked, not shown. An unverified answer in an enterprise document context is worse than no answer — it creates a false impression of grounded information.

**Swappable LLM providers.** The answer generation stage is decoupled from any specific provider. The system prompt and citation format are identical across all providers. Switching requires one line in `config.yaml`.

---

## Assumptions

**High-level:**
- The question and the answer both exist within the indexed document set. The system does not fetch external information.
- Users are asking factual questions about the documents, not requesting synthesis, opinion, or comparison against external benchmarks.
- The documents are in English. BM25 tokenisation and number normalisation are English-specific.

**Implementation-level:**
- PDFs have a searchable text layer. Scanned-only PDFs require `mode: vlm` or `mode: glmocr` in `config.yaml`.
- Section heading structure in the documents is consistent enough for forced pinning to work. The keyword-to-section mapping in `_FINANCIAL_SECTION_LOOKUP` (`stage4_retrieve.py`) targets standard financial report section names.
- LLM responses follow the citation format specified in the system prompt. The provenance system parses `[Source: filename, Page N]` literals. Models that deviate from this format will produce answers that fail the provenance gate.
- The index is static during a session. Documents added after indexing are not visible until `stage3_index.py` is re-run.
- A single `chroma_db/` and `bm25_index.pkl` pair serves all documents. Multi-tenant isolation is not implemented.

---

## Limitations

**Groundedness scoring is approximate.** Span matching uses key-term overlap after number normalisation. A claim that paraphrases the source using synonyms not present verbatim in the chunk will score low even if it is correct. The rubric (High / Medium / Low) is intended to signal "check this" rather than to certify correctness.

**Forced pinning requires maintained mappings.** `_FINANCIAL_SECTION_LOOKUP` maps query keywords to expected section name substrings. Documents with non-standard section naming (e.g., a company that calls its income statement "Consolidated P&L") will not benefit from forced pinning and may miss critical tables. The mapping must be extended for each new document type.

**Cross-encoder is domain-general.** ms-marco-MiniLM is trained on web search data. Its scoring on financial tables, legal clauses, and domain-specific prose is weaker than its scoring on plain-English Q&A. The table score boost (`2.0×`) and forced pinning partially compensate for this but do not eliminate the gap.

**Small models struggle with derived quantities.** When the answer requires combining numbers from two rows or computing a ratio, a smaller model (8B parameters) may produce an incorrect result even when both source numbers are in context. Switching to a larger model via `config.yaml` improves this without changing any pipeline code.

**Multi-document provenance deduplication.** When the same claim appears in two documents, the provenance system deduplicates evidence cards by `chunk_id`. Across documents with overlapping content, this may suppress a second valid evidence card for the same claim.

---

## File Structure

```
.
├── app.py                    # Chainlit chat interface
├── config.yaml               # All pipeline parameters
├── requirements.txt
├── chainlit.md               # Chat welcome screen
├── src/
│   ├── stage1_parse.py       # PDF → structured JSON (Docling)
│   ├── stage2_chunk.py       # JSON → retrieval chunks with spatial prefix
│   ├── stage3_index.py       # Chunks → ChromaDB + BM25 index
│   ├── stage4_retrieve.py    # Hybrid retrieval + reranking + forced pinning
│   ├── stage5_answer.py      # LLM answer generation (swappable providers)
│   └── stage6_provenance.py  # Span-level evidence extraction + groundedness
├── tests/
│   └── test_nike_10k.py      # Evaluation suite (Nike 10-K, 14 questions)
├── sample_docs/
│   └── nike_10k_2023.pdf     # Sample document for testing
└── documents/                # ← place your PDFs here
```
