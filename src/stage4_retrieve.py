"""
Stage 4 — Hybrid Retrieval + Cross-Encoder Re-ranking
======================================================
Given a natural-language question, retrieves the most relevant chunks by:

  1. Dense retrieval   — cosine similarity via ChromaDB (bge-m3 embeddings)
  2. BM25 retrieval    — keyword/exact-match via rank-bm25 (good for financial
                         figures like "$4.2B", "Q3 2024", department names)
  3. Score fusion      — Reciprocal Rank Fusion (RRF) merges both ranked lists
  4. Cross-encoder     — ms-marco-MiniLM-L-6-v2 re-ranks the fused top-K
                         to pick the most answer-containing chunks

Returns top-N chunks with their metadata for Stage 5 context assembly.
"""

from __future__ import annotations

import json
import logging
import pickle
import re
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


# ── Query normalization (mirrors stage3_index._normalize_financial) ───────────

def _normalize_query(text: str) -> str:
    """Normalize financial notation in queries before BM25 search.

    Mirrors the normalization applied at index time so queries like
    'net income FY2023' match the index's 'fiscal 2023' tokens.
    """
    import re
    text = re.sub(r"\bFY\s?(\d{4})\b", r"fiscal \1", text, flags=re.I)
    text = re.sub(r"\bFY\s?(\d{2})\b", lambda m: f"fiscal 20{m.group(1)}", text, flags=re.I)
    _quarters = {"1": "first", "2": "second", "3": "third", "4": "fourth"}
    text = re.sub(r"\bQ([1-4])\b", lambda m: f"{_quarters[m.group(1)]} quarter", text, flags=re.I)
    return text


# ── Financial keyword → required section mapping ─────────────────────────────
# Ensures critical financial statement tables are always surfaced for relevant
# questions, even when BM25/dense retrieval prefers narrative text chunks.

_FINANCIAL_SECTION_LOOKUP: list[tuple[set[str], set[str]]] = [
    # (query keywords — any must match, required section substrings — any must match)
    ({"net income", "earnings per share", "diluted", "income tax"},
     {"RESULTS OF OPERATIONS", "CONSOLIDATED STATEMENTS OF COMPREHENSIVE"}),
    ({"total assets", "total liabilities", "balance sheet", "shareholders equity",
      "stockholders equity"},
     {"CONSOLIDATED BALANCE SHEETS"}),
    ({"cash flow", "operating activities", "capital expenditure", "capex", "free cash"},
     {"CASH FLOW ACTIVITY", "CONSOLIDATED STATEMENTS OF CASH FLOWS"}),
    ({"revenue by", "geographic segment", "north america", "emea", "greater china",
      "asia pacific", "apla", "operating segment"},
     {"OPERATING SEGMENTS", "REVENUES"}),
]


def _find_forced_sections(query: str, chunk_store: dict) -> list[dict]:
    """Return chunks that must be included based on financial keyword matches."""
    q_lower = query.lower()
    required_sections: set[str] = set()

    for kw_set, section_set in _FINANCIAL_SECTION_LOOKUP:
        if any(kw in q_lower for kw in kw_set):
            required_sections.update(section_set)

    if not required_sections:
        return []

    forced = []
    for c in chunk_store.values():
        if c["metadata"].get("type") != "table":
            continue
        section = c["metadata"].get("section", "").upper()
        if any(req in section for req in required_sections):
            forced.append(c)
    return forced


# ── Diversity-aware final selection ──────────────────────────────────────────

def _diverse_select(ranked: list[dict], k: int, max_per_page: int = 2) -> list[dict]:
    """Select up to k chunks with at most max_per_page per page number.

    Prevents the common failure mode where 4 of 6 context slots are consumed
    by overlapping list chunks from the same MD&A page (e.g. p.37).
    """
    selected: list[dict] = []
    page_counts: dict = {}
    for chunk in ranked:
        page = chunk["metadata"].get("page")
        if page_counts.get(page, 0) < max_per_page:
            selected.append(chunk)
            page_counts[page] = page_counts.get(page, 0) + 1
        if len(selected) >= k:
            break
    return selected


# ── Reciprocal Rank Fusion ────────────────────────────────────────────────────

def _rrf(ranked_lists: list[list[str]], k: int = 60) -> dict[str, float]:
    """
    Combine multiple ranked lists of chunk IDs using Reciprocal Rank Fusion.
    Returns {chunk_id: rrf_score} sorted descending.
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


# ── Retriever class ───────────────────────────────────────────────────────────

class HybridRetriever:
    """
    Stateful retriever that holds loaded models and indexes in memory.
    Instantiate once and call .retrieve() for each question.
    """

    def __init__(
        self,
        chroma_path:     str = "chroma_db",
        embedding_model: str = "BAAI/bge-m3",
        reranker_model:  str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device:          str = "mps",
        top_k_dense:     int = 10,
        top_k_bm25:      int = 10,
        top_k_rerank:    int = 5,
    ):
        self.chroma_path     = chroma_path
        self.device          = device
        self.top_k_dense     = top_k_dense
        self.top_k_bm25      = top_k_bm25
        self.top_k_rerank    = top_k_rerank

        self._embedder    = None
        self._reranker    = None
        self._collection  = None
        self._bm25        = None
        self._bm25_ids: list[str] = []
        self._chunk_store: dict[str, dict] = {}

        self._embedding_model = embedding_model
        self._reranker_model  = reranker_model

    # ── Lazy loaders ──────────────────────────────────────────────────────────

    def _get_embedder(self):
        if self._embedder is None:
            import torch
            from sentence_transformers import SentenceTransformer

            dev = self.device
            if dev == "mps" and not torch.backends.mps.is_available():
                dev = "cpu"
            logger.info(f"Loading embedder {self._embedding_model} on {dev} …")
            self._embedder = SentenceTransformer(self._embedding_model, device=dev)
        return self._embedder

    def _get_reranker(self):
        if self._reranker is None:
            import torch
            from sentence_transformers import CrossEncoder

            dev = self.device
            if dev == "mps" and not torch.backends.mps.is_available():
                dev = "cpu"
            logger.info(f"Loading reranker {self._reranker_model} on {dev} …")
            self._reranker = CrossEncoder(self._reranker_model, device=dev)
        return self._reranker

    def _get_collection(self):
        if self._collection is None:
            import chromadb
            from .stage3_index import COLLECTION_NAME

            client            = chromadb.PersistentClient(path=self.chroma_path)
            self._collection  = client.get_collection(COLLECTION_NAME)
        return self._collection

    def _get_bm25(self):
        if self._bm25 is None:
            bm25_path = Path(self.chroma_path) / "bm25_index.pkl"
            if not bm25_path.exists():
                raise FileNotFoundError(
                    f"BM25 index not found at {bm25_path}. "
                    "Run Stage 3 (stage3_index.py) first."
                )
            with open(bm25_path, "rb") as f:
                data = pickle.load(f)
            self._bm25    = data["bm25"]
            self._bm25_ids = data["ids"]

            store_path = Path(self.chroma_path) / "chunk_store.json"
            if store_path.exists():
                with open(store_path, encoding="utf-8") as f:
                    self._chunk_store = json.load(f)

        return self._bm25, self._bm25_ids

    # ── Individual retrieval steps ────────────────────────────────────────────

    def _dense_retrieve(self, query: str) -> list[str]:
        """Return top-K chunk IDs by dense cosine similarity."""
        embedder   = self._get_embedder()
        collection = self._get_collection()

        q_vec = embedder.encode(query, normalize_embeddings=True).tolist()
        results = collection.query(
            query_embeddings=[q_vec],
            n_results=self.top_k_dense,
            include=["distances"],
        )
        return results["ids"][0]   # list of chunk IDs

    def _bm25_retrieve(self, query: str) -> list[str]:
        """Return top-K chunk IDs by BM25 score (query normalized before scoring)."""
        bm25, ids = self._get_bm25()
        tokens    = re.findall(r"\w+", _normalize_query(query).lower())
        scores    = bm25.get_scores(tokens)

        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[: self.top_k_bm25]
        return [ids[i] for i in top_indices if scores[i] > 0]

    def _fetch_chunks(self, chunk_ids: list[str]) -> list[dict]:
        """Fetch full chunk data from ChromaDB + chunk store."""
        if not chunk_ids:
            return []

        collection = self._get_collection()
        result     = collection.get(
            ids     = chunk_ids,
            include = ["documents", "metadatas"],
        )

        chunks = []
        for cid, doc, meta in zip(result["ids"], result["documents"], result["metadatas"]):
            raw = self._chunk_store.get(cid, {}).get("raw", doc)
            chunks.append({
                "id":       cid,
                "content":  doc,    # LAPDoc-prefixed
                "raw":      raw,
                "metadata": meta,
            })
        return chunks

    # ── Public retrieve ───────────────────────────────────────────────────────

    def retrieve(
        self,
        query:          str,
        doc_type_filter: str | None = None,
        source_filter:  str | None = None,
    ) -> list[dict]:
        """
        Retrieve the top chunks for a given query.

        Args:
            query:           Natural-language leadership question.
            doc_type_filter: Optional filter e.g. "annual_report".
            source_filter:   Optional filter by source filename.

        Returns:
            List of top-N chunk dicts with id, content, raw, metadata, score.
        """
        # ── 1. Dense + BM25 retrieval ─────────────────────────────────────────
        dense_ids = self._dense_retrieve(query)
        bm25_ids  = self._bm25_retrieve(query)

        # ── 2. Reciprocal Rank Fusion ─────────────────────────────────────────
        fused_scores = _rrf([dense_ids, bm25_ids])

        # Take top (top_k_dense + top_k_bm25) unique IDs for re-ranking pool
        pool_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)[
            : self.top_k_dense + self.top_k_bm25
        ]

        # ── 3. Fetch full chunk data ──────────────────────────────────────────
        pool_chunks = self._fetch_chunks(pool_ids)

        # ── 3b. Force-include critical financial statement tables ─────────────
        # Financial statement tables (income stmt, balance sheet, cash flows)
        # are often missed by BM25/dense because they're markdown tables with
        # sparse natural-language content. Force-inject into pool AND track IDs
        # so they are guaranteed to appear in final output (pinned before
        # diversity selection).
        forced = _find_forced_sections(query, self._chunk_store)
        forced_ids: set[str] = set()
        pool_ids_set = {c["id"] for c in pool_chunks}
        for fc in forced:
            if fc["id"] not in pool_ids_set:
                pool_chunks.append(fc)
                pool_ids_set.add(fc["id"])
            forced_ids.add(fc["id"])

        # ── 4. Optional metadata filtering ───────────────────────────────────
        if doc_type_filter:
            pool_chunks = [
                c for c in pool_chunks
                if c["metadata"].get("doc_type") == doc_type_filter
            ]
        if source_filter:
            pool_chunks = [
                c for c in pool_chunks
                if source_filter.lower() in c["metadata"].get("source", "").lower()
            ]

        if not pool_chunks:
            return []

        # ── 5. Cross-encoder re-ranking ───────────────────────────────────────
        reranker = self._get_reranker()
        # Use LAPDoc-prefixed content for cross-encoder: section heading helps
        # the model score financial tables correctly (not just raw pipe markdown)
        pairs    = [[query, c["content"]] for c in pool_chunks]
        ce_scores = reranker.predict(pairs)

        # Boost table chunks: cross-encoder is undertrained on markdown tables vs
        # natural language. Apply section-aware multipliers:
        #   2.0x — core financial statement tables (income stmt, balance sheet, etc.)
        #   1.4x — other data tables (segment breakdowns, notes)
        #   1.0x — text/list chunks (no boost)
        _FINANCIAL_TABLE_KEYWORDS = {
            "RESULTS OF OPERATIONS", "CONSOLIDATED BALANCE SHEETS",
            "CONSOLIDATED STATEMENTS", "CASH FLOW", "OPERATING SEGMENTS",
            "REVENUES", "FINANCIAL HIGHLIGHTS", "INCOME TAXES",
        }
        boosted = []
        for c, score in zip(pool_chunks, ce_scores):
            if c["metadata"].get("type") == "table":
                section = c["metadata"].get("section", "").upper()
                if any(kw in section for kw in _FINANCIAL_TABLE_KEYWORDS):
                    multiplier = 2.0   # core financial statement tables
                else:
                    multiplier = 1.4   # other data tables
            else:
                multiplier = 1.0
            boosted.append(score * multiplier)

        ranked_pairs = sorted(
            zip(pool_chunks, boosted),
            key=lambda x: x[1],
            reverse=True,
        )
        # Add score field before diversity selection
        ranked_with_score = [{**c, "score": float(s)} for c, s in ranked_pairs]

        # ── 6. Diversity-aware selection ──────────────────────────────────────
        # Forced financial table chunks are pinned first (guaranteed inclusion).
        # Fill remaining slots with diversity-aware selection from ranked pool.
        pinned   = [c for c in ranked_with_score if c["id"] in forced_ids]
        unpinned = [c for c in ranked_with_score if c["id"] not in forced_ids]

        remaining_k = max(0, self.top_k_rerank - len(pinned))
        regular     = _diverse_select(unpinned, k=remaining_k, max_per_page=2)
        results     = pinned + regular
        return results


# ── Convenience function for pipeline use ─────────────────────────────────────

_retriever_singleton: HybridRetriever | None = None


def get_retriever(cfg: dict | None = None, reset: bool = False) -> HybridRetriever:
    """Return a module-level singleton retriever (loads models once)."""
    global _retriever_singleton
    if reset:
        _retriever_singleton = None
    if _retriever_singleton is None:
        if cfg is None:
            cfg = {}
        r   = cfg.get("retrieval", {})
        p   = cfg.get("paths", {})
        _retriever_singleton = HybridRetriever(
            chroma_path     = p.get("chroma_db", "chroma_db"),
            embedding_model = r.get("embedding_model", "BAAI/bge-m3"),
            reranker_model  = r.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            device          = r.get("device", "mps"),
            top_k_dense     = r.get("top_k_dense", 10),
            top_k_bm25      = r.get("top_k_bm25", 10),
            top_k_rerank    = r.get("top_k_rerank", 5),
        )
    return _retriever_singleton


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    cfg = {}
    if Path("config.yaml").exists():
        with open("config.yaml") as f:
            cfg = yaml.safe_load(f) or {}

    ap = argparse.ArgumentParser(description="Stage 4 — Retrieve chunks for a query")
    ap.add_argument("query", type=str, help="Leadership question to answer")
    ap.add_argument("--doc-type", type=str, default=None,
                    help="Filter by doc_type e.g. annual_report")
    ap.add_argument("--source",   type=str, default=None,
                    help="Filter by source filename substring")
    args = ap.parse_args()

    retriever = get_retriever(cfg)
    chunks    = retriever.retrieve(
        args.query,
        doc_type_filter=args.doc_type,
        source_filter=args.source,
    )

    if not chunks:
        print("No relevant chunks found.")
        sys.exit(0)

    print(f"\nTop {len(chunks)} chunks for: \"{args.query}\"\n{'─'*60}")
    for i, c in enumerate(chunks, 1):
        m = c["metadata"]
        print(f"\n[{i}] score={c['score']:.3f}  "
              f"type={m.get('type')}  page={m.get('page')}  "
              f"source={m.get('source')}  section={m.get('section','')[:40]}")
        print(c["raw"][:300] + ("…" if len(c["raw"]) > 300 else ""))
