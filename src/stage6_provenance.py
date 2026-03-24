"""
Stage 6 — Answer Provenance & Groundedness Verification
=========================================================
Traces every claim in the LLM answer back to a specific retrieved chunk,
then pinpoints the exact sentence, paragraph, or table row within that
chunk that contains the supporting evidence.

Pipeline:
  1. Parse the answer into sentences, extracting inline [Source: ...] citations
     (also handles "Excerpt N" style references from 8B models)
  2. Map each citation → exact chunk from the Stage 4 retrieval pool
  3. Extract evidence span — the specific sentence/table-row within the chunk
     that best supports the claim (not just the whole chunk)
  4. Compute groundedness score: fraction of key terms from the claim present
     in the evidence span (with financial number normalization)
  5. Build reasoning structure for multi-source answers
  6. Flag hallucination risk: claims whose span doesn't support the assertion

Colour coding (used by UI):
  🟢 green  ≥ 0.70 — exact span found, claim is well-supported
  🟡 yellow 0.35–0.69 — partial match, treat with caution
  🔴 red    < 0.35 — span not found, claim may be hallucinated

Provenance is not shown in the raw answer text — it is rendered by the
Chainlit UI as expandable evidence cards alongside each answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class CitedClaim:
    """A single sentence from the answer with its resolved source and evidence."""
    text:              str            # The claim sentence (citation stripped)
    source_file:       str            # Filename cited (e.g. "nike_10k_2023.pdf")
    page:              int | str      # Page number cited
    chunk_id:          str | None     # Resolved chunk ID from Stage 4 pool
    chunk_section:     str | None     # Section heading of the chunk
    chunk_type:        str | None     # "table" | "text" | "list" | ...
    evidence_span:     str | None     # The exact sentence / table row that supports the claim
    evidence_context:  str | None     # Surrounding context (e.g. table header + matching row)
    evidence_position: str | None     # e.g. "Row 8 of 12" or "Paragraph 3 of 7"
    groundedness:      float          # 0.0–1.0
    is_hallucination_risk: bool


@dataclass
class SourceContribution:
    """Summary of what one source contributed to the overall answer."""
    source_file:   str
    page:          int | str
    section:       str | None
    chunk_type:    str | None
    claims_count:  int            # how many answer claims cite this source
    evidence_spans: list[str]     # the key spans from this source


@dataclass
class ProvenanceReport:
    """Full provenance analysis for one answer."""
    question:               str
    answer:                 str
    claims:                 list[CitedClaim]          = field(default_factory=list)
    uncited_sentences:      list[str]                 = field(default_factory=list)
    source_contributions:   list[SourceContribution]  = field(default_factory=list)
    overall_groundedness:   float                     = 0.0
    hallucination_risk_pct: float                     = 0.0
    is_single_source:       bool                      = False
    retrieved_chunks:       list[dict]                = field(default_factory=list)


# ── Citation parsers ───────────────────────────────────────────────────────────

# Format 1: [Source: filename.pdf, Page 12]  or  [Source: ..., Page 12, Section: X]
_SOURCE_CITATION_RE = re.compile(
    r"\[Source:\s*(?P<file>[^,\]]+?),\s*Page\s*(?P<page>\d+)[^\]]*\]",
    re.IGNORECASE,
)

# Format 2: "Excerpt 3" / "According to Excerpt 3" — 8B model variant
_EXCERPT_RE = re.compile(r"\bExcerpt\s+(?P<n>\d+)\b", re.IGNORECASE)

# Sentence boundary split
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _parse_cited_sentences(
    answer: str,
    retrieved_chunks: list[dict] | None = None,
) -> list[tuple[str, str | None, int | str | None, dict | None]]:
    """
    Split the answer into (sentence_text, source_file, page, direct_chunk) tuples.

    Handles both citation styles:
      1. [Source: file.pdf, Page N]  — explicit inline citation; direct_chunk=None
      2. "Excerpt N"                 — LLM references by position; direct_chunk=resolved

    For Excerpt N references, direct_chunk carries the pre-resolved chunk so that
    build_provenance can skip the re-resolve step and get metadata directly.
    """
    results = []
    for sent in _SENTENCE_SPLIT_RE.split(answer.strip()):
        sent = sent.strip()
        if not sent:
            continue

        m = _SOURCE_CITATION_RE.search(sent)
        if m:
            results.append((
                _SOURCE_CITATION_RE.sub("", sent).strip(),
                m.group("file").strip(),
                int(m.group("page")),
                None,
            ))
            continue

        ex = _EXCERPT_RE.search(sent)
        if ex and retrieved_chunks:
            idx = int(ex.group("n")) - 1
            if 0 <= idx < len(retrieved_chunks):
                direct = retrieved_chunks[idx]
                results.append((
                    _EXCERPT_RE.sub("", sent).strip(),
                    direct["metadata"].get("source", ""),
                    direct["metadata"].get("page", "?"),
                    direct,   # pass chunk directly — avoids re-resolve issues
                ))
                continue

        results.append((sent, None, None, None))

    return results


# ── Number normalisation ───────────────────────────────────────────────────────

def _normalize_numbers(text: str) -> str:
    """Normalise financial notation for cross-format matching.

    $51.2B / $51.2 billion → 51200   ($5,070M → 5070)
    Commas stripped from integers.
    """
    text = text.replace("$", "").replace(",", "")
    text = re.sub(
        r"(\d+(?:\.\d+)?)\s*[Bb][Nn]?\b",
        lambda m: str(int(float(m.group(1)) * 1000)),
        text,
    )
    text = re.sub(r"(\d+(?:\.\d+)?)\s*[Mm]\b", lambda m: m.group(1), text)
    return text


# ── Key-term extraction ────────────────────────────────────────────────────────

_STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "was", "are", "were", "be", "been",
    "as", "it", "its", "this", "that", "which", "who", "what", "how",
    "did", "does", "do", "has", "have", "had", "will", "would", "could",
    "should", "nike", "s", "fiscal", "year", "according", "provided",
    "context", "excerpt", "source", "documents", "note", "per",
}


def _key_terms(text: str) -> list[str]:
    tokens = re.findall(r"\b\w+\b", _normalize_numbers(text).lower())
    return [t for t in tokens if t not in _STOP_WORDS and len(t) >= 2]


def _overlap_score(terms: list[str], text: str) -> float:
    """Fraction of terms present in text (case-insensitive)."""
    if not terms:
        return 1.0
    lower = text.lower()
    return sum(1 for t in terms if t in lower) / len(terms)


# ── Evidence span extraction ───────────────────────────────────────────────────

def _table_rows(text: str) -> list[str]:
    """Return non-empty rows from a markdown pipe table."""
    return [
        line.strip()
        for line in text.splitlines()
        if "|" in line and not re.match(r"^\s*\|[-| ]+\|\s*$", line)
    ]


def _text_sentences(text: str) -> list[str]:
    """Split text into sentences."""
    parts = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    return [p.strip() for p in parts if p.strip() and len(p.strip()) > 10]


def extract_evidence_span(
    claim: str,
    chunk: dict,
) -> tuple[str | None, str | None, float, str | None]:
    """
    Find the specific sentence or table row within chunk that best supports claim.

    Returns:
        (evidence_span, context, score, position_label)
        evidence_span   — the exact sentence / table row
        context         — surrounding text (table header + row, or neighbouring sentence)
        score           — groundedness score against the span (0–1)
        position_label  — e.g. "Row 8 of 12" or "Paragraph 3 of 7", or None
    """
    raw   = chunk.get("raw", "")
    ctype = chunk.get("metadata", {}).get("type", "text")
    terms = _key_terms(claim)

    if not terms:
        return None, None, 1.0, None

    if ctype == "table":
        rows = _table_rows(raw)
        if not rows:
            return None, None, _overlap_score(terms, raw), None

        # Find header row (first row)
        header = rows[0] if rows else ""
        data_rows = rows[1:]

        # Score each data row
        best_row, best_score, best_row_idx = None, 0.0, 0
        for idx, row in enumerate(data_rows):
            s = _overlap_score(terms, _normalize_numbers(row))
            if s > best_score:
                best_row, best_score, best_row_idx = row, s, idx

        if best_row and best_score > 0:
            # Context = header + matching data row
            context = f"{header}\n{best_row}"
            position_label = f"Row {best_row_idx + 1} of {len(data_rows)}"
            return best_row, context, best_score, position_label

        # No row matched — return best partial from full table
        full_score = _overlap_score(terms, _normalize_numbers(raw))
        return None, raw[:400], full_score, None

    else:
        # Text / list chunk — find best sentence
        sentences = _text_sentences(raw)
        if not sentences:
            return None, None, _overlap_score(terms, raw), None

        best_sent, best_score, best_idx = None, 0.0, 0
        for i, sent in enumerate(sentences):
            s = _overlap_score(terms, _normalize_numbers(sent))
            if s > best_score:
                best_sent, best_score, best_idx = sent, s, i

        if best_sent and best_score > 0:
            # Context = previous sentence + best + next (paragraph window)
            lo = max(0, best_idx - 1)
            hi = min(len(sentences), best_idx + 2)
            context = " ".join(sentences[lo:hi])
            position_label = f"Paragraph {best_idx + 1} of {len(sentences)}"
            return best_sent, context, best_score, position_label

        full_score = _overlap_score(terms, raw)
        return None, raw[:400], full_score, None


# ── Chunk resolver ─────────────────────────────────────────────────────────────

def _resolve_chunk(
    source_file: str,
    page: int | str,
    retrieved_chunks: list[dict],
    claim: str = "",
) -> dict | None:
    """
    Find the best chunk for a given (source, page) pair.

    When multiple chunks exist on the same page, picks the one whose raw text
    best overlaps with the claim terms (so tables beat generic text for numbers).
    """
    candidates = [
        c for c in retrieved_chunks
        if (source_file.lower() in c["metadata"].get("source", "").lower()
            and str(c["metadata"].get("page", "")) == str(page))
    ]
    if not candidates:
        return None

    if len(candidates) == 1:
        return candidates[0]

    # Pick the candidate with the highest claim-overlap (tables preferred)
    terms = _key_terms(claim)
    if terms:
        scored = [
            (c, _overlap_score(terms, _normalize_numbers(c.get("raw", ""))))
            for c in candidates
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[0][0]

    tables = [c for c in candidates if c["metadata"].get("type") == "table"]
    return tables[0] if tables else candidates[0]


# ── Reasoning structure for multi-source answers ───────────────────────────────

def _build_source_contributions(claims: list[CitedClaim]) -> list[SourceContribution]:
    """Aggregate claims by source to build the reasoning structure."""
    from collections import defaultdict
    groups: dict[str, list[CitedClaim]] = defaultdict(list)

    for c in claims:
        key = f"{c.source_file}||{c.page}"
        groups[key].append(c)

    contributions = []
    for key, group in groups.items():
        src, page = key.split("||")
        spans = [c.evidence_span for c in group if c.evidence_span]
        contributions.append(SourceContribution(
            source_file=src,
            page=page,
            section=group[0].chunk_section,
            chunk_type=group[0].chunk_type,
            claims_count=len(group),
            evidence_spans=spans,
        ))

    contributions.sort(key=lambda x: x.claims_count, reverse=True)
    return contributions


# ── Public API ─────────────────────────────────────────────────────────────────

HALLUCINATION_THRESHOLD = 0.35


def build_provenance(
    question:         str,
    answer:           str,
    retrieved_chunks: list[dict],
    threshold:        float = HALLUCINATION_THRESHOLD,
) -> ProvenanceReport:
    """
    Analyse an LLM answer and build a full provenance report with span-level
    evidence extraction.

    Args:
        question:         The original question.
        answer:           Raw LLM answer (with [Source: ...] or Excerpt N citations).
        retrieved_chunks: Stage 4 retrieval pool.
        threshold:        Groundedness below this flags hallucination risk.

    Returns:
        ProvenanceReport with per-claim evidence spans and source contribution map.
    """
    report = ProvenanceReport(
        question=question,
        answer=answer,
        retrieved_chunks=retrieved_chunks,
    )

    parsed = _parse_cited_sentences(answer, retrieved_chunks)
    grounded_scores: list[float] = []

    for claim_text, src_file, page, direct_chunk in parsed:
        if src_file is None:
            report.uncited_sentences.append(claim_text)
            continue

        # Use pre-resolved chunk for Excerpt N references; otherwise resolve by metadata
        chunk = direct_chunk if direct_chunk is not None else _resolve_chunk(src_file, page, retrieved_chunks, claim_text)

        if chunk is None:
            report.claims.append(CitedClaim(
                text=claim_text,
                source_file=src_file,
                page=page,
                chunk_id=None,
                chunk_section=None,
                chunk_type=None,
                evidence_span=None,
                evidence_context=None,
                evidence_position=None,
                groundedness=0.0,
                is_hallucination_risk=True,
            ))
            continue

        span, context, score, position = extract_evidence_span(claim_text, chunk)

        report.claims.append(CitedClaim(
            text=claim_text,
            source_file=src_file,
            page=page,
            chunk_id=chunk["id"],
            chunk_section=chunk["metadata"].get("section", ""),
            chunk_type=chunk["metadata"].get("type", ""),
            evidence_span=span,
            evidence_context=context,
            evidence_position=position,
            groundedness=score,
            is_hallucination_risk=score < threshold,
        ))
        grounded_scores.append(score)

    if grounded_scores:
        report.overall_groundedness = sum(grounded_scores) / len(grounded_scores)

    risky = sum(1 for c in report.claims if c.is_hallucination_risk)
    total = len(report.claims)
    report.hallucination_risk_pct = (risky / total * 100) if total else 0.0

    report.source_contributions = _build_source_contributions(report.claims)
    unique_sources = {(c.source_file, c.page) for c in report.claims}
    report.is_single_source = len(unique_sources) == 1

    return report


# ── Text formatting (debug / logging) ─────────────────────────────────────────

def format_provenance_text(report: ProvenanceReport) -> str:
    """Format a provenance report as readable text."""
    lines = [
        f"Provenance Report — {len(report.claims)} cited claims",
        f"  Overall groundedness : {report.overall_groundedness:.0%}",
        f"  Hallucination risk   : {report.hallucination_risk_pct:.0f}% of claims",
        f"  Single source        : {report.is_single_source}",
        "",
    ]

    for i, c in enumerate(report.claims, 1):
        flag = " ⚠ LOW GROUNDEDNESS" if c.is_hallucination_risk else ""
        lines.append(
            f"  [{i}] {c.source_file}, p.{c.page} "
            f"[{c.chunk_type}] {c.chunk_section or ''} — {c.groundedness:.0%}{flag}"
        )
        lines.append(f"       Claim : {c.text[:100]}")
        if c.evidence_span:
            lines.append(f"       Span  : {c.evidence_span[:120]}")
        if c.evidence_context and c.evidence_context != c.evidence_span:
            lines.append(f"       Context: {c.evidence_context[:160]}")
        lines.append("")

    if report.source_contributions:
        lines.append("  Source contributions (reasoning structure):")
        for sc in report.source_contributions:
            lines.append(
                f"    • p.{sc.page} [{sc.chunk_type}] {sc.section or sc.source_file}"
                f" → {sc.claims_count} claim(s)"
            )
            for sp in sc.evidence_spans[:2]:
                lines.append(f"        \"{sp[:80]}\"")

    if report.uncited_sentences:
        lines.append(f"\n  Uncited sentences ({len(report.uncited_sentences)}):")
        for s in report.uncited_sentences:
            lines.append(f"    • {s[:100]}")

    return "\n".join(lines)
