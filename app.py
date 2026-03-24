"""
Company Documents Assistant Agent — Chainlit Chat Interface
Run with: GROQ_API_KEY=your_key chainlit run app.py
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path

import yaml
import chainlit as cl

from src.stage4_retrieve import HybridRetriever
from src.stage5_answer import generate_answer
from src.stage6_provenance import (
    build_provenance,
    ProvenanceReport, CitedClaim, SourceContribution,
    _SOURCE_CITATION_RE, _EXCERPT_RE,
)

logging.basicConfig(level=logging.WARNING)

# ── Config ─────────────────────────────────────────────────────────────────────

def _load_cfg() -> dict:
    p = Path("config.yaml")
    return yaml.safe_load(p.read_text()) if p.exists() else {}


CFG = _load_cfg()
_r  = CFG.get("retrieval", {})
_p  = CFG.get("paths", {})

CHROMA_PATH    = _p.get("chroma_db", "chroma_db")
TOP_K_RERANK   = _r.get("top_k_rerank", 6)
EMBED_MODEL    = _r.get("embedding_model", "BAAI/bge-m3")
RERANKER_MODEL = _r.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
DEVICE         = _r.get("device", "cpu")

_NOT_FOUND_PHRASE = "do not contain sufficient information"

# ── Shared retriever ───────────────────────────────────────────────────────────

_retriever: HybridRetriever | None = None

def _get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever(
            chroma_path=CHROMA_PATH,
            embedding_model=EMBED_MODEL,
            reranker_model=RERANKER_MODEL,
            device=DEVICE,
            top_k_dense=_r.get("top_k_dense", 20),
            top_k_bm25=_r.get("top_k_bm25", 20),
            top_k_rerank=TOP_K_RERANK,
        )
    return _retriever


# ── Groundedness rubric ────────────────────────────────────────────────────────

def _rubric(score: float) -> tuple[str, str]:
    """Return (emoji, label) for a groundedness score."""
    if score >= 0.70:
        return "🟢", "High"
    if score >= 0.35:
        return "🟡", "Medium"
    return "🔴", "Low"


# ── Answer cleaning ────────────────────────────────────────────────────────────

def _clean_answer(raw: str) -> str:
    """Strip citation markers so the displayed answer is clean prose."""
    text = _SOURCE_CITATION_RE.sub("", raw)
    text = _EXCERPT_RE.sub("", text)
    text = "\n".join(
        " ".join(line.split()) if not line.startswith("|") else line
        for line in text.splitlines()
    )
    return text.strip()


# ── Evidence card (per source) ─────────────────────────────────────────────────

def _evidence_card(claim: CitedClaim) -> str:
    emoji, label = _rubric(claim.groundedness)

    lines = [
        f"**{claim.source_file}  ·  Page {claim.page}**",
        f"**Section:** {claim.chunk_section or 'N/A'}  ·  "
        f"**Type:** {claim.chunk_type or 'N/A'}  ·  {emoji} Match: **{label}**",
    ]

    if claim.evidence_position:
        lines.append(f"**Location:** Page {claim.page}, {claim.evidence_position}")

    lines.append("")

    if claim.evidence_span:
        lines += [
            "**Exact passage from document:**",
            "```",
            claim.evidence_span,
            "```",
        ]
        if claim.evidence_context and claim.evidence_context.strip() != claim.evidence_span.strip():
            lines += [
                "**Surrounding context:**",
                "```",
                claim.evidence_context[:500],
                "```",
            ]
    else:
        lines += [
            "🔴 No matching passage found — claim may not be supported.",
            "```",
            (claim.evidence_context or "")[:400],
            "```",
        ]

    lines += ["", f"**Claim:** {claim.text}"]
    return "\n".join(lines)


# ── Reasoning card ─────────────────────────────────────────────────────────────

def _reasoning_card(report: ProvenanceReport) -> str:
    """
    Show how sources were stitched together to produce the answer.
    For single-source: what the source provided.
    For multi-source: which source contributed which part of the answer,
    and how they combine into the final conclusion.
    """
    emoji, label = _rubric(report.overall_groundedness)
    lines = [
        f"**Question:** {report.question}",
        "",
        f"**Evidence confidence:** {emoji} {label}",
        f"**Sources consulted:** {len(report.source_contributions)}  ·  "
        f"**Claims verified:** {len(report.claims)}",
        "",
    ]

    if report.is_single_source and report.source_contributions:
        sc = report.source_contributions[0]
        lines += [
            "**Source**",
            f"All verified claims trace to a single source:",
            f"› {sc.source_file}, Page {sc.page} — *{sc.section or 'N/A'}* [{sc.chunk_type}]",
            "",
            "**Evidence used:**",
        ]
        for span in sc.evidence_spans[:3]:
            lines.append(f'  · "{span[:100]}"')

    else:
        lines += [
            "**How sources were combined to reach this answer:**",
            "",
        ]
        for i, sc in enumerate(report.source_contributions, 1):
            emoji_sc, label_sc = _rubric(
                sum(c.groundedness for c in report.claims
                    if c.source_file == sc.source_file and str(c.page) == str(sc.page))
                / max(sc.claims_count, 1)
            )
            lines.append(
                f"**{i}. Page {sc.page} — {sc.section or sc.source_file}** "
                f"[{sc.chunk_type}]  {emoji_sc} {label_sc}"
            )
            lines.append(f"   Contributed {sc.claims_count} claim(s) to the answer.")
            for span in sc.evidence_spans[:2]:
                lines.append(f'   › "{span[:90]}"')
            lines.append("")

        if len(report.source_contributions) > 1:
            lines += [
                "**How they stitch together:**",
                "The answer synthesises the above sources — each source "
                "contributed distinct facts that were combined to address "
                "the question as a whole. See the individual evidence cards "
                "for the exact passage from each source.",
            ]

    # Flag low-confidence claims
    risky = [c for c in report.claims if c.is_hallucination_risk]
    if risky:
        lines += [
            "",
            f"**⚠ {len(risky)} claim(s) with low evidence match:**",
        ]
        for c in risky:
            lines.append(f"  · p.{c.page}: {c.text[:80]}")

    return "\n".join(lines)


# ── Chainlit handlers ──────────────────────────────────────────────────────────

@cl.on_chat_start
async def on_start():
    chroma_dir = Path(CHROMA_PATH)
    if not chroma_dir.exists() or not any(chroma_dir.iterdir()):
        await cl.Message(
            content=(
                "**Index not found.**\n\n"
                "Run the ingestion pipeline first:\n"
                "```bash\npython -m src.stage3_index\n```\n"
                "Then restart this chat."
            )
        ).send()
        return

    await cl.Message(
        content="Ask any question about the indexed documents."
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    question = message.content.strip()
    if not question:
        return

    if not os.environ.get("GROQ_API_KEY") and CFG.get("llm", {}).get("provider") == "groq":
        await cl.Message(
            content="GROQ_API_KEY not set.\n"
                    "```bash\nGROQ_API_KEY=your_key chainlit run app.py\n```"
        ).send()
        return

    # ── 1. Retrieve ───────────────────────────────────────────────────────────
    async with cl.Step(name="Retrieving relevant document sections…") as step:
        try:
            retriever = _get_retriever()
            chunks = retriever.retrieve(question)
        except Exception as e:
            step.output = f"Error: {e}"
            await cl.Message(content=f"Retrieval error: {e}").send()
            return
        unique_pages = sorted({c["metadata"].get("page") for c in chunks})
        step_output = f"{len(chunks)} sections retrieved · pages: {unique_pages}"

        curr_sections = {(c["metadata"].get("page"), c["metadata"].get("section", "")) for c in chunks}
        prev_sections = cl.user_session.get("prev_sections", set())
        # prev_sections is only updated when a full answer is successfully sent,
        # so a refusal/no-answer turn does not pollute context switch detection.

        context_switched = len(prev_sections) > 0 and len(curr_sections & prev_sections) == 0
        if context_switched:
            step_output += " · ⚡ Context shift — new topic area"

        step.output = step_output

    if not chunks:
        await cl.Message(
            content="The documents do not contain sufficient information to answer this question."
        ).send()
        return

    # ── 2. Generate answer ────────────────────────────────────────────────────
    async with cl.Step(name="Generating answer…") as step:
        try:
            result = generate_answer(question, chunks, CFG)
        except Exception as e:
            step.output = f"Error: {e}"
            await cl.Message(content=f"Generation error: {e}").send()
            return
        step.output = f"{result.provider} / {result.model}"

    # ── 3. Check if LLM refused ───────────────────────────────────────────────
    is_refusal = _NOT_FOUND_PHRASE in result.answer.lower()
    if is_refusal:
        # Chunks exist → topic is in scope but specific answer not found.
        # Show the nearest contextually relevant passage with a match score.
        top_chunk = max(chunks, key=lambda c: c.get("score", 0))
        raw_score = top_chunk.get("score", 0)
        relevance_pct = round(100 / (1 + math.exp(-raw_score / 5)))

        m       = top_chunk["metadata"]
        section = m.get("section", "—")
        page    = m.get("page", "?")
        source  = m.get("source", "unknown")

        content = top_chunk.get("raw", top_chunk.get("content", "")).strip()
        if m.get("type") == "table":
            lines   = [l for l in content.splitlines() if l.strip()]
            excerpt = "\n".join(lines[:6])
        else:
            paras   = [p.strip() for p in content.split("\n\n") if len(p.strip()) > 40]
            excerpt = paras[0][:500] if paras else content[:500]

        await cl.Message(
            content=(
                "No direct answer found in the documents for this question.\n\n"
                f"**Nearest relevant passage** — contextual match: **{relevance_pct}%**\n\n"
                f"> {excerpt}\n\n"
                f"---\n📄 {source}  ·  p.{page}  ·  §{section}"
            )
        ).send()
        return

    # ── 4. Provenance analysis ────────────────────────────────────────────────
    async with cl.Step(name="Tracing evidence spans…") as step:
        prov = build_provenance(question, result.answer, chunks)
        step.output = (
            f"{len(prov.claims)} claims traced · "
            f"evidence confidence: {_rubric(prov.overall_groundedness)[1]}"
        )

    # ── 5. Gate: block answers with no provenance ─────────────────────────────
    # Every answer shown to leadership must have at least one traceable claim.
    # If the model answered without any inline citations, refuse rather than
    # show an unverified response.
    if len(prov.claims) == 0:
        await cl.Message(
            content=(
                "This response could not be verified against the source documents — "
                "no traceable citations were found in the generated answer.\n\n"
                "Please try rephrasing your question, or check whether the relevant "
                "documents have been indexed."
            )
        ).send()
        return

    # ── 6. Build evidence cards ───────────────────────────────────────────────
    elements: list[cl.Element] = []

    seen: set[str] = set()
    for claim in prov.claims:
        key = claim.chunk_id or f"{claim.source_file}_{claim.page}"
        if key in seen:
            continue
        seen.add(key)

        emoji, label = _rubric(claim.groundedness)
        card_label   = f"{emoji} p.{claim.page} — {claim.chunk_section or claim.source_file}"
        elements.append(
            cl.Text(name=card_label, content=_evidence_card(claim), display="side")
        )

    # Reasoning card — always shown
    emoji, label = _rubric(prov.overall_groundedness)
    elements.append(
        cl.Text(
            name=f"📋 Reasoning — {emoji} {label} evidence",
            content=_reasoning_card(prov),
            display="side",
        )
    )

    # ── 7. Send clean answer ──────────────────────────────────────────────────
    display_answer = _clean_answer(result.answer)
    if context_switched:
        display_answer += (
            "\n\n> *Switching context — this answer draws from a different "
            "section of the document than your previous question.*"
        )

    emoji, label = _rubric(prov.overall_groundedness)
    risky_count  = sum(1 for c in prov.claims if c.is_hallucination_risk)

    # Build explicit provenance line — one entry per unique claim location
    seen_prov: set[str] = set()
    prov_entries: list[str] = []
    for claim in prov.claims:
        key = claim.chunk_id or f"{claim.source_file}_{claim.page}"
        if key in seen_prov:
            continue
        seen_prov.add(key)
        section = claim.chunk_section or "—"
        pos     = claim.evidence_position or ""
        entry   = f"p.{claim.page} §{section}"
        if pos:
            entry += f" ({pos})"
        prov_entries.append(entry)

    footer_lines = [
        f"{emoji} Evidence: **{label}**",
        "**Sources:** " + "  ·  ".join(prov_entries) if prov_entries else "",
    ]
    if risky_count:
        footer_lines.append(f"⚠ {risky_count} low-match claim(s)")

    footer = "\n\n---\n" + "\n".join(l for l in footer_lines if l)

    # Only update context tracking when a real answer is sent
    cl.user_session.set("prev_sections", curr_sections)

    await cl.Message(
        content=display_answer + footer,
        elements=elements,
    ).send()
