"""
Stage 5 — Grounded Answer Generation (Swappable LLMs)
======================================================
Builds an answer from retrieved chunks using one of four providers:

  claude          → Anthropic API (Claude 3.5 Haiku / Sonnet)
                    requires: ANTHROPIC_API_KEY env var
  groq            → Groq cloud API — free tier, ~300 tok/s
                    (Llama-3.3-70B, QwQ-32B, etc.)
                    requires: GROQ_API_KEY env var (free at console.groq.com)
  huggingface_api → HuggingFace Serverless Inference API
                    (Llama 3.3 70B, Qwen2.5-72B on HF servers)
                    requires: HF_TOKEN env var
  local           → transformers + MPS on M4 Pro
                    (Llama / Qwen loaded locally via Apple Silicon)
                    requires: HF_TOKEN env var (for gated models)

Prompt guarantees:
  - Answer only from the provided context
  - Cite each claim with [Source: filename, Page N]
  - Return "The documents do not contain information to answer this question."
    if the context does not contain a sufficient answer
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


# ── System prompt (shared across all providers) ───────────────────────────────

SYSTEM_PROMPT = """\
You are a senior analyst briefing company executives (C-suite). Answer questions \
about the organisation using ONLY the document excerpts provided. Your audience \
expects professional business prose — not raw numbers in isolation, but insight \
drawn from the data (trends, year-over-year changes, strategic implications).

Citation rules — follow these exactly:
• After every factual claim write: [Source: <filename>, Page <N>]
  Example: "Net income declined 16% to $5.1 billion [Source: nike_10k_2023.pdf, Page 35]."
• One citation per claim, immediately after the claim, on the same line.
• Never copy the excerpt header text (e.g. "[Excerpt 1] Source: ...") into your answer.
• Never bundle citations at the end of a paragraph — cite inline, claim by claim.
• For multi-part answers, use short bold headings (e.g. **Revenue**, **Profitability**).

Content rules:
• For financial figures: state the number AND the context (vs. prior year, % change, trend).
• For risk factors: group related risks under 2-3 themes; explain the business impact, not just list items.
• Answer ONLY what the excerpts directly support. If part of a question cannot be answered from the excerpts, silently omit that part — do NOT explain what is missing, do NOT say "I cannot find" or "the excerpts do not contain". Only use the refusal phrase below if NOTHING in the question can be answered.
• If the context is entirely insufficient: respond exactly with:
  "The documents do not contain sufficient information to answer this question."
• Do not speculate beyond what the documents state.
• State conclusions directly — do not show intermediate arithmetic or reasoning steps in your answer. If a calculation is needed (e.g. a ratio or percentage), state only the result and what it means, not the workings.
"""


def _build_context_block(chunks: list[dict]) -> str:
    """Format retrieved chunks into a context block for the prompt.

    Uses plain SOURCE: headers (no [Excerpt N]) so the model does not echo
    the header format back into its answer.
    """
    lines = ["--- DOCUMENT EXCERPTS ---"]
    for c in chunks:
        m = c["metadata"]
        lines.append(
            f"\nSOURCE: {m.get('source', 'unknown')}, "
            f"Page {m.get('page', '?')}, "
            f"Section: {m.get('section', 'N/A')}"
        )
        lines.append(c.get("content", c["raw"]))
    lines.append("\n--- END EXCERPTS ---")
    return "\n".join(lines)


@dataclass
class AnswerResult:
    question:  str
    answer:    str
    provider:  str
    model:     str
    sources:   list[dict]   # list of {source, page, section} for cited chunks


# ── Provider: Claude (Anthropic API) ─────────────────────────────────────────

def _answer_claude(
    question: str,
    context:  str,
    model:    str = "claude-3-5-haiku-20241022",
    max_tokens: int = 1024,
) -> str:
    import anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY not set. "
            "Get your key from https://console.anthropic.com"
        )

    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"{context}\n\nQuestion: {question}",
            }
        ],
    )
    return message.content[0].text


# ── Provider: Groq (free tier, fast) ─────────────────────────────────────────

def _answer_groq(
    question:   str,
    context:    str,
    model:      str = "llama-3.3-70b-versatile",
    max_tokens: int = 1024,
) -> str:
    import time
    from groq import Groq, RateLimitError

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY not set. "
            "Get a free key at https://console.groq.com"
        )

    client = Groq(api_key=api_key)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"{context}\n\nQuestion: {question}"},
    ]

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                messages=messages,
            )
            return response.choices[0].message.content
        except RateLimitError as e:
            if attempt < 2:
                wait = 30 * (attempt + 1)
                logger.warning(f"Groq rate limit hit — waiting {wait}s (attempt {attempt+1}/3)")
                time.sleep(wait)
            else:
                raise


# ── Provider: HuggingFace Serverless Inference API ───────────────────────────

def _answer_huggingface_api(
    question:  str,
    context:   str,
    model:     str = "meta-llama/Llama-3.3-70B-Instruct",
    max_tokens: int = 1024,
) -> str:
    from huggingface_hub import InferenceClient

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not hf_token:
        raise EnvironmentError(
            "HF_TOKEN not set. "
            "Get your token from https://huggingface.co/settings/tokens"
        )

    client = InferenceClient(model=model, token=hf_token)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"{context}\n\nQuestion: {question}"},
    ]

    response = client.chat_completion(
        messages=messages,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content


# ── Provider: Local (transformers + MPS) ─────────────────────────────────────

_local_pipeline = None  # cache loaded pipeline


def _answer_local(
    question:      str,
    context:       str,
    model:         str = "Qwen/Qwen2.5-7B-Instruct",
    device:        str = "mps",
    torch_dtype:   str = "float16",
    max_new_tokens: int = 1024,
) -> str:
    global _local_pipeline
    import torch
    from transformers import pipeline

    hf_token = os.environ.get("HUGGINGFACE_TOKEN")

    if _local_pipeline is None or _local_pipeline.model.name_or_path != model:
        logger.info(f"Loading local model {model} on {device} (dtype={torch_dtype}) …")
        logger.info("This may use ~14-16 GB of unified memory on M4 Pro.")

        dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
        dtype = dtype_map.get(torch_dtype, torch.float16)

        _local_pipeline = pipeline(
            "text-generation",
            model=model,
            device=device,
            torch_dtype=dtype,
            token=hf_token,
        )
        logger.info("Local model loaded.")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"{context}\n\nQuestion: {question}"},
    ]

    output = _local_pipeline(
        messages,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        return_full_text=False,
    )
    return output[0]["generated_text"]


# ── Public API ─────────────────────────────────────────────────────────────────

def generate_answer(
    question: str,
    chunks:   list[dict],
    cfg:      dict | None = None,
) -> AnswerResult:
    """
    Generate a grounded answer from retrieved chunks.

    Args:
        question: Natural-language leadership question.
        chunks:   Top-K retrieved chunks from Stage 4.
        cfg:      Pipeline config dict (from config.yaml).

    Returns:
        AnswerResult with answer text, provider info, and cited sources.
    """
    if not chunks:
        return AnswerResult(
            question = question,
            answer   = "The documents do not contain sufficient information to answer this question.",
            provider = "none",
            model    = "none",
            sources  = [],
        )

    cfg      = cfg or {}
    llm_cfg  = cfg.get("llm", {})
    provider = llm_cfg.get("provider", "claude")

    context = _build_context_block(chunks)

    if provider == "claude":
        c   = llm_cfg.get("claude", {})
        ans = _answer_claude(
            question,
            context,
            model      = c.get("model", "claude-3-5-haiku-20241022"),
            max_tokens = c.get("max_tokens", 1024),
        )
        model_name = c.get("model", "claude-3-5-haiku-20241022")

    elif provider == "groq":
        g   = llm_cfg.get("groq", {})
        ans = _answer_groq(
            question,
            context,
            model      = g.get("model", "llama-3.3-70b-versatile"),
            max_tokens = g.get("max_tokens", 1024),
        )
        model_name = g.get("model", "llama-3.3-70b-versatile")

    elif provider == "huggingface_api":
        h   = llm_cfg.get("huggingface_api", {})
        ans = _answer_huggingface_api(
            question,
            context,
            model      = h.get("model", "meta-llama/Llama-3.1-8B-Instruct"),
            max_tokens = h.get("max_tokens", 1024),
        )
        model_name = h.get("model", "meta-llama/Llama-3.1-8B-Instruct")

    elif provider == "local":
        l   = llm_cfg.get("local", {})
        ans = _answer_local(
            question,
            context,
            model          = l.get("model", "Qwen/Qwen2.5-7B-Instruct"),
            device         = l.get("device", "mps"),
            torch_dtype    = l.get("torch_dtype", "float16"),
            max_new_tokens = l.get("max_new_tokens", 1024),
        )
        model_name = l.get("model", "Qwen/Qwen2.5-7B-Instruct")

    else:
        raise ValueError(
            f"Unknown provider '{provider}'. "
            "Choose from: claude | groq | huggingface_api | local"
        )

    sources = [
        {
            "source":  c["metadata"].get("source", "unknown"),
            "page":    c["metadata"].get("page", "?"),
            "section": c["metadata"].get("section", ""),
        }
        for c in chunks
    ]

    return AnswerResult(
        question = question,
        answer   = ans,
        provider = provider,
        model    = model_name,
        sources  = sources,
    )


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    cfg = {}
    if Path("config.yaml").exists():
        with open("config.yaml") as f:
            cfg = yaml.safe_load(f) or {}

    ap = argparse.ArgumentParser(description="Stage 5 — Generate answer for a question")
    ap.add_argument("question", type=str, help="Leadership question")
    ap.add_argument("--provider", choices=["claude", "huggingface_api", "local"],
                    default=None, help="Override config.yaml provider")
    args = ap.parse_args()

    if args.provider:
        cfg.setdefault("llm", {})["provider"] = args.provider

    # Quick standalone test with dummy chunks
    dummy_chunks = [
        {
            "id": "test-1",
            "content": "Page 1 | Section: Revenue | Type: text\n\nTotal revenue for FY2024 was $52.3 billion, up 12% year-over-year.",
            "raw":     "Total revenue for FY2024 was $52.3 billion, up 12% year-over-year.",
            "metadata": {"source": "annual_report_2024.pdf", "page": 1, "section": "Revenue", "type": "text"},
        }
    ]

    result = generate_answer(args.question, dummy_chunks, cfg)

    print(f"\nQuestion: {result.question}")
    print(f"Provider: {result.provider} / {result.model}")
    print(f"\nAnswer:\n{result.answer}")
    print(f"\nSources ({len(result.sources)}):")
    for s in result.sources:
        print(f"  • {s['source']}, p.{s['page']}  [{s['section']}]")
