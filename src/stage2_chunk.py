"""
Stage 2 — Structure-Aware Chunking + LAPDoc Spatial Encoding
=============================================================
Takes ParsedDocument objects (from Stage 1) and produces retrieval-ready
chunks with:

  1. Atomic tables  — tables are NEVER split; each table = one chunk
  2. Header-hierarchy text splits — long text paragraphs split at token
     boundaries with overlap; section heading carried forward
  3. Figure chunks  — kept as-is (short captions)
  4. LAPDoc prefix  — each chunk content is prefixed with spatial context:
       "Page {n} | Section: {heading} | Type: {type}\n\n{content}"
     This is the prompt-engineering technique from ICDAR 2024 (LAPDoc paper)
     that improves LLM answer accuracy at zero model cost.

Output per chunk (dict, ready for ChromaDB + BM25):
  {
    "id":       "<uuid>",
    "content":  "<lapdog-prefixed markdown>",
    "raw":      "<original markdown without prefix>",
    "metadata": {
      "source":   "filename.pdf",
      "doc_type": "annual_report",
      "page":     3,
      "section":  "Management Discussion",
      "type":     "table"
    }
  }
"""

from __future__ import annotations

import re
import uuid
import json
import logging
from pathlib import Path
from typing import Iterator

from .stage1_parse import ParsedDocument, ParsedChunk, load_parsed

logger = logging.getLogger(__name__)


# ── Token-length estimator (no tokenizer dependency) ──────────────────────────
# Rough estimate: 1 token ≈ 4 characters (works well for English financial text)
def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


# ── LAPDoc spatial prefix (ICDAR 2024) ────────────────────────────────────────
def _lapdog_prefix(page: int, section: str, chunk_type: str) -> str:
    """
    Build the spatial context prefix for a chunk.
    Validated in ICDAR 2024 to improve LLM answer accuracy
    by grounding the model in document structure at zero cost.
    """
    section_part = f" | Section: {section}" if section else ""
    return f"Page {page}{section_part} | Type: {chunk_type}\n\n"


def _apply_lapdog(chunk: dict) -> dict:
    """Prepend LAPDoc spatial prefix to chunk content."""
    m = chunk["metadata"]
    prefix  = _lapdog_prefix(m["page"], m.get("section", ""), m["type"])
    chunk["content"] = prefix + chunk["raw"]
    return chunk


# ── Text splitting ─────────────────────────────────────────────────────────────
def _split_text(
    text:           str,
    max_tokens:     int = 512,
    overlap_tokens: int = 64,
) -> list[str]:
    """
    Split long text into overlapping windows at sentence/paragraph boundaries.
    Prefers splitting on double-newlines (paragraphs), then single sentences.
    """
    if _approx_tokens(text) <= max_tokens:
        return [text]

    # Split on paragraph boundaries first
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: list[str] = []
    current_parts: list[str] = []
    current_tokens = 0

    for para in paragraphs:
        para_tokens = _approx_tokens(para)

        if current_tokens + para_tokens > max_tokens and current_parts:
            chunks.append("\n\n".join(current_parts))
            # Keep tail for overlap
            overlap_text = "\n\n".join(current_parts)
            overlap_chars = overlap_tokens * 4
            current_parts = [overlap_text[-overlap_chars:]] if overlap_chars < len(overlap_text) else current_parts[-1:]
            current_tokens = _approx_tokens("\n\n".join(current_parts))

        current_parts.append(para)
        current_tokens += para_tokens

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks if chunks else [text]


# ── Core chunking logic ────────────────────────────────────────────────────────
def _flush_list_buffer(
    buf: list[str],
    meta: dict,
) -> list[dict]:
    """Merge buffered list items into one or more chunks and apply LAPDoc prefix."""
    if not buf:
        return []
    combined = "\n".join(buf)
    c = {
        "id":       str(uuid.uuid4()),
        "raw":      combined,
        "content":  combined,
        "metadata": dict(meta),
    }
    return [_apply_lapdog(c)]


def chunk_document(
    parsed:         ParsedDocument,
    max_tokens:     int = 512,
    overlap_tokens: int = 64,
) -> list[dict]:
    """
    Convert a ParsedDocument into retrieval-ready chunks.

    Rules:
      - tables    → always 1 chunk (atomic, never split)
      - figures   → always 1 chunk
      - headings  → always buffered; prepended to next non-heading chunk
                    (never emitted as standalone — they add noise without content)
      - list      → consecutive list items merged into a single chunk (up to
                    max_tokens); prevents p.37 having 4 tiny redundant chunks
      - text/code → split at paragraph boundaries with overlap
    """
    result: list[dict] = []

    pending_heading: str = ""
    list_buffer:     list[str] = []
    list_meta:       dict = {}

    def _flush_lists() -> None:
        if list_buffer:
            result.extend(_flush_list_buffer(list_buffer, list_meta))
            list_buffer.clear()

    for item in parsed.chunks:
        chunk_type = item.type
        content    = item.content
        meta       = dict(item.metadata)
        meta["type"] = chunk_type

        # ── Tables: flush list buffer, then atomic table ────────────────────────
        if chunk_type == "table":
            _flush_lists()
            raw = (pending_heading + "\n\n" + content).strip() if pending_heading else content
            pending_heading = ""
            c = {
                "id":       str(uuid.uuid4()),
                "raw":      raw,
                "content":  raw,        # will be replaced by _apply_lapdog
                "metadata": meta,
            }
            result.append(_apply_lapdog(c))

        # ── Figures: flush list buffer, then atomic figure ─────────────────────
        elif chunk_type == "figure":
            _flush_lists()
            raw = content
            pending_heading = ""
            c = {
                "id":       str(uuid.uuid4()),
                "raw":      raw,
                "content":  raw,
                "metadata": meta,
            }
            result.append(_apply_lapdog(c))

        # ── Headings: always buffer — never emit standalone ────────────────────
        # Consecutive headings: append with newline so both are preserved
        elif chunk_type == "heading":
            _flush_lists()
            if pending_heading:
                pending_heading = pending_heading + "\n" + content
            else:
                pending_heading = content

        # ── List items: group consecutives into one chunk per section ──────────
        elif chunk_type == "list":
            # Start a new buffer when entering a new page/section
            new_group = (
                not list_buffer
                or list_meta.get("page") != meta.get("page")
                or list_meta.get("section") != meta.get("section")
            )
            if new_group and list_buffer:
                _flush_lists()

            if not list_buffer:
                # Capture heading prefix once for the group
                if pending_heading:
                    list_buffer.append(pending_heading)
                    pending_heading = ""
                list_meta = dict(meta)

            list_buffer.append(content)

            # Auto-flush if group reaches max_tokens
            if _approx_tokens("\n".join(list_buffer)) >= max_tokens:
                _flush_lists()

        # ── Text / code / formula: flush lists, then split if needed ──────────
        else:
            _flush_lists()
            base = (pending_heading + "\n\n" + content).strip() if pending_heading else content
            pending_heading = ""

            splits = _split_text(base, max_tokens=max_tokens, overlap_tokens=overlap_tokens)
            for split in splits:
                c = {
                    "id":       str(uuid.uuid4()),
                    "raw":      split,
                    "content":  split,
                    "metadata": dict(meta),
                }
                result.append(_apply_lapdog(c))

    # Flush any remaining list buffer and trailing heading
    _flush_lists()
    if pending_heading:
        # Attach dangling heading to the last chunk's context as a text chunk
        last_meta = parsed.chunks[-1].metadata if parsed.chunks else {}
        c = {
            "id":       str(uuid.uuid4()),
            "raw":      pending_heading,
            "content":  pending_heading,
            "metadata": {**last_meta, "type": "heading"},
        }
        result.append(_apply_lapdog(c))

    logger.info(
        f"{parsed.source}: {len(parsed.chunks)} parsed elements → "
        f"{len(result)} retrieval chunks"
    )
    return result


# ── Batch processing ───────────────────────────────────────────────────────────
def chunk_parsed_folder(
    parsed_dir:     Path,
    output_dir:     Path,
    max_tokens:     int = 512,
    overlap_tokens: int = 64,
) -> list[Path]:
    """
    Chunk all *_parsed.json files in parsed_dir and write *_chunks.json files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    json_files = sorted(parsed_dir.glob("*_parsed.json"))

    if not json_files:
        logger.warning(f"No parsed JSON files found in {parsed_dir}")
        return []

    outputs: list[Path] = []
    for jf in json_files:
        out_path = output_dir / jf.name.replace("_parsed.json", "_chunks.json")
        try:
            doc    = load_parsed(jf)
            chunks = chunk_document(doc, max_tokens=max_tokens, overlap_tokens=overlap_tokens)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(chunks, f, indent=2, ensure_ascii=False)
            print(f"  [ok] {jf.name} → {len(chunks)} chunks")
            outputs.append(out_path)
        except Exception as e:
            print(f"  [error] {jf.name}: {e}")
            logger.exception(f"Chunking failed for {jf}")

    return outputs


def load_chunks(json_path: Path) -> list[dict]:
    """Load chunks from a *_chunks.json file."""
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


def load_all_chunks(parsed_dir: Path) -> list[dict]:
    """Load all *_parsed.json from parsed_dir and return flat chunk list."""
    all_chunks: list[dict] = []
    for jf in sorted(parsed_dir.glob("*_parsed.json")):
        try:
            doc    = load_parsed(jf)
            chunks = chunk_document(doc)
            all_chunks.extend(chunks)
        except Exception as e:
            logger.warning(f"Skipping {jf.name}: {e}")
    return all_chunks


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    import yaml

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    cfg = {}
    if Path("config.yaml").exists():
        with open("config.yaml") as f:
            cfg = yaml.safe_load(f) or {}

    c_cfg    = cfg.get("chunking", {})
    path_cfg = cfg.get("paths", {})

    ap = argparse.ArgumentParser(description="Stage 2 — Structure-Aware Chunking")
    ap.add_argument("--parsed-dir", type=Path,
                    default=Path(path_cfg.get("parsed", "parsed")))
    ap.add_argument("--output-dir", type=Path,
                    default=Path(path_cfg.get("parsed", "parsed")))
    ap.add_argument("--max-tokens",     type=int, default=c_cfg.get("max_text_tokens", 512))
    ap.add_argument("--overlap-tokens", type=int, default=c_cfg.get("overlap_tokens", 64))
    args = ap.parse_args()

    outputs = chunk_parsed_folder(
        args.parsed_dir,
        args.output_dir,
        max_tokens=args.max_tokens,
        overlap_tokens=args.overlap_tokens,
    )
    print(f"\nChunked {len(outputs)} document(s) → {args.output_dir}")
