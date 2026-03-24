"""
Stage 1 — Document Ingestion & Parsing
======================================
Converts raw documents (PDF, DOCX, PPTX, HTML, TXT, XBRL …) into a
normalized list of typed chunks with page-level provenance.

Three parsing modes (set in config.yaml → parsing.mode):
  standard  Docling default pipeline  — fast, good for text-layer PDFs
  vlm       Docling + SmolDocling-256M — better for complex/dense layouts
  glmocr    GLM-OCR 0.9B              — best for scanned / no-text-layer PDFs

Output per document: parsed/<stem>_parsed.json
Schema:
  {
    "source":       "filename.pdf",
    "doc_type":     "annual_report",
    "page_count":   42,
    "parse_mode":   "standard",
    "chunks": [
      {
        "id":      "<uuid>",
        "type":    "text|table|figure|heading|list|code|formula",
        "content": "<markdown string>",
        "metadata": {
          "source":   "filename.pdf",
          "doc_type": "annual_report",
          "page":     3,
          "section":  "Management Discussion and Analysis"
        }
      }, …
    ]
  }
"""

from __future__ import annotations

import json
import uuid
import logging
from dataclasses import dataclass, asdict, field
from enum import Enum
from pathlib import Path
from typing import Optional

import yaml
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ── Supported input extensions ─────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".doc", ".pptx", ".ppt",
    ".html", ".htm", ".txt", ".csv", ".xbrl", ".xml", ".md",
}

# ── Document type detection ────────────────────────────────────────────────────

class DocType(str, Enum):
    ANNUAL_REPORT      = "annual_report"
    QUARTERLY_REPORT   = "quarterly_report"
    STRATEGY_NOTE      = "strategy_note"
    OPERATIONAL_UPDATE = "operational_update"
    UNKNOWN            = "unknown"


_DOC_TYPE_KEYWORDS: dict[DocType, list[str]] = {
    DocType.ANNUAL_REPORT:      ["annual", "10-k", "10k", "annual_report", "yearly"],
    DocType.QUARTERLY_REPORT:   ["quarterly", "10-q", "10q", "q1", "q2", "q3", "q4", "quarter"],
    DocType.STRATEGY_NOTE:      ["strategy", "strategic", "roadmap", "vision", "initiative"],
    DocType.OPERATIONAL_UPDATE: ["operational", "operations", "update", "memo", "ops", "status"],
}


def detect_doc_type(path: Path) -> DocType:
    """Infer document type from folder name and filename."""
    haystack = (path.name + " " + str(path.parent)).lower()
    for doc_type, keywords in _DOC_TYPE_KEYWORDS.items():
        if any(kw in haystack for kw in keywords):
            return doc_type
    return DocType.UNKNOWN


# ── Data models ────────────────────────────────────────────────────────────────

@dataclass
class ParsedChunk:
    id:       str
    type:     str          # text | table | figure | heading | list | code | formula
    content:  str          # markdown-formatted content
    metadata: dict = field(default_factory=dict)


@dataclass
class ParsedDocument:
    source:     str
    doc_type:   str
    page_count: int
    parse_mode: str
    chunks:     list[ParsedChunk] = field(default_factory=list)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _page_from_prov(prov) -> int:
    """Extract page number from Docling provenance (handles None gracefully)."""
    if not prov:
        return 1
    try:
        return prov[0].page_no
    except (IndexError, AttributeError):
        return 1


def _make_chunk(
    type_: str,
    content: str,
    source: str,
    doc_type: str,
    page: int,
    section: str,
) -> ParsedChunk:
    return ParsedChunk(
        id=str(uuid.uuid4()),
        type=type_,
        content=content.strip(),
        metadata={
            "source":   source,
            "doc_type": doc_type,
            "page":     page,
            "section":  section,
        },
    )


# ── Docling-based parsers ──────────────────────────────────────────────────────

def _parse_with_docling_standard(path: Path, force_ocr: bool, table_mode: str) -> tuple[list[ParsedChunk], int]:
    """Standard Docling pipeline — TableFormer, optional OCR."""
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.datamodel.base_models import InputFormat
    from docling_core.types.doc import TableItem, TextItem, SectionHeaderItem, ListItem, PictureItem, CodeItem

    pdf_opts = PdfPipelineOptions()
    pdf_opts.do_ocr = True
    pdf_opts.do_table_structure = True
    pdf_opts.table_structure_options.mode = (
        TableFormerMode.ACCURATE if table_mode == "accurate" else TableFormerMode.FAST
    )
    if force_ocr:
        pdf_opts.ocr_options.force_full_page_ocr = True

    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts)}
    )
    result    = converter.convert(str(path))
    doc       = result.document

    chunks:   list[ParsedChunk] = []
    section:  str = ""
    source    = path.name
    doc_type  = detect_doc_type(path).value

    for item, _level in doc.iterate_items():
        page = _page_from_prov(getattr(item, "prov", None))

        if isinstance(item, SectionHeaderItem):
            section = item.text or ""
            chunks.append(_make_chunk("heading", item.text or "", source, doc_type, page, section))

        elif isinstance(item, TableItem):
            try:
                md = item.export_to_markdown(doc)
            except Exception:
                md = str(item)
            if md.strip():
                chunks.append(_make_chunk("table", md, source, doc_type, page, section))

        elif isinstance(item, PictureItem):
            caption = ""
            try:
                caption = item.caption_text(doc) or ""
            except Exception:
                pass
            content = f"[Figure: {caption}]" if caption else "[Figure]"
            chunks.append(_make_chunk("figure", content, source, doc_type, page, section))

        elif isinstance(item, ListItem):
            text = getattr(item, "text", "") or ""
            if text.strip():
                chunks.append(_make_chunk("list", text, source, doc_type, page, section))

        elif isinstance(item, CodeItem):
            text = getattr(item, "text", "") or ""
            if text.strip():
                chunks.append(_make_chunk("code", f"```\n{text}\n```", source, doc_type, page, section))

        elif isinstance(item, TextItem):
            text = item.text or ""
            if text.strip():
                chunks.append(_make_chunk("text", text, source, doc_type, page, section))

    page_count = max((c.metadata["page"] for c in chunks), default=1)
    return chunks, page_count


def _parse_with_docling_vlm(path: Path) -> tuple[list[ParsedChunk], int]:
    """Docling + SmolDocling-256M VLM backend — better for complex layouts."""
    from docling.document_converter import DocumentConverter
    from docling.pipeline.vlm_pipeline import VlmPipeline
    from docling.datamodel.pipeline_options import VlmPipelineOptions
    from docling_core.types.doc import TableItem, TextItem, SectionHeaderItem, ListItem, PictureItem

    vlm_opts  = VlmPipelineOptions()
    converter = DocumentConverter(pipeline_cls=VlmPipeline, pipeline_options=vlm_opts)
    result    = converter.convert(str(path))
    doc       = result.document

    chunks:  list[ParsedChunk] = []
    section: str = ""
    source   = path.name
    doc_type = detect_doc_type(path).value

    for item, _level in doc.iterate_items():
        page = _page_from_prov(getattr(item, "prov", None))

        if isinstance(item, SectionHeaderItem):
            section = item.text or ""
            chunks.append(_make_chunk("heading", item.text or "", source, doc_type, page, section))
        elif isinstance(item, TableItem):
            try:
                md = item.export_to_markdown(doc)
            except Exception:
                md = str(item)
            if md.strip():
                chunks.append(_make_chunk("table", md, source, doc_type, page, section))
        elif isinstance(item, PictureItem):
            caption = ""
            try:
                caption = item.caption_text(doc) or ""
            except Exception:
                pass
            content = f"[Figure: {caption}]" if caption else "[Figure]"
            chunks.append(_make_chunk("figure", content, source, doc_type, page, section))
        elif isinstance(item, ListItem):
            text = getattr(item, "text", "") or ""
            if text.strip():
                chunks.append(_make_chunk("list", text, source, doc_type, page, section))
        elif isinstance(item, TextItem):
            text = item.text or ""
            if text.strip():
                chunks.append(_make_chunk("text", text, source, doc_type, page, section))

    page_count = max((c.metadata["page"] for c in chunks), default=1)
    return chunks, page_count


def _parse_with_glmocr(path: Path) -> tuple[list[ParsedChunk], int]:
    """GLM-OCR 0.9B — highest accuracy for scanned / image-only PDFs."""
    try:
        from glmocr import GLMOCR
    except ImportError:
        raise ImportError(
            "glmocr not installed. Run: pip install glmocr\n"
            "Then download the model: glmocr download"
        )
    import fitz  # PyMuPDF — for PDF → image conversion

    model    = GLMOCR()
    source   = path.name
    doc_type = detect_doc_type(path).value
    chunks:  list[ParsedChunk] = []

    pdf_doc = fitz.open(str(path))
    for page_no, page in enumerate(pdf_doc, start=1):
        pix    = page.get_pixmap(dpi=150)
        img_bytes = pix.tobytes("png")

        try:
            result_md = model.ocr_bytes(img_bytes)
        except Exception as e:
            logger.warning(f"GLM-OCR failed on page {page_no} of {path.name}: {e}")
            continue

        if result_md.strip():
            chunks.append(_make_chunk("text", result_md, source, doc_type, page_no, ""))

    pdf_doc.close()
    return chunks, len(pdf_doc)


# ── Public API ─────────────────────────────────────────────────────────────────

def parse_document(
    path: Path,
    mode:       str  = "standard",
    force_ocr:  bool = False,
    table_mode: str  = "accurate",
    doc_type:   Optional[DocType] = None,
) -> ParsedDocument:
    """
    Parse a single document into a ParsedDocument with typed chunks.

    Args:
        path:       Path to the document file.
        mode:       "standard" | "vlm" | "glmocr"
        force_ocr:  Force full-page OCR even for text-layer PDFs.
        table_mode: "fast" | "accurate" (TableFormer; only for standard mode).
        doc_type:   Override auto-detected document type.
    """
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    resolved_type = doc_type or detect_doc_type(path)
    suffix        = path.suffix.lower()

    # GLM-OCR only supports PDF/image input; fall back to standard for other formats
    if mode == "glmocr" and suffix not in {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif"}:
        logger.warning(f"GLM-OCR does not support {suffix}; falling back to standard mode.")
        mode = "standard"

    logger.info(f"Parsing [{mode}] {path.name} …")

    if mode == "glmocr":
        chunks, page_count = _parse_with_glmocr(path)
    elif mode == "vlm":
        chunks, page_count = _parse_with_docling_vlm(path)
    else:
        chunks, page_count = _parse_with_docling_standard(path, force_ocr, table_mode)

    # Filter empty chunks
    chunks = [c for c in chunks if c.content.strip()]

    return ParsedDocument(
        source     = str(path),
        doc_type   = resolved_type.value,
        page_count = page_count,
        parse_mode = mode,
        chunks     = chunks,
    )


def parse_folder(
    folder:     Path,
    output_dir: Path,
    mode:       str  = "standard",
    force_ocr:  bool = False,
    table_mode: str  = "accurate",
) -> list[Path]:
    """
    Parse all supported documents in *folder* (recursive) and save JSON output.

    Returns list of paths to written JSON files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    doc_files = sorted(
        f for f in folder.rglob("*")
        if f.suffix.lower() in SUPPORTED_EXTENSIONS and f.is_file()
    )

    if not doc_files:
        logger.warning(f"No supported documents found in {folder}")
        return []

    print(f"\nFound {len(doc_files)} document(s) in {folder}\n")
    outputs: list[Path] = []

    for doc_path in tqdm(doc_files, desc="Parsing documents", unit="doc"):
        out_path = output_dir / f"{doc_path.stem}_parsed.json"

        # Skip if already parsed (re-run with --force to override)
        if out_path.exists():
            tqdm.write(f"  [skip] {doc_path.name} — already parsed")
            outputs.append(out_path)
            continue

        try:
            parsed = parse_document(doc_path, mode=mode, force_ocr=force_ocr, table_mode=table_mode)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(asdict(parsed), f, indent=2, ensure_ascii=False)
            tqdm.write(
                f"  [ok] {doc_path.name} → {len(parsed.chunks)} chunks, "
                f"{parsed.page_count} pages  [{parsed.parse_mode}]"
            )
            outputs.append(out_path)
        except Exception as e:
            tqdm.write(f"  [error] {doc_path.name}: {e}")
            logger.exception(f"Failed to parse {doc_path}")

    print(f"\nParsed {len(outputs)}/{len(doc_files)} documents → {output_dir}\n")
    return outputs


def load_parsed(json_path: Path) -> ParsedDocument:
    """Load a previously saved ParsedDocument from JSON."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    data["chunks"] = [ParsedChunk(**c) for c in data["chunks"]]
    return ParsedDocument(**data)


# ── CLI ────────────────────────────────────────────────────────────────────────

def _load_config(config_path: Path = Path("config.yaml")) -> dict:
    if config_path.exists():
        with open(config_path) as f:
            return yaml.safe_load(f) or {}
    return {}


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    cfg = _load_config()
    p_cfg = cfg.get("parsing", {})
    path_cfg = cfg.get("paths", {})

    ap = argparse.ArgumentParser(description="Stage 1 — Document Parsing")
    ap.add_argument("input",  type=Path, help="Document file or folder")
    ap.add_argument("--output", type=Path,
                    default=Path(path_cfg.get("parsed", "parsed")))
    ap.add_argument("--mode",  choices=["standard", "vlm", "glmocr"],
                    default=p_cfg.get("mode", "standard"))
    ap.add_argument("--force-ocr", action="store_true",
                    default=p_cfg.get("force_ocr", False))
    ap.add_argument("--table-mode", choices=["fast", "accurate"],
                    default=p_cfg.get("table_mode", "accurate"))
    ap.add_argument("--force", action="store_true",
                    help="Re-parse even if output JSON already exists")
    args = ap.parse_args()

    if args.input.is_file():
        parsed = parse_document(
            args.input,
            mode=args.mode,
            force_ocr=args.force_ocr,
            table_mode=args.table_mode,
        )
        args.output.mkdir(parents=True, exist_ok=True)
        out = args.output / f"{args.input.stem}_parsed.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(asdict(parsed), f, indent=2, ensure_ascii=False)
        print(f"\nSaved → {out}")
        print(f"  {len(parsed.chunks)} chunks | {parsed.page_count} pages | mode: {parsed.parse_mode}")
    else:
        parse_folder(
            args.input,
            args.output,
            mode=args.mode,
            force_ocr=args.force_ocr,
            table_mode=args.table_mode,
        )
