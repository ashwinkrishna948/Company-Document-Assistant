"""
Stage 3 — Hybrid Embedding + ChromaDB Index
============================================
Embeds all chunks with BAAI/bge-m3 (dense, MPS) and builds a
BM25 sparse index alongside, both persisted to disk.

ChromaDB stores:
  - dense vectors (bge-m3, 1024-dim)
  - chunk text (content = LAPDoc-prefixed markdown)
  - full metadata (source, doc_type, page, section, type)

BM25 index stored as a JSON-serialised pickle alongside ChromaDB.

Both are needed for Stage 4 hybrid retrieval.
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Optional

import yaml
from tqdm import tqdm

logger = logging.getLogger(__name__)

COLLECTION_NAME = "leadership_docs"
BM25_INDEX_PATH = "bm25_index.pkl"
CHUNK_STORE_PATH = "chunk_store.json"  # id → chunk mapping for BM25 result lookup


# ── Embedding model ────────────────────────────────────────────────────────────

def _load_embedder(model_name: str = "BAAI/bge-m3", device: str = "mps"):
    """Load BAAI/bge-m3 via sentence-transformers.

    Note: bge-m3 uses XLM-RoBERTa which has known MPS memory issues with
    scaled_dot_product_attention on Apple Silicon (buffer size errors at scale).
    We run on CPU which is fast enough for batch encoding (~30s for 800 chunks).
    """
    from sentence_transformers import SentenceTransformer
    import torch

    # bge-m3 (XLM-RoBERTa) hits MPS memory limits at scale — use CPU
    if device == "mps":
        logger.info(f"bge-m3: using CPU (MPS has known attention buffer limits for this model)")
        device = "cpu"

    if not torch.backends.mps.is_available() and device == "mps":
        device = "cpu"

    logger.info(f"Loading embedding model {model_name} on {device} …")
    model = SentenceTransformer(model_name, device=device)
    return model


def _embed_batch(
    model,
    texts: list[str],
    batch_size: int = 32,
    show_progress: bool = True,
) -> list[list[float]]:
    """Embed texts in batches; returns list of float vectors."""
    all_embeddings: list[list[float]] = []
    iterator = range(0, len(texts), batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="Embedding chunks", unit="batch")

    for i in iterator:
        batch = texts[i : i + batch_size]
        vecs  = model.encode(
            batch,
            normalize_embeddings=True,   # cosine similarity via dot product
            show_progress_bar=False,
        )
        all_embeddings.extend(vecs.tolist())

    return all_embeddings


# ── BM25 index ─────────────────────────────────────────────────────────────────

def _normalize_financial(text: str) -> str:
    """Normalize common financial notation variants before BM25 indexing/querying.

    Ensures BM25 can match across notation styles:
      FY2023 / FY 2023 → fiscal 2023
      Q1/Q2/Q3/Q4      → first/second/third/fourth quarter
      $51.2B / $51.2bn → 51 billion
      $5,070M / $5.1m  → 5 million
    """
    import re
    # FY20XX → fiscal 20XX
    text = re.sub(r"\bFY\s?(\d{4})\b", r"fiscal \1", text, flags=re.I)
    # FY2X (short form) → fiscal 202X
    text = re.sub(r"\bFY\s?(\d{2})\b", lambda m: f"fiscal 20{m.group(1)}", text, flags=re.I)
    # Q1-Q4 → written-out quarter
    _quarters = {"1": "first", "2": "second", "3": "third", "4": "fourth"}
    text = re.sub(r"\bQ([1-4])\b", lambda m: f"{_quarters[m.group(1)]} quarter", text, flags=re.I)
    # $51.2B / $51.2bn → 51 billion
    text = re.sub(r"\$[\d,.]+\s*[Bb][Nn]?\b", lambda m: m.group().replace("$","").split("B")[0].split("b")[0].strip() + " billion", text)
    # $5,070M / $5.1m → 5 million
    text = re.sub(r"\$[\d,.]+\s*[Mm]\b", lambda m: m.group().replace("$","").split("M")[0].split("m")[0].strip() + " million", text)
    return text


def _tokenize(text: str) -> list[str]:
    """Whitespace + lowercase tokenizer for BM25 with financial notation normalization."""
    import re
    return re.findall(r"\w+", _normalize_financial(text).lower())


def _bm25_text(chunk: dict) -> str:
    """Build BM25-indexed text: section header prepended to raw content.

    Prepending the section name means queries like 'balance sheet total assets'
    will score p.61's CONSOLIDATED BALANCE SHEETS section highly even when the
    query doesn't use the exact table header phrase.
    """
    section = chunk.get("metadata", {}).get("section", "")
    raw     = chunk.get("raw", "")
    return f"{section}\n{raw}" if section else raw


def _build_bm25(chunks: list[dict]):
    """Build a BM25Okapi index over chunk text (section header + raw content)."""
    from rank_bm25 import BM25Okapi

    corpus = [_tokenize(_bm25_text(c)) for c in chunks]
    return BM25Okapi(corpus)


# ── ChromaDB ──────────────────────────────────────────────────────────────────

def _get_collection(chroma_path: str):
    """Get or create the ChromaDB persistent collection."""
    import chromadb

    client     = chromadb.PersistentClient(path=chroma_path)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    return client, collection


# ── Public API ─────────────────────────────────────────────────────────────────

def build_index(
    chunks:          list[dict],
    chroma_path:     str = "chroma_db",
    embedding_model: str = "BAAI/bge-m3",
    device:          str = "mps",
    batch_size:      int = 32,
    overwrite:       bool = False,
) -> None:
    """
    Embed chunks and persist to ChromaDB + BM25 index.

    Args:
        chunks:          Flat list of chunk dicts from Stage 2.
        chroma_path:     Directory for ChromaDB persistence.
        embedding_model: HuggingFace model name for dense embeddings.
        device:          Torch device for embedding ("mps", "cpu", "cuda").
        batch_size:      Embedding batch size.
        overwrite:       If True, drop existing collection before indexing.
    """
    if not chunks:
        raise ValueError("No chunks to index.")

    chroma_dir = Path(chroma_path)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    client, collection = _get_collection(chroma_path)

    if overwrite and collection.count() > 0:
        logger.info("Overwrite=True — dropping existing collection and chunk store …")
        client.delete_collection(COLLECTION_NAME)
        _, collection = _get_collection(chroma_path)
        # Also clear chunk store and BM25 index so stale chunks don't accumulate
        store_path = chroma_dir / CHUNK_STORE_PATH
        bm25_path  = chroma_dir / BM25_INDEX_PATH
        if store_path.exists():
            store_path.unlink()
        if bm25_path.exists():
            bm25_path.unlink()

    existing_ids = set(collection.get(include=[])["ids"]) if collection.count() > 0 else set()
    new_chunks   = [c for c in chunks if c["id"] not in existing_ids]

    if not new_chunks:
        print(f"Index already contains all {len(chunks)} chunks — nothing to add.")
        return

    print(f"\nIndexing {len(new_chunks)} new chunks (skipping {len(existing_ids)} existing) …")

    # ── Dense embeddings ──────────────────────────────────────────────────────
    embedder   = _load_embedder(embedding_model, device)
    texts      = [c["content"] for c in new_chunks]
    embeddings = _embed_batch(embedder, texts, batch_size=batch_size)

    # ── Add to ChromaDB in batches of 500 (ChromaDB limit) ───────────────────
    chroma_batch = 500
    for i in tqdm(range(0, len(new_chunks), chroma_batch), desc="Writing to ChromaDB", unit="batch"):
        batch_chunks = new_chunks[i : i + chroma_batch]
        batch_embs   = embeddings[i : i + chroma_batch]

        collection.add(
            ids        = [c["id"] for c in batch_chunks],
            embeddings = batch_embs,
            documents  = [c["content"] for c in batch_chunks],
            metadatas  = [c["metadata"] for c in batch_chunks],
        )

    print(f"  ChromaDB collection '{COLLECTION_NAME}': {collection.count()} total chunks")

    # ── BM25 index (built over ALL chunks including previously indexed) ───────
    # Load chunk store to get previously indexed chunks
    store_path = chroma_dir / CHUNK_STORE_PATH
    chunk_store: dict[str, dict] = {}
    if store_path.exists():
        with open(store_path, encoding="utf-8") as f:
            chunk_store = json.load(f)

    for c in new_chunks:
        chunk_store[c["id"]] = c

    with open(store_path, "w", encoding="utf-8") as f:
        json.dump(chunk_store, f, ensure_ascii=False)

    all_chunks = list(chunk_store.values())
    bm25       = _build_bm25(all_chunks)

    bm25_path = chroma_dir / BM25_INDEX_PATH
    with open(bm25_path, "wb") as f:
        pickle.dump({"bm25": bm25, "ids": [c["id"] for c in all_chunks]}, f)

    print(f"  BM25 index: {len(all_chunks)} chunks → {bm25_path}")
    print(f"\nIndex build complete.\n")


def index_stats(chroma_path: str = "chroma_db") -> dict:
    """Return basic stats about the current index."""
    _, collection = _get_collection(chroma_path)
    store_path    = Path(chroma_path) / CHUNK_STORE_PATH

    chunk_store: dict = {}
    if store_path.exists():
        with open(store_path, encoding="utf-8") as f:
            chunk_store = json.load(f)

    doc_types: dict[str, int] = {}
    sources:   set[str]       = set()
    for c in chunk_store.values():
        m = c.get("metadata", {})
        dt = m.get("doc_type", "unknown")
        doc_types[dt] = doc_types.get(dt, 0) + 1
        sources.add(m.get("source", "unknown"))

    return {
        "total_chunks":   collection.count(),
        "total_documents": len(sources),
        "doc_type_counts": doc_types,
        "sources":         sorted(sources),
    }


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.stage2_chunk import load_all_chunks

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    cfg = {}
    if Path("config.yaml").exists():
        with open("config.yaml") as f:
            cfg = yaml.safe_load(f) or {}

    r_cfg    = cfg.get("retrieval", {})
    path_cfg = cfg.get("paths", {})

    ap = argparse.ArgumentParser(description="Stage 3 — Build Hybrid Index")
    ap.add_argument("--parsed-dir",  type=Path,
                    default=Path(path_cfg.get("parsed", "parsed")))
    ap.add_argument("--chroma-path", type=str,
                    default=path_cfg.get("chroma_db", "chroma_db"))
    ap.add_argument("--embedding-model", type=str,
                    default=r_cfg.get("embedding_model", "BAAI/bge-m3"))
    ap.add_argument("--device", type=str,
                    default=r_cfg.get("device", "mps"))
    ap.add_argument("--overwrite", action="store_true",
                    help="Drop and rebuild the entire index")
    args = ap.parse_args()

    chunks = load_all_chunks(args.parsed_dir)
    print(f"Loaded {len(chunks)} chunks from {args.parsed_dir}")

    build_index(
        chunks,
        chroma_path=args.chroma_path,
        embedding_model=args.embedding_model,
        device=args.device,
        overwrite=args.overwrite,
    )

    stats = index_stats(args.chroma_path)
    print("\nIndex stats:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
