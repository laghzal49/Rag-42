import json
import pickle
import re
import sys
import time
from pathlib import Path

from tqdm import tqdm

from src.chunking import chunk_file, Chunk

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
INDEXED_SUFFIXES = (".py", ".md", ".markdown", ".txt", ".rst")


def tokenize(text: str) -> list[str]:
    """Lowercase word/identifier tokenizer used for both indexing and queries."""
    return [t.lower() for t in TOKEN_RE.findall(text)]


def iter_source_files(raw_root: Path) -> list[Path]:
    """All files under raw_root whose suffix chunk_file knows how to handle."""
    return [
        p
        for p in raw_root.rglob("*")
        if p.is_file() and p.suffix in INDEXED_SUFFIXES
    ]


def build_index(
    raw_root: Path,
    processed_dir: Path,
    max_chunk_size: int,
) -> None:
    """Chunk every file under raw_root, build a BM25 index, and persist both
    under processed_dir.

    Args:
        raw_root: root of the corpus to ingest (e.g. data/raw/).
        processed_dir: directory to write chunks.json and bm25.pkl into.
        max_chunk_size: max characters per chunk, forwarded to chunk_file.
    """
    start = time.monotonic()
    processed_dir.mkdir(parents=True, exist_ok=True)

    files = iter_source_files(raw_root)
    chunks: list[Chunk] = []
    for path in tqdm(files, desc="Chunking", unit="file"):
        try:
            chunks.extend(chunk_file(path, raw_root, max_chunk_size))
        except Exception as e:
            print(f"skipping {path}: {e}", file=sys.stderr)

    tokenized: list[list[str]] = []
    for chunk in tqdm(chunks, desc="Tokenizing", unit="chunk"):
        tokenized.append(tokenize(chunk.text))

    bm25 = BM25Okapi(tokenized)

    chunks_path = processed_dir / "chunks.json"
    with chunks_path.open("w", encoding="utf-8") as f:
        json.dump([c.model_dump() for c in chunks], f)

    bm25_path = processed_dir / "bm25.pkl"
    with bm25_path.open("wb") as f:
        pickle.dump(bm25, f)

    elapsed = time.monotonic() - start
    print(
        f"Ingestion complete! Indexed {len(chunks)} chunks under {processed_dir}/ "
        f"({elapsed:.1f}s)"
    )
