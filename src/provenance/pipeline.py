"""Glue: ingest a folder of PDFs into an index, and query it.

The index is saved to disk as two files:
- index.npz      vectors + chunk text (MemoryStore)
- index.json     which embedder built it and chunk settings, so queries use the
                 same embedder. Mixing embedders silently breaks retrieval.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

from .chunk import chunk_pages
from .embed import Embedder, TfidfEmbedder, get_embedder
from .models import Chunk, Page, SearchHit
from .parse import parse_folder
from .store import MemoryStore


@dataclass
class Index:
    embedder: Embedder
    store: MemoryStore

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        return self.store.search(self.embedder.embed_query(query), k=k)


def build_index(
    pages: list[Page],
    embedder: Embedder,
    max_words: int = 200,
    overlap_words: int = 40,
) -> Index:
    chunks: list[Chunk] = chunk_pages(pages, max_words=max_words, overlap_words=overlap_words)
    if not chunks:
        raise ValueError("no text found: are the PDFs scanned images? Try --parser docling")
    texts = [c.text for c in chunks]
    embedder.fit(texts)
    store = MemoryStore()
    store.add(chunks, embedder.embed_documents(texts))
    return Index(embedder=embedder, store=store)


def ingest_folder(
    pdf_dir: str | Path,
    out_dir: str | Path,
    embedder_name: str = "tfidf",
    parser: str = "pdfplumber",
    max_words: int = 200,
    overlap_words: int = 40,
) -> Index:
    pages = parse_folder(pdf_dir, parser=parser)
    index = build_index(pages, get_embedder(embedder_name), max_words, overlap_words)
    save_index(index, out_dir, {"parser": parser, "max_words": max_words, "overlap_words": overlap_words})
    return index


def save_index(index: Index, out_dir: str | Path, settings: dict | None = None) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    index.store.save(out / "index.npz")
    info = {"embedder": index.embedder.name, "n_chunks": len(index.store.chunks), **(settings or {})}
    (out / "index.json").write_text(json.dumps(info, indent=2))
    if isinstance(index.embedder, TfidfEmbedder):
        # TF-IDF's vocabulary is part of the model, so it must be saved too.
        # (Only ever unpickle files you created yourself.)
        with open(out / "tfidf.pkl", "wb") as f:
            pickle.dump(index.embedder._vec, f)


def load_index(out_dir: str | Path) -> Index:
    out = Path(out_dir)
    info = json.loads((out / "index.json").read_text())
    embedder = get_embedder(info["embedder"])
    if isinstance(embedder, TfidfEmbedder):
        with open(out / "tfidf.pkl", "rb") as f:
            embedder._vec = pickle.load(f)
        embedder.dim = len(embedder._vec.vocabulary_)
    return Index(embedder=embedder, store=MemoryStore.load(out / "index.npz"))
