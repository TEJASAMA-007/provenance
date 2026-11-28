"""Step 2: split pages into chunks small enough to embed and retrieve.

Why chunk at all? An embedding squeezes a whole text into one vector. A full
page about five topics becomes a blurry average of all five, and it matches
no specific question well. Smaller chunks give sharper vectors.

Why overlap? If a sentence that answers a question sits on a chunk boundary,
overlap makes sure at least one chunk contains it whole.

Design choices (good interview talking points):
- Chunks never cross page boundaries, so every chunk has exactly one page
  number for citations.
- We split on paragraphs first and only fall back to splitting on words when
  a single paragraph is too long. That keeps sentences together.
- Size is measured in words, a cheap stand-in for tokens (~0.75 words/token).
"""

from __future__ import annotations

import re

from .models import Chunk, Page


def chunk_pages(pages: list[Page], max_words: int = 200, overlap_words: int = 40) -> list[Chunk]:
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")
    chunks: list[Chunk] = []
    for page in pages:
        for i, text in enumerate(_chunk_text(page.text, max_words, overlap_words)):
            chunks.append(
                Chunk(
                    chunk_id=f"{page.doc_id}:p{page.page}:c{i}",
                    doc_id=page.doc_id,
                    page=page.page,
                    text=text,
                )
            )
    return chunks


def _chunk_text(text: str, max_words: int, overlap_words: int) -> list[str]:
    # 1. Break into paragraphs, then into word lists.
    paragraphs = [p.split() for p in re.split(r"\n\s*\n", text) if p.strip()]
    # A paragraph longer than max_words gets cut into pieces on its own.
    units: list[list[str]] = []
    for words in paragraphs:
        step = max_words - overlap_words
        if len(words) <= max_words:
            units.append(words)
        else:
            for start in range(0, len(words), step):
                units.append(words[start : start + max_words])
                if start + max_words >= len(words):
                    break

    # 2. Greedily pack paragraphs into chunks of up to max_words.
    chunks: list[list[str]] = []
    current: list[str] = []
    for words in units:
        if current and len(current) + len(words) > max_words:
            chunks.append(current)
            # Carry the tail of the previous chunk forward as overlap.
            current = current[-overlap_words:] if overlap_words else []
            if len(current) + len(words) > max_words:
                current = []
        current = current + words
    if current:
        chunks.append(current)

    return [" ".join(c) for c in chunks]
