"""Plain data types shared across the pipeline.

Everything carries `doc_id` and `page` so that any answer can be traced back
to a page in a source PDF. That traceability is what makes evaluation and
citations possible later.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Page:
    doc_id: str  # file name without extension, e.g. "infosys-ar-2025"
    page: int  # 1-based page number, same as a PDF viewer shows
    text: str


@dataclass
class Chunk:
    chunk_id: str  # f"{doc_id}:p{page}:c{index}"
    doc_id: str
    page: int
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class SearchHit:
    chunk: Chunk
    score: float  # higher is more similar
