"""Step 7: the logic behind the web app, with no web framework in it.

Keeping this separate from FastAPI means it's tested directly, and the app
file (`app.py`) is a thin layer that only deals with HTTP.

Two sources of documents:
- the built-in sample library: this project's own README and walkthrough,
  split into sections, so visitors can ask "how does chunking work?" and get
  answers cited back to the docs;
- the visitor's own PDF. The browser extracts the text (pdf.js) and sends only
  pages of text, so large PDFs don't hit the serverless upload limit and no
  file is ever stored.

Retrieval here is BM25: no model to download, builds an index in milliseconds,
which matters on a serverless function. Indexes for uploaded documents are
cached by a hash of their text, so follow-up questions on the same document
skip re-indexing while the function instance stays warm.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from .answer import answer_question
from .bm25 import BM25Retriever
from .chunk import chunk_pages
from .llm import LLM
from .models import Page

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_FILES = {"README": ROOT / "README.md", "WALKTHROUGH": ROOT / "docs" / "WALKTHROUGH.md"}

MAX_QUESTION_CHARS = 500
MAX_PAGES = 2000
MAX_TOTAL_CHARS = 4_000_000  # Vercel caps request bodies at 4.5 MB
MAX_K = 10

SAMPLE_QUESTIONS = [
    "Why is evaluation built before the chatbot?",
    "How does chunking work, and why do chunks never cross pages?",
    "What does the MCP server expose?",
    "How are invented citations caught?",
]


class BadRequest(ValueError):
    """Input the client should fix (maps to HTTP 400)."""


@dataclass
class Section:
    doc_id: str
    page: int
    title: str


def split_markdown(doc_id: str, text: str) -> tuple[list[Page], list[Section]]:
    """Each `## ` heading starts a new 'page', so citations point at a section."""
    parts = re.split(r"(?m)^## ", text)
    pages, sections = [], []
    for i, part in enumerate(parts, start=1):
        part = part.strip()
        if not part:
            continue
        title = part.splitlines()[0].lstrip("# ").strip() if i > 1 else "Introduction"
        body = part if i == 1 else "## " + part
        pages.append(Page(doc_id=doc_id, page=len(pages) + 1, text=body))
        sections.append(Section(doc_id, len(sections) + 1, title))
    return pages, sections


_sample: tuple[BM25Retriever, list[Section]] | None = None


def sample_library() -> tuple[BM25Retriever, list[Section]]:
    global _sample
    if _sample is None:
        pages, sections = [], []
        for doc_id, path in SAMPLE_FILES.items():
            p, s = split_markdown(doc_id, path.read_text(encoding="utf-8"))
            pages += p
            sections += s
        _sample = (BM25Retriever(chunk_pages(pages, max_words=150, overlap_words=30)), sections)
    return _sample


def validate_pages(raw) -> list[Page]:
    if not isinstance(raw, list) or not raw:
        raise BadRequest("pages must be a non-empty list")
    if len(raw) > MAX_PAGES:
        raise BadRequest(f"too many pages (max {MAX_PAGES})")
    pages, total = [], 0
    for i, p in enumerate(raw):
        if not isinstance(p, dict):
            raise BadRequest(f"pages[{i}] must be an object")
        doc_id, page, text = p.get("doc_id"), p.get("page"), p.get("text")
        if not isinstance(doc_id, str) or not doc_id.strip() or len(doc_id) > 120:
            raise BadRequest(f"pages[{i}].doc_id must be a short string")
        if not isinstance(page, int) or isinstance(page, bool) or page < 1:
            raise BadRequest(f"pages[{i}].page must be a positive integer")
        if not isinstance(text, str):
            raise BadRequest(f"pages[{i}].text must be a string")
        total += len(text)
        if text.strip():
            pages.append(Page(doc_id=doc_id.strip(), page=page, text=text))
    if total > MAX_TOTAL_CHARS:
        raise BadRequest("document text is too large")
    if not pages:
        raise BadRequest("no text found in the document (is it a scanned PDF?)")
    return pages


class _LRU(OrderedDict):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.size = size

    def get_or_build(self, key, build):
        if key in self:
            self.move_to_end(key)
            return self[key], True
        value = build()
        self[key] = value
        if len(self) > self.size:
            self.popitem(last=False)
        return value, False


_upload_cache = _LRU(size=8)


def _upload_retriever(pages: list[Page]) -> tuple[BM25Retriever, bool]:
    digest = hashlib.sha256(
        json.dumps([(p.doc_id, p.page, p.text) for p in pages]).encode()
    ).hexdigest()
    return _upload_cache.get_or_build(digest, lambda: BM25Retriever(chunk_pages(pages)))


def ask(payload: dict, llm: LLM) -> dict:
    """Validate a request, retrieve, answer, and return a JSON-ready dict."""
    if not isinstance(payload, dict):
        raise BadRequest("body must be a JSON object")
    question = payload.get("question")
    if not isinstance(question, str) or not question.strip():
        raise BadRequest("question is required")
    question = question.strip()
    if len(question) > MAX_QUESTION_CHARS:
        raise BadRequest(f"question is too long (max {MAX_QUESTION_CHARS} characters)")
    k = payload.get("k", 5)
    if not isinstance(k, int) or isinstance(k, bool):
        raise BadRequest("k must be an integer")
    k = max(1, min(k, MAX_K))

    t0 = time.perf_counter()
    if payload.get("pages") is None:
        retriever, sections = sample_library()
        source, cached = "sample", True
        titles = {(s.doc_id, s.page): s.title for s in sections}
    else:
        retriever, cached = _upload_retriever(validate_pages(payload["pages"]))
        source, titles = "upload", {}
    t_index = time.perf_counter()

    answer = answer_question(question, retriever.search, llm, k=k)
    t_done = time.perf_counter()

    def label(doc_id, page):
        return titles.get((doc_id, page))

    return {
        "question": question,
        "answer": answer.text,
        "refused": answer.refused,
        "citations": [
            {"n": c.n, "doc_id": c.doc_id, "page": c.page, "title": label(c.doc_id, c.page)}
            for c in sorted(answer.citations, key=lambda c: c.n)
        ],
        "invalid_citations": answer.invalid_citations,
        "sources": [
            {"n": i, "doc_id": h.chunk.doc_id, "page": h.chunk.page, "title": label(h.chunk.doc_id, h.chunk.page),
             "score": round(h.score, 3), "text": h.chunk.text}
            for i, h in enumerate(answer.sources, start=1)
        ],
        "meta": {
            "source": source,
            "unit": "section" if source == "sample" else "page",
            "retriever": retriever.name,
            "model": llm.model,
            "index_cached": cached,
            "chunks": len(retriever.chunks),
            "ms_index": round((t_index - t0) * 1000),
            "ms_answer": round((t_done - t_index) * 1000),
        },
    }


def sample_info() -> dict:
    retriever, sections = sample_library()
    return {
        "documents": sorted({s.doc_id for s in sections}),
        "sections": [{"doc_id": s.doc_id, "page": s.page, "title": s.title} for s in sections],
        "chunks": len(retriever.chunks),
        "questions": SAMPLE_QUESTIONS,
    }
