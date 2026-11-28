"""Step 1: turn a PDF into a list of pages of text.

Two parsers:
- pdfplumber (default): fast, pure Python, fine for text-heavy PDFs.
- Docling (optional, `pip install -e .[docling]`): understands layout and
  tables, much better for annual reports. Slower and pulls in ML models.

Both return the same thing, a list of `Page`, so the rest of the pipeline
doesn't care which one ran.
"""

from __future__ import annotations

from pathlib import Path

from .models import Page


def parse_pdf(path: str | Path, parser: str = "pdfplumber") -> list[Page]:
    path = Path(path)
    if parser == "docling":
        return _parse_docling(path)
    if parser == "pdfplumber":
        return _parse_pdfplumber(path)
    raise ValueError(f"unknown parser: {parser!r}")


def _parse_pdfplumber(path: Path) -> list[Page]:
    import pdfplumber

    pages = []
    with pdfplumber.open(path) as pdf:
        for i, p in enumerate(pdf.pages, start=1):
            text = p.extract_text() or ""
            if text.strip():  # skip blank / image-only pages
                pages.append(Page(doc_id=path.stem, page=i, text=text))
    return pages


def _parse_docling(path: Path) -> list[Page]:
    try:
        from docling.document_converter import DocumentConverter
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("Docling not installed. Run: pip install -e '.[docling]'") from e

    doc = DocumentConverter().convert(str(path)).document
    # Export page by page so page numbers stay correct. Tables come out as
    # markdown tables, which embed far better than jumbled cell text.
    pages = []
    for page_no in sorted(doc.pages.keys()):
        text = doc.export_to_markdown(page_no=page_no)
        if text.strip():
            pages.append(Page(doc_id=path.stem, page=page_no, text=text))
    return pages


def parse_folder(folder: str | Path, parser: str = "pdfplumber") -> list[Page]:
    pages: list[Page] = []
    for pdf in sorted(Path(folder).glob("*.pdf")):
        pages.extend(parse_pdf(pdf, parser=parser))
    return pages
