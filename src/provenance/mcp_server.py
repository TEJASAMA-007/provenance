"""MCP server: lets Claude, Cursor or any MCP client search your documents.

MCP (Model Context Protocol) is a standard way for AI apps to call tools. This
server exposes three tools over an index built with `provenance ingest`:

- search_documents(query, k)  top-k chunks with doc, page and score
- list_documents()            which documents are indexed, and how many pages
- read_page(doc_id, page)     full text of one page, to read around a hit

Notice there's no "answer the question" tool. The client is already an LLM, so
we hand it the evidence with page numbers and let it write the answer and the
citations. That keeps this server cheap, fast and free of any API key.

Run it:

    PROVENANCE_INDEX=indexes/qwen provenance-mcp

Claude Desktop config (claude_desktop_config.json):

    {"mcpServers": {"provenance": {
        "command": "provenance-mcp",
        "env": {"PROVENANCE_INDEX": "/absolute/path/to/indexes/qwen"}}}}
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel

from .pipeline import Index, load_index

MAX_K = 20


class Passage(BaseModel):
    doc_id: str
    page: int
    score: float
    text: str


class DocumentInfo(BaseModel):
    doc_id: str
    pages: int
    chunks: int


class PageText(BaseModel):
    doc_id: str
    page: int
    text: str


def create_server(index: Index | str | Path):
    """Build the server. Takes an Index (handy in tests) or an index folder."""
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError  # message reaches the model

    if not isinstance(index, Index):
        index = load_index(index)

    # Group chunks by page once, so read_page is a dictionary lookup.
    by_page: dict[tuple[str, int], list] = defaultdict(list)
    for c in index.store.chunks:
        by_page[(c.doc_id, c.page)].append(c)

    server = MCPServer(
        name="provenance",
        instructions=(
            "Search the user's indexed PDFs. Use search_documents first, then "
            "read_page for more context. Always cite answers as (doc_id, p<page>)."
        ),
    )

    @server.tool()
    def search_documents(query: str, k: int = 5) -> list[Passage]:
        """Find the passages most relevant to a question. Returns doc_id, page, score and text."""
        if not query.strip():
            raise ToolError("query must not be empty")
        k = max(1, min(k, MAX_K))
        return [
            Passage(doc_id=h.chunk.doc_id, page=h.chunk.page, score=round(h.score, 4), text=h.chunk.text)
            for h in index.search(query, k=k)
        ]

    @server.tool()
    def list_documents() -> list[DocumentInfo]:
        """List the indexed documents with their page and chunk counts."""
        pages: dict[str, set[int]] = defaultdict(set)
        chunks: dict[str, int] = defaultdict(int)
        for doc_id, page in by_page:
            pages[doc_id].add(page)
            chunks[doc_id] += len(by_page[(doc_id, page)])
        return [DocumentInfo(doc_id=d, pages=len(pages[d]), chunks=chunks[d]) for d in sorted(pages)]

    @server.tool()
    def read_page(doc_id: str, page: int) -> PageText:
        """Return the text of one page of a document (1-based page number)."""
        found = by_page.get((doc_id, page))
        if not found:
            raise ToolError(f"no text for {doc_id} page {page}; call list_documents to see what's indexed")
        return PageText(doc_id=doc_id, page=page, text=_join_chunks([c.text for c in found]))

    return server


def _join_chunks(texts: list[str]) -> str:
    """Stitch a page's chunks back together, dropping the words repeated by overlap."""
    out = texts[0].split()
    for t in texts[1:]:
        words = t.split()
        # Find the longest prefix of this chunk that is a suffix of what we have.
        overlap = 0
        for n in range(min(len(out), len(words)), 0, -1):
            if out[-n:] == words[:n]:
                overlap = n
                break
        out.extend(words[overlap:])
    return " ".join(out)


def main() -> None:
    index_dir = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PROVENANCE_INDEX")
    if not index_dir:
        sys.exit("usage: provenance-mcp INDEX_DIR   (or set PROVENANCE_INDEX)")
    create_server(index_dir).run("stdio")


if __name__ == "__main__":
    main()
