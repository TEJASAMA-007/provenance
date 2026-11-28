"""Talk to the MCP server through a real MCP client, in-process."""

import asyncio
import json

import pytest

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402

from provenance.mcp_server import _join_chunks, create_server  # noqa: E402
from provenance.pipeline import ingest_folder  # noqa: E402


@pytest.fixture
def server(pdf_dir, tmp_path):
    ingest_folder(pdf_dir, tmp_path / "idx")
    return create_server(tmp_path / "idx")  # load from disk, like the real thing


def call(server, tool, args=None):
    async def go():
        async with Client(server) as client:
            return await client.call_tool(tool, args or {})

    return asyncio.run(go())


def payload(result):
    assert not result.is_error, result.content
    data = result.structured_content
    return data.get("result", data)  # lists come wrapped as {"result": [...]}


def test_lists_the_three_tools(server):
    async def go():
        async with Client(server) as client:
            return {t.name for t in (await client.list_tools()).tools}

    assert asyncio.run(go()) == {"search_documents", "list_documents", "read_page"}


def test_search_returns_cited_passages(server):
    hits = payload(call(server, "search_documents", {"query": "carbon emissions cut", "k": 2}))
    assert len(hits) == 2
    assert hits[0]["doc_id"] == "acme-ar-2025" and hits[0]["page"] == 3
    assert "18 percent" in hits[0]["text"]


def test_k_is_clamped(server):
    hits = payload(call(server, "search_documents", {"query": "revenue", "k": 999}))
    assert len(hits) <= 20


def test_empty_query_is_an_error(server):
    assert call(server, "search_documents", {"query": "   "}).is_error


def test_list_documents(server):
    docs = payload(call(server, "list_documents"))
    assert docs == [{"doc_id": "acme-ar-2025", "pages": 3, "chunks": 3}]


def test_read_page_and_missing_page(server):
    page = payload(call(server, "read_page", {"doc_id": "acme-ar-2025", "page": 2}))
    assert "Rs 4,250 crore" in page["text"]
    bad = call(server, "read_page", {"doc_id": "acme-ar-2025", "page": 99})
    assert bad.is_error and "list_documents" in json.dumps([c.model_dump() for c in bad.content])


def test_join_chunks_removes_overlap():
    assert _join_chunks(["a b c d", "c d e f", "f g"]) == "a b c d e f g"
    assert _join_chunks(["a b", "x y"]) == "a b x y"
