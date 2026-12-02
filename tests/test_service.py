import pytest

from provenance import service
from provenance.answer import REFUSAL
from provenance.service import BadRequest, ask, sample_info, split_markdown


class EchoLLM:
    """Cites source [1] and quotes its first words, so tests can see what was retrieved."""

    model = "echo"

    def __init__(self):
        self.prompts = []

    def chat(self, system, user):
        self.prompts.append(user)
        first = user.split("\n", 2)[2] if user.count("\n") >= 2 else ""
        return f"{first[:60]} [1]."


def pages(*texts, doc="report"):
    return [{"doc_id": doc, "page": i, "text": t} for i, t in enumerate(texts, start=1)]


def test_split_markdown_makes_one_page_per_section():
    p, s = split_markdown("D", "# Title\nintro\n\n## One\nalpha\n\n## Two\nbeta\n")
    assert [x.page for x in p] == [1, 2, 3]
    assert [x.title for x in s] == ["Introduction", "One", "Two"]
    assert p[2].text.startswith("## Two")


def test_sample_library_answers_about_the_project():
    info = sample_info()
    assert info["documents"] == ["README", "WALKTHROUGH"]
    assert any("chunk" in s["title"].lower() for s in info["sections"])
    r = ask({"question": "how does chunking work and why use overlap?"}, EchoLLM())
    assert r["meta"]["source"] == "sample" and r["meta"]["unit"] == "section"
    titles = [x["title"] for x in r["sources"][:3]]
    assert any("chunk.py" in t for t in titles), titles
    assert r["citations"][0]["title"] == r["sources"][0]["title"]


def test_uploaded_pages_are_searched_and_cited():
    body = {"question": "How much did emissions fall?",
            "pages": pages("Revenue grew to Rs 4,250 crore.", "Carbon emissions fell 18 percent.")}
    r = ask(body, EchoLLM())
    assert r["meta"]["source"] == "upload" and r["meta"]["unit"] == "page"
    assert r["sources"][0]["page"] == 2
    assert r["citations"] == [{"n": 1, "doc_id": "report", "page": 2, "title": None}]


def test_upload_index_is_cached_between_questions():
    service._upload_cache.clear()
    body = {"question": "revenue?", "pages": pages("Revenue grew.", "Other text.")}
    assert ask(body, EchoLLM())["meta"]["index_cached"] is False
    assert ask({**body, "question": "growth?"}, EchoLLM())["meta"]["index_cached"] is True


def test_k_is_clamped():
    r = ask({"question": "chunking", "k": 50}, EchoLLM())
    assert len(r["sources"]) <= service.MAX_K


def test_refusal_passes_through():
    class Refuser:
        model = "r"

        def chat(self, s, u):
            return REFUSAL

    r = ask({"question": "What is the CEO's favourite colour?"}, Refuser())
    assert r["refused"] and r["citations"] == []


@pytest.mark.parametrize("body, msg", [
    ({}, "question is required"),
    ({"question": "   "}, "question is required"),
    ({"question": "x" * 501}, "too long"),
    ({"question": "q", "k": "5"}, "k must be an integer"),
    ({"question": "q", "pages": []}, "non-empty list"),
    ({"question": "q", "pages": [{"doc_id": "d", "page": 0, "text": "t"}]}, "positive integer"),
    ({"question": "q", "pages": [{"doc_id": "d", "page": True, "text": "t"}]}, "positive integer"),
    ({"question": "q", "pages": [{"doc_id": "", "page": 1, "text": "t"}]}, "doc_id"),
    ({"question": "q", "pages": [{"doc_id": "d", "page": 1, "text": "   "}]}, "scanned"),
    ({"question": "q", "pages": [{"doc_id": "d", "page": 1, "text": "x" * 4_000_001}]}, "too large"),
])
def test_bad_requests(body, msg):
    with pytest.raises(BadRequest, match=msg):
        ask(body, EchoLLM())


def test_too_many_pages():
    with pytest.raises(BadRequest, match="too many pages"):
        ask({"question": "q", "pages": pages(*(["t"] * (service.MAX_PAGES + 1)))}, EchoLLM())
