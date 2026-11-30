from provenance.answer import REFUSAL, SYSTEM_PROMPT, answer_question, build_user_prompt, parse_answer
from provenance.models import Chunk, SearchHit


def hits():
    return [
        SearchHit(Chunk("a:p2:c0", "a", 2, "Revenue was Rs 4,250 crore."), 0.9),
        SearchHit(Chunk("a:p3:c0", "a", 3, "Emissions fell 18 percent."), 0.5),
    ]


class FakeLLM:
    """Records the prompt and returns a canned reply."""

    model = "fake"

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def chat(self, system, user):
        self.calls.append((system, user))
        return self.reply


def test_prompt_numbers_sources_with_doc_and_page():
    p = build_user_prompt("What was revenue?", hits())
    assert "[1] (a, page 2)\nRevenue was" in p
    assert "[2] (a, page 3)" in p
    assert p.endswith("Question: What was revenue?")


def test_citations_map_to_pages():
    a = parse_answer("q", "Revenue was Rs 4,250 crore [1]. Emissions fell [2][1].", hits())
    assert [(c.n, c.page) for c in a.citations] == [(1, 2), (2, 3)]
    assert a.cited_pages == [("a", 2), ("a", 3)]
    assert not a.refused and a.invalid_citations == []


def test_comma_citations_and_invented_sources():
    a = parse_answer("q", "Both facts [1, 2]. Also this [7].", hits())
    assert [c.n for c in a.citations] == [1, 2]
    assert a.invalid_citations == [7]


def test_refusal_detected():
    a = parse_answer("q", REFUSAL, hits())
    assert a.refused and a.citations == []


def test_reasoning_tags_are_stripped():
    a = parse_answer("q", "<think>maybe [9]?</think>\nRevenue was Rs 4,250 crore [1].", hits())
    assert a.text.startswith("Revenue") and a.invalid_citations == []


def test_answer_question_end_to_end():
    llm = FakeLLM("Revenue was Rs 4,250 crore [1].")
    a = answer_question("What was revenue?", lambda q, k: hits()[:k], llm, k=2)
    assert a.cited_pages == [("a", 2)]
    system, user = llm.calls[0]
    assert system == SYSTEM_PROMPT and "Question: What was revenue?" in user


def test_no_hits_means_refusal_without_calling_llm():
    llm = FakeLLM("should not be used")
    a = answer_question("q", lambda q, k: [], llm)
    assert a.refused and llm.calls == []
