import pytest

from provenance.answer import REFUSAL
from provenance.answer_eval import contains_answer, evaluate_answers, judge_faithfulness
from provenance.answer import parse_answer
from provenance.evaluate import GoldenItem
from provenance.models import Chunk, SearchHit


def test_numeric_answers_need_every_number():
    assert contains_answer("Revenue was Rs 4,250 crore, up 12%.", "Rs 4250 crore, 12%")
    assert not contains_answer("Revenue was Rs 4,250 crore.", "Rs 4250 crore, 12%")
    assert not contains_answer("Revenue was Rs 425 crore.", "Rs 4250 crore")


def test_text_answers_use_word_overlap():
    assert contains_answer("The policy covers Hyderabad, Chennai and Pune offices.", "Hyderabad, Chennai and Pune")
    assert not contains_answer("It covers Mumbai.", "Hyderabad, Chennai and Pune")
    assert not contains_answer("anything", "")


HITS = {
    "revenue": [SearchHit(Chunk("a:p2:c0", "a", 2, "Revenue was Rs 4,250 crore."), 0.9),
                SearchHit(Chunk("a:p3:c0", "a", 3, "Emissions fell 18 percent."), 0.4)],
    "ceo": [SearchHit(Chunk("a:p1:c0", "a", 1, "Chairman's letter."), 0.2)],
}


class ScriptedLLM:
    model = "scripted"

    def __init__(self, replies):
        self.replies = replies

    def chat(self, system, user):
        for key, reply in self.replies.items():
            if key in user:
                return reply
        raise AssertionError(f"no scripted reply for prompt: {user[-80:]}")


def search(q, k):
    return HITS["revenue" if "revenue" in q else "ceo"][:k]


GOLDEN = [
    GoldenItem("q1", "What was revenue?", "a", [2], answer="Rs 4,250 crore"),
    GoldenItem("q2", "How much did revenue grow?", "a", [2], answer="12 percent"),
    GoldenItem("q3", "Who is the CEO's dog?", "", [], answerable=False),
]


def test_metrics_on_a_mixed_run():
    llm = ScriptedLLM({
        "Question: What was revenue?": "Revenue was Rs 4,250 crore [1].",
        "Question: How much did revenue grow?": "It grew strongly [2][9].",  # wrong page + invented source
        "Question: Who is the CEO's dog?": REFUSAL,
    })
    r = evaluate_answers(search, GOLDEN, llm, k=2)
    m = r.metrics
    assert m["correct"] == 0.5               # q1 right, q2 wrong
    assert m["citation_hit"] == 0.5          # q2 cited page 3, gold is page 2
    assert m["citation_precision"] == 0.5
    assert m["invalid_cites"] == pytest.approx(1 / 3)   # [9] in q2
    assert m["false_refusal"] == 0.0
    assert m["correct_refusal"] == 1.0       # q3 refused, as it should


def test_judge_parses_json_and_handles_garbage():
    a = parse_answer("q", "Revenue was Rs 4,250 crore [1].", HITS["revenue"])
    ok = ScriptedLLM({"Answer:": 'Sure: {"supported": true, "reason": "stated on page 2"}'})
    assert judge_faithfulness(a, ok) == (True, "stated on page 2")
    bad = ScriptedLLM({"Answer:": "yes it is fine"})
    assert judge_faithfulness(a, bad)[0] is None


def test_judge_metric_included_when_requested():
    llm = ScriptedLLM({"Question:": "Revenue was Rs 4,250 crore [1]."})
    judge = ScriptedLLM({"Answer:": '{"supported": false, "reason": "x"}'})
    r = evaluate_answers(search, GOLDEN[:1], llm, judge=judge)
    assert r.metrics["faithful"] == 0.0
