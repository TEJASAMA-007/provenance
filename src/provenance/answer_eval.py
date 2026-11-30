"""Phase 2 evaluation: are the answers right, and are the citations honest?

Retrieval metrics (evaluate.py) say whether the right page reached the LLM.
These say what the LLM did with it:

- correct          answer contains the expected answer. For numeric answers
                   every number must appear (commas ignored), otherwise most of
                   the expected words must appear. A cheap, transparent check;
                   use --judge for a second opinion.
- citation_hit     at least one cited page is a correct page
- citation_prec.   share of cited pages that are correct pages
- invalid_cites    share of answers that cited a source number we never gave it
- false_refusal    refused although the answer was in the documents
- correct_refusal  refused when the question is unanswerable (higher is better)
- faithful         (optional, --judge) an LLM judge says every claim in the
                   answer is supported by the sources it cites

Why both string match and a judge? String match is free, deterministic and
easy to explain, but misses paraphrases. A judge catches those but can be
wrong too. Reporting both, and reading the disagreements, is the honest way.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .answer import Answer, answer_question
from .evaluate import GoldenItem
from .llm import LLM

_NUM = re.compile(r"\d+(?:\.\d+)?")
_WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = set("a an the of in on for to and or is was were are by with as at from its it".split())


def numbers(text: str) -> list[str]:
    return _NUM.findall(text.replace(",", ""))


def contains_answer(predicted: str, expected: str) -> bool:
    if not expected.strip():
        return False
    exp_nums = numbers(expected)
    if exp_nums:
        got = set(numbers(predicted))
        return all(n in got for n in exp_nums)
    exp_words = [w for w in _WORD.findall(expected.lower()) if w not in STOPWORDS]
    got_words = set(_WORD.findall(predicted.lower()))
    return bool(exp_words) and sum(w in got_words for w in exp_words) / len(exp_words) >= 0.6


JUDGE_SYSTEM = """You check whether an answer is supported by its sources.
Reply with JSON only: {"supported": true or false, "reason": "<one sentence>"}
"supported" is true only if every factual claim in the answer is stated in the sources."""


def judge_faithfulness(answer: Answer, llm: LLM) -> tuple[bool | None, str]:
    cited = {c.n for c in answer.citations}
    sources = [h for i, h in enumerate(answer.sources, start=1) if i in cited] or answer.sources
    src_text = "\n\n".join(f"({h.chunk.doc_id}, page {h.chunk.page})\n{h.chunk.text}" for h in sources)
    raw = llm.chat(JUDGE_SYSTEM, f"Sources:\n{src_text}\n\nAnswer:\n{answer.text}")
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        d = json.loads(m.group(0)) if m else {}
        return bool(d["supported"]), str(d.get("reason", ""))
    except (json.JSONDecodeError, KeyError):
        return None, f"unparseable judge reply: {raw[:100]}"


@dataclass
class AnswerReport:
    n: int
    metrics: dict[str, float]
    rows: list[dict] = field(default_factory=list)

    def summary(self) -> str:
        return f"n={self.n}  " + "  ".join(f"{k}={v:.3f}" for k, v in self.metrics.items())


def evaluate_answers(
    search_fn, golden: list[GoldenItem], llm: LLM, k: int = 5, judge: LLM | None = None
) -> AnswerReport:
    rows = []
    for item in golden:
        a = answer_question(item.question, search_fn, llm, k=k)
        gold = {(item.doc_id, p) for p in item.pages}
        cited = a.cited_pages
        row = {
            "id": item.id,
            "question": item.question,
            "answerable": item.answerable,
            "answer": a.text,
            "expected": item.answer,
            "cited": [f"{d} p{p}" for d, p in cited],
            "refused": a.refused,
            "correct": (not a.refused and contains_answer(a.text, item.answer)) if item.answerable else a.refused,
            "citation_hit": any(c in gold for c in cited),
            "citation_precision": (sum(c in gold for c in cited) / len(cited)) if cited else None,
            "invalid_citations": a.invalid_citations,
        }
        if judge is not None and not a.refused:
            row["faithful"], row["judge_reason"] = judge_faithfulness(a, judge)
        rows.append(row)

    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans if not r["refused"]]
    with_cites = [r for r in answered if r["citation_precision"] is not None]
    judged = [r for r in rows if r.get("faithful") is not None]

    def mean(xs):
        xs = list(xs)
        return sum(xs) / len(xs) if xs else 0.0

    metrics = {
        "correct": mean(r["correct"] for r in ans),
        "citation_hit": mean(r["citation_hit"] for r in answered),
        "citation_precision": mean(r["citation_precision"] for r in with_cites),
        "invalid_cites": mean(bool(r["invalid_citations"]) for r in rows),
        "false_refusal": mean(r["refused"] for r in ans),
    }
    if unans:
        metrics["correct_refusal"] = mean(r["refused"] for r in unans)
    if judged:
        metrics["faithful"] = mean(r["faithful"] for r in judged)
    return AnswerReport(n=len(rows), metrics=metrics, rows=rows)
