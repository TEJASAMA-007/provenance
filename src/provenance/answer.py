"""Step 6: answer a question from retrieved passages, with citations.

How it works:
1. Retrieve the top-k passages for the question.
2. Number them [1], [2], ... in the prompt, each labelled with doc and page.
3. Ask the LLM to answer only from those passages and cite them as [n].
4. Parse the [n] markers back out and map each one to (doc_id, page).

Step 4 is where hallucinated citations get caught: if the model cites [7]
but we only gave it 5 passages, that citation is dropped and counted as
invalid. The eval reports how often that happens.

If the passages don't contain the answer, the model is told to reply with a
fixed refusal string. A system that says "I don't know" when it should is far
more useful than one that makes up a confident number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import LLM
from .models import SearchHit

REFUSAL = "I couldn't find this in the documents."

SYSTEM_PROMPT = f"""You answer questions using ONLY the numbered sources provided.

Rules:
- Every sentence that states a fact must end with a citation like [1] or [2][3].
- Cite only source numbers that appear in the list. Never invent a source.
- Copy numbers, names and units exactly as they appear in the sources.
- If the sources do not contain the answer, reply with exactly: {REFUSAL}
- Be concise: a few sentences at most. No preamble."""


@dataclass
class Citation:
    n: int  # the [n] marker the model used
    doc_id: str
    page: int


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)  # markers with no matching source
    sources: list[SearchHit] = field(default_factory=list)
    refused: bool = False

    @property
    def cited_pages(self) -> list[tuple[str, int]]:
        seen: list[tuple[str, int]] = []
        for c in self.citations:
            if (c.doc_id, c.page) not in seen:
                seen.append((c.doc_id, c.page))
        return seen


def build_user_prompt(question: str, hits: list[SearchHit]) -> str:
    blocks = [
        f"[{i}] ({h.chunk.doc_id}, page {h.chunk.page})\n{h.chunk.text}"
        for i, h in enumerate(hits, start=1)
    ]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [1], [2, 3]
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)  # reasoning models (Qwen3) emit these


def parse_answer(question: str, raw: str, hits: list[SearchHit]) -> Answer:
    text = _THINK.sub("", raw).strip()
    refused = REFUSAL.lower().rstrip(".") in text.lower()
    citations: list[Citation] = []
    invalid: list[int] = []
    for m in _CITE.finditer(text):
        for n in (int(x) for x in m.group(1).split(",")):
            if 1 <= n <= len(hits):
                if all(c.n != n for c in citations):
                    h = hits[n - 1]
                    citations.append(Citation(n=n, doc_id=h.chunk.doc_id, page=h.chunk.page))
            elif n not in invalid:
                invalid.append(n)
    return Answer(
        question=question, text=text, citations=citations,
        invalid_citations=invalid, sources=hits, refused=refused,
    )


def answer_question(question: str, search_fn, llm: LLM, k: int = 5) -> Answer:
    """`search_fn(question, k) -> list[SearchHit]`, e.g. `index.search`."""
    hits = search_fn(question, k)
    if not hits:
        return Answer(question=question, text=REFUSAL, refused=True)
    raw = llm.chat(SYSTEM_PROMPT, build_user_prompt(question, hits))
    return parse_answer(question, raw, hits)


def render(answer: Answer) -> str:
    """Answer text plus a reference list, for the CLI."""
    lines = [answer.text]
    if answer.citations:
        lines.append("")
        lines += [f"[{c.n}] {c.doc_id}, page {c.page}" for c in sorted(answer.citations, key=lambda c: c.n)]
    if answer.invalid_citations:
        lines.append(f"(dropped invalid citations: {answer.invalid_citations})")
    return "\n".join(lines)
