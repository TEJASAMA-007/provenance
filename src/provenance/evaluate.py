"""Phase 0/1: the evaluation harness. This is the heart of the project.

A golden set is a JSONL file, one question per line:

    {"id": "q001", "question": "What was revenue in FY25?",
     "answer": "Rs 1,62,990 crore", "doc_id": "infosys-ar-2025", "pages": [42]}

`pages` lists every page where the answer can be found. A retrieval counts as
correct if any of the top-k chunks comes from one of those pages.

Metrics:
- recall@k  share of questions where a correct page shows up in the top k.
            "Did we find it at all?" This bounds answer quality: the LLM can't
            answer from a page it never sees.
- MRR       mean of 1/rank of the first correct hit (0 if none in top k).
            "How high up was it?" Rewards putting the right chunk first.

Why page-level and not chunk-level? Chunk IDs change every time you change
chunk size, so chunk-level labels would have to be redone. Page labels survive
any chunking experiment, which is exactly what lets you compare settings.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .models import SearchHit


@dataclass
class GoldenItem:
    id: str
    question: str
    doc_id: str
    pages: list[int]
    answer: str = ""
    answerable: bool = True  # False = the docs don't contain it; the right reply is a refusal


def load_golden(path: str | Path) -> list[GoldenItem]:
    items = []
    for n, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        try:
            d = json.loads(line)
            items.append(
                GoldenItem(
                    id=d["id"], question=d["question"], doc_id=d.get("doc_id", ""),
                    pages=[int(p) for p in d.get("pages", [])], answer=d.get("answer", ""),
                    answerable=d.get("answerable", True),
                )
            )
        except (json.JSONDecodeError, KeyError) as e:
            raise ValueError(f"{path}:{n}: bad golden item ({e})") from e
        if items[-1].answerable and not (items[-1].doc_id and items[-1].pages):
            raise ValueError(f"{path}:{n}: answerable items need doc_id and pages")
    return items


def first_correct_rank(item: GoldenItem, hits: list[SearchHit]) -> int | None:
    """1-based rank of the first hit on a correct page, or None."""
    for rank, h in enumerate(hits, start=1):
        if h.chunk.doc_id == item.doc_id and h.chunk.page in item.pages:
            return rank
    return None


@dataclass
class EvalReport:
    k_values: list[int]
    recall: dict[int, float]
    mrr: float
    n: int
    per_question: list[dict] = field(default_factory=list)

    def summary(self) -> str:
        parts = [f"recall@{k}={self.recall[k]:.3f}" for k in self.k_values]
        return f"n={self.n}  " + "  ".join(parts) + f"  MRR@{max(self.k_values)}={self.mrr:.3f}"


def evaluate(search_fn, golden: list[GoldenItem], k_values=(1, 3, 5, 10)) -> EvalReport:
    """`search_fn(question, k) -> list[SearchHit]`. Any retriever plugs in here."""
    k_values = sorted(k_values)
    max_k = k_values[-1]
    golden = [g for g in golden if g.answerable]  # retrieval can't be scored without a target page
    hits_at = {k: 0 for k in k_values}
    rr_sum = 0.0
    rows = []
    for item in golden:
        hits = search_fn(item.question, max_k)
        rank = first_correct_rank(item, hits)
        for k in k_values:
            if rank is not None and rank <= k:
                hits_at[k] += 1
        rr_sum += 1.0 / rank if rank else 0.0
        rows.append(
            {
                "id": item.id,
                "question": item.question,
                "expected": f"{item.doc_id} p{item.pages}",
                "rank": rank,
                "top1": f"{hits[0].chunk.doc_id} p{hits[0].chunk.page}" if hits else None,
            }
        )
    n = len(golden) or 1
    return EvalReport(
        k_values=k_values,
        recall={k: hits_at[k] / n for k in k_values},
        mrr=rr_sum / n,
        n=len(golden),
        per_question=rows,
    )
