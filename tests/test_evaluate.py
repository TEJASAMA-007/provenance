import pytest

from provenance.evaluate import GoldenItem, evaluate, first_correct_rank, load_golden
from provenance.models import Chunk, SearchHit


def hit(doc, page):
    return SearchHit(Chunk(f"{doc}:p{page}:c0", doc, page, "..."), score=1.0)


ITEM = GoldenItem(id="q", question="?", doc_id="a", pages=[5, 6])


def test_rank_of_first_correct_hit():
    assert first_correct_rank(ITEM, [hit("a", 1), hit("a", 6), hit("a", 5)]) == 2


def test_right_page_wrong_doc_is_a_miss():
    assert first_correct_rank(ITEM, [hit("b", 5)]) is None


def test_recall_and_mrr():
    results = {
        "q1": [hit("a", 1)],                 # rank 1
        "q2": [hit("x", 9), hit("a", 2)],    # rank 2
        "q3": [hit("x", 9), hit("x", 9)],    # miss
        "q4": [hit("x", 9)] * 4 + [hit("a", 4)],  # rank 5
    }
    golden = [GoldenItem(q, q, "a", [p]) for q, p in [("q1", 1), ("q2", 2), ("q3", 3), ("q4", 4)]]
    report = evaluate(lambda question, k: results[question][:k], golden, k_values=(1, 3, 5))
    assert report.recall == {1: 0.25, 3: 0.5, 5: 0.75}
    assert report.mrr == pytest.approx((1 + 0.5 + 0 + 0.2) / 4)


def test_load_golden_skips_comments_and_validates(tmp_path):
    p = tmp_path / "g.jsonl"
    p.write_text('// comment\n{"id":"1","question":"q","doc_id":"d","pages":[3]}\n\n')
    assert load_golden(p)[0].pages == [3]
    p.write_text('{"id":"1","question":"q"}\n')
    with pytest.raises(ValueError, match="g.jsonl:1"):
        load_golden(p)
