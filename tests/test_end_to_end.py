"""Full pipeline on a real (generated) PDF: parse -> chunk -> embed -> store -> eval."""

import numpy as np
from click.testing import CliRunner

from provenance.cli import cli
from provenance.evaluate import evaluate, load_golden
from provenance.parse import parse_folder
from provenance.pipeline import ingest_folder, load_index
from provenance.store import MemoryStore


def test_parse_keeps_page_numbers(pdf_dir):
    pages = parse_folder(pdf_dir)
    assert [p.page for p in pages] == [1, 2, 3]
    assert "revenue" in pages[1].text.lower()
    assert pages[0].doc_id == "acme-ar-2025"


def test_tfidf_finds_the_right_pages(pdf_dir, golden_path, tmp_path):
    index = ingest_folder(pdf_dir, tmp_path / "idx", embedder_name="tfidf")
    report = evaluate(index.search, load_golden(golden_path), k_values=(1, 3))
    assert report.recall[1] == 1.0, report.per_question


def test_index_round_trips_through_disk(pdf_dir, tmp_path):
    built = ingest_folder(pdf_dir, tmp_path / "idx")
    loaded = load_index(tmp_path / "idx")
    q = "net profit and operating margin"
    assert [h.chunk.chunk_id for h in built.search(q)] == [h.chunk.chunk_id for h in loaded.search(q)]


def test_memory_store_orders_by_score():
    from provenance.models import Chunk

    store = MemoryStore()
    vecs = np.eye(3, dtype=np.float32)
    store.add([Chunk(str(i), "d", i, "") for i in range(3)], vecs)
    hits = store.search(np.array([0.1, 0.9, 0.4], dtype=np.float32), k=2)
    assert [h.chunk.chunk_id for h in hits] == ["1", "2"]


def test_cli_ingest_search_eval(pdf_dir, golden_path, tmp_path):
    runner = CliRunner()
    idx = str(tmp_path / "idx")
    r = runner.invoke(cli, ["ingest", str(pdf_dir), "--out", idx])
    assert r.exit_code == 0, r.output
    r = runner.invoke(cli, ["search", idx, "carbon emissions", "-k", "1"])
    assert "p3" in r.output
    r = runner.invoke(cli, ["eval", idx, str(golden_path), "--show-misses"])
    assert r.exit_code == 0 and "recall@1=1.000" in r.output, r.output


def test_cli_ask_and_eval_answers(pdf_dir, golden_path, tmp_path, monkeypatch):
    import provenance.cli as cli_mod

    class Fake:
        model = "fake"

        def chat(self, system, user):
            return "Total revenue was Rs 4,250 crore [1]." if "revenue" in user.split("Question:")[-1] else \
                "I couldn't find this in the documents."

    monkeypatch.setattr(cli_mod, "get_llm", lambda *a, **k: Fake())
    runner = CliRunner()
    idx = str(tmp_path / "idx")
    runner.invoke(cli, ["ingest", str(pdf_dir), "--out", idx])
    r = runner.invoke(cli, ["ask", idx, "What was total revenue?", "-k", "2"])
    assert r.exit_code == 0, r.output
    assert "Rs 4,250 crore [1]" in r.output and "acme-ar-2025, page 2" in r.output
    out = tmp_path / "answers.json"
    r = runner.invoke(cli, ["eval-answers", idx, str(golden_path), "--save", str(out)])
    assert r.exit_code == 0, r.output
    assert "model=fake" in r.output and "false_refusal=0.750" in r.output  # only q1 is about revenue
    assert out.exists()
