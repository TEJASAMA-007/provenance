from provenance.bm25 import BM25Retriever, tokenize
from provenance.evaluate import evaluate, load_golden
from provenance.models import Chunk
from provenance.chunk import chunk_pages
from provenance.parse import parse_folder


def chunks(*texts):
    return [Chunk(f"d:p{i}:c0", "d", i, t) for i, t in enumerate(texts, start=1)]


def test_tokenize_keeps_numbers_whole_and_drops_stopwords():
    assert tokenize("What was revenue? Rs 4,250 crore, margin 21.3%") == [
        "revenue", "rs", "4250", "crore", "margin", "21.3"]


def test_rare_terms_outrank_common_ones():
    r = BM25Retriever(chunks("revenue revenue growth", "revenue emissions", "revenue staff"))
    assert r.search("emissions revenue", k=1)[0].chunk.page == 2


def test_no_match_returns_nothing():
    assert BM25Retriever(chunks("alpha", "beta")).search("gamma") == []
    assert BM25Retriever([]).search("anything") == []


def test_long_chunks_are_penalised():
    short = "solar power"
    long = "solar power " + " ".join(f"filler{i}" for i in range(200))
    r = BM25Retriever(chunks(long, short))
    assert r.search("solar", k=1)[0].chunk.page == 2


def test_bm25_on_the_sample_pdf(pdf_dir, golden_path):
    r = BM25Retriever(chunk_pages(parse_folder(pdf_dir)))
    report = evaluate(r.search, load_golden(golden_path), k_values=(1, 3))
    assert report.recall[1] == 1.0, report.per_question
