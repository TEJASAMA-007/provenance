import pytest

from provenance.chunk import chunk_pages
from provenance.models import Page


def words(n, prefix="w"):
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_short_page_is_one_chunk():
    chunks = chunk_pages([Page("d", 1, "hello world")])
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "d:p1:c0"
    assert chunks[0].page == 1


def test_chunks_respect_max_words():
    chunks = chunk_pages([Page("d", 1, words(1000))], max_words=100, overlap_words=20)
    assert all(len(c.text.split()) <= 100 for c in chunks)


def test_overlap_keeps_boundary_text():
    chunks = chunk_pages([Page("d", 1, words(250))], max_words=100, overlap_words=20)
    # The last 20 words of chunk 0 appear at the start of chunk 1.
    assert chunks[0].text.split()[-20:] == chunks[1].text.split()[:20]


def test_every_word_is_covered():
    text = words(537)
    chunks = chunk_pages([Page("d", 1, text)], max_words=100, overlap_words=25)
    covered = set(w for c in chunks for w in c.text.split())
    assert covered == set(text.split())


def test_chunks_never_cross_pages():
    pages = [Page("d", 1, words(150, "a")), Page("d", 2, words(150, "b"))]
    for c in chunk_pages(pages, max_words=100, overlap_words=10):
        prefixes = {w[0] for w in c.text.split()}
        assert prefixes == ({"a"} if c.page == 1 else {"b"})


def test_paragraphs_are_kept_together_when_they_fit():
    text = words(60, "a") + "\n\n" + words(60, "b")
    chunks = chunk_pages([Page("d", 1, text)], max_words=100, overlap_words=0)
    assert len(chunks) == 2
    assert chunks[0].text.split()[0] == "a0" and chunks[1].text.split()[0] == "b0"


def test_bad_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_pages([Page("d", 1, "x")], max_words=50, overlap_words=50)
