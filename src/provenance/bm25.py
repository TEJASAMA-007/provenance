"""BM25: classic keyword ranking, in pure Python + numpy.

Used by the web demo because it needs no model download and indexes a
300-page report in well under a second, which matters on a serverless
function. It's also half of hybrid search (Phase 4): BM25 is strong on exact
terms (names, codes, numbers) where embeddings get fuzzy.

Score for query q and chunk d:

    sum over terms t in q:  idf(t) * tf(t,d) * (k1 + 1)
                            / (tf(t,d) + k1 * (1 - b + b * len(d) / avg_len))

- idf: rare terms count more than common ones
- k1:  how quickly repeated terms stop adding score (saturation)
- b:   how much long chunks are penalised
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

from .models import Chunk, SearchHit

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")  # keeps 4,250 and 21.3 as one token
STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were "
    "what which who will with how did does do".split()
)


def tokenize(text: str) -> list[str]:
    return [t.replace(",", "") for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.lengths = np.zeros(len(chunks), dtype=np.float32)
        # Inverted index: term -> (chunk indices, term frequencies)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, c in enumerate(chunks):
            counts = Counter(tokenize(c.text))
            self.lengths[i] = sum(counts.values())
            for term, tf in counts.items():
                postings[term].append((i, tf))
        self.avg_len = float(self.lengths.mean()) if len(chunks) else 0.0
        n = len(chunks)
        self.index: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        for term, plist in postings.items():
            idx = np.fromiter((p[0] for p in plist), dtype=np.int32, count=len(plist))
            tf = np.fromiter((p[1] for p in plist), dtype=np.float32, count=len(plist))
            df = len(plist)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))  # the "+1" keeps idf positive
            self.index[term] = (idx, tf, idf)

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        if not self.chunks:
            return []
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.lengths / (self.avg_len or 1.0))
        for term in set(tokenize(query)):
            if term not in self.index:
                continue
            idx, tf, idf = self.index[term]
            scores[idx] += idf * tf * (self.k1 + 1) / (tf + norm[idx])
        hits = np.flatnonzero(scores)
        if hits.size == 0:
            return []
        top = hits[np.argsort(-scores[hits], kind="stable")][:k]
        return [SearchHit(chunk=self.chunks[i], score=float(scores[i])) for i in top]
