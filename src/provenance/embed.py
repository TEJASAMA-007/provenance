"""Step 3: turn text into vectors.

Two embedders behind one interface:
- QwenEmbedder: Qwen3-Embedding-0.6B, a small, strong open model that runs on
  a laptop CPU (GPU is faster). This is the real one.
- TfidfEmbedder: classic keyword weighting from scikit-learn. No download, no
  GPU. Used in tests and as a baseline: if the neural model can't beat TF-IDF
  on your golden set, something is wrong. "I compared against a TF-IDF
  baseline" is a strong thing to say in an interview.

All vectors come out L2-normalised, so cosine similarity is just a dot product.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    dim: int

    def fit(self, texts: list[str]) -> None: ...
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (x / norms).astype(np.float32)


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)
        self.dim = 0

    def fit(self, texts: list[str]) -> None:
        # TF-IDF needs to see the corpus to learn its vocabulary.
        self._vec.fit(texts)
        self.dim = len(self._vec.vocabulary_)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalise(self._vec.transform(texts).toarray())

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class QwenEmbedder:
    name = "qwen3-embedding-0.6b"
    MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"

    def __init__(self, device: str | None = None, batch_size: int = 16) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("Run: pip install -e '.[embed]'") from e
        self._model = SentenceTransformer(self.MODEL_ID, device=device)
        self.dim = self._model.get_sentence_embedding_dimension()
        self.batch_size = batch_size

    def fit(self, texts: list[str]) -> None:
        pass  # pretrained, nothing to fit

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, batch_size=self.batch_size, show_progress_bar=True)
        return _normalise(np.asarray(vecs))

    def embed_query(self, text: str) -> np.ndarray:
        # Qwen3-Embedding is trained with an instruction prompt on the query
        # side only. Skipping it noticeably hurts retrieval.
        vec = self._model.encode([text], prompt_name="query")
        return _normalise(np.asarray(vec))[0]


def get_embedder(name: str) -> Embedder:
    if name == "tfidf":
        return TfidfEmbedder()
    if name in ("qwen", QwenEmbedder.name):
        return QwenEmbedder()
    raise ValueError(f"unknown embedder: {name!r} (use 'tfidf' or 'qwen')")
