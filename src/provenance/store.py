"""Step 4: store vectors and find the nearest ones to a query.

- MemoryStore: a numpy matrix plus a dot product. Exact search, zero setup,
  saved to a .npz file. Perfectly fine up to ~100k chunks.
- PgVectorStore: Postgres with the pgvector extension. This is what you'd run
  in production, because the vectors live next to your other data and you get
  SQL filtering (e.g. WHERE doc_id = ...) for free.

Same interface, so the eval harness can compare them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np

from .models import Chunk, SearchHit


class VectorStore(Protocol):
    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def search(self, query_vec: np.ndarray, k: int = 5) -> list[SearchHit]: ...


class MemoryStore:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        assert len(chunks) == len(vectors), "one vector per chunk"
        self.chunks.extend(chunks)
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[SearchHit]:
        if self.vectors is None or not self.chunks:
            return []
        scores = self.vectors @ query_vec  # cosine, since everything is normalised
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]  # O(n) top-k, then sort just those
        top = top[np.argsort(-scores[top])]
        return [SearchHit(chunk=self.chunks[i], score=float(scores[i])) for i in top]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = [c.__dict__ for c in self.chunks]
        np.savez_compressed(path, vectors=self.vectors, meta=json.dumps(meta))

    @classmethod
    def load(cls, path: str | Path) -> "MemoryStore":
        data = np.load(path, allow_pickle=False)
        store = cls()
        store.vectors = data["vectors"]
        store.chunks = [Chunk(**m) for m in json.loads(str(data["meta"]))]
        return store


class PgVectorStore:
    """Postgres + pgvector. Start the DB with `docker compose up -d`."""

    def __init__(self, dsn: str, dim: int, table: str = "chunks") -> None:
        try:
            import psycopg
            from pgvector.psycopg import register_vector
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("Run: pip install -e '.[pg]'") from e
        self.table = table
        self.conn = psycopg.connect(dsn, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.conn.execute(
            f"""CREATE TABLE IF NOT EXISTS {table} (
                chunk_id text PRIMARY KEY,
                doc_id   text NOT NULL,
                page     int  NOT NULL,
                text     text NOT NULL,
                metadata jsonb NOT NULL DEFAULT '{{}}',
                embedding vector({dim}) NOT NULL
            )"""
        )
        # HNSW index for fast approximate search with cosine distance.
        # Default parameters on purpose: tune them only once the eval shows
        # recall is lost compared with exact search.
        self.conn.execute(
            f"CREATE INDEX IF NOT EXISTS {table}_hnsw ON {table} "
            "USING hnsw (embedding vector_cosine_ops)"
        )

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        with self.conn.cursor() as cur:
            cur.executemany(
                f"""INSERT INTO {self.table} (chunk_id, doc_id, page, text, metadata, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (chunk_id) DO UPDATE
                    SET text = EXCLUDED.text, embedding = EXCLUDED.embedding""",
                [
                    (c.chunk_id, c.doc_id, c.page, c.text, json.dumps(c.metadata), v)
                    for c, v in zip(chunks, vectors)
                ],
            )

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[SearchHit]:
        # <=> is pgvector's cosine *distance*; similarity = 1 - distance.
        rows = self.conn.execute(
            f"""SELECT chunk_id, doc_id, page, text, metadata, 1 - (embedding <=> %s) AS score
                FROM {self.table} ORDER BY embedding <=> %s LIMIT %s""",
            (query_vec, query_vec, k),
        ).fetchall()
        return [
            SearchHit(
                chunk=Chunk(chunk_id=r[0], doc_id=r[1], page=r[2], text=r[3], metadata=r[4]),
                score=float(r[5]),
            )
            for r in rows
        ]
