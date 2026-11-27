"""Dense vector store: FAISS inner-product index when installed, NumPy otherwise.

Vectors are L2-normalised, so inner product == cosine similarity.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

try:  # optional native speed-up
    import faiss  # type: ignore

    HAS_FAISS = True
except ImportError:  # pragma: no cover - depends on environment
    faiss = None
    HAS_FAISS = False


class VectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.ids: list[str] = []
        self.matrix = np.zeros((0, dim), dtype=np.float32)
        self._faiss = None

    def __len__(self) -> int:
        return len(self.ids)

    def build(self, ids: list[str], vectors: np.ndarray) -> None:
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors must have the same length")
        self.ids = list(ids)
        self.matrix = np.asarray(vectors, dtype=np.float32).reshape(len(ids), self.dim)
        self._faiss = None
        if HAS_FAISS and len(ids):
            index = faiss.IndexFlatIP(self.dim)
            index.add(self.matrix)
            self._faiss = index

    def vector(self, chunk_id: str) -> np.ndarray | None:
        try:
            return self.matrix[self.ids.index(chunk_id)]
        except ValueError:
            return None

    def search(self, query_vec: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        k = min(top_k, len(self.ids))
        if self._faiss is not None:
            scores, idx = self._faiss.search(q, k)
            return [(self.ids[i], float(s)) for s, i in zip(scores[0], idx[0], strict=True) if i >= 0]
        sims = self.matrix @ q[0]
        top = np.argsort(-sims)[:k]
        return [(self.ids[i], float(sims[i])) for i in top]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.matrix)
        (directory / "vector_ids.json").write_text(json.dumps(self.ids), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, dim: int) -> VectorStore:
        store = cls(dim)
        ids = json.loads((directory / "vector_ids.json").read_text(encoding="utf-8"))
        store.build(ids, np.load(directory / "vectors.npy"))
        return store
