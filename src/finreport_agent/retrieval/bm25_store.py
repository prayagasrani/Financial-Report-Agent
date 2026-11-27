"""Lexical BM25 index (rank-bm25).

BM25 matters a lot in support: exact tokens like "E1023", "429", "GSTIN" or
"SAML" are where dense embeddings are weakest.
"""

from __future__ import annotations

import json
from pathlib import Path

from rank_bm25 import BM25Okapi

from finreport_agent.retrieval.tokenize import tokenize


class BM25Store:
    def __init__(self):
        self.ids: list[str] = []
        self._tokens: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    def build(self, ids: list[str], texts: list[str]) -> None:
        self.ids = list(ids)
        self._tokens = [tokenize(t) or ["_empty_"] for t in texts]
        self._bm25 = BM25Okapi(self._tokens) if self._tokens else None

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        if self._bm25 is None:
            return []
        q = tokenize(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
        return [(self.ids[i], float(scores[i])) for i in order if scores[i] > 0]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {"ids": self.ids, "tokens": self._tokens}
        (directory / "bm25.json").write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> BM25Store:
        payload = json.loads((directory / "bm25.json").read_text(encoding="utf-8"))
        store = cls()
        store.ids = payload["ids"]
        store._tokens = payload["tokens"]
        store._bm25 = BM25Okapi(store._tokens) if store._tokens else None
        return store
