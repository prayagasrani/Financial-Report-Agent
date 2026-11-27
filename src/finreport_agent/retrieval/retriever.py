"""Hybrid retriever: vector + BM25 + RRF (+ optional reranker) with metadata filters.

Explicit modes exist so the evaluation can compare them:
  vector | bm25 | hybrid | hybrid_rrf | hybrid_rrf_rerank
("hybrid" = min-max normalised score interpolation; "hybrid_rrf" = rank fusion.)
"""

from __future__ import annotations

from finreport_agent.models import Chunk, SearchResult
from finreport_agent.retrieval.bm25_store import BM25Store
from finreport_agent.retrieval.embeddings import Embedder
from finreport_agent.retrieval.fusion import reciprocal_rank_fusion
from finreport_agent.retrieval.vector_store import VectorStore

MODES = ("vector", "bm25", "hybrid", "hybrid_rrf", "hybrid_rrf_rerank")


class HybridRetriever:
    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        bm25_store: BM25Store,
        chunks: dict[str, Chunk],
        rrf_k: int = 60,
        reranker=None,
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.reranker = reranker

    def search(
        self,
        query: str,
        top_k: int = 8,
        mode: str = "hybrid_rrf",
        kinds: tuple[str, ...] | None = None,
        companies: list[str] | None = None,
        years: list[int] | None = None,
    ) -> list[SearchResult]:
        if mode not in MODES:
            raise ValueError(f"unknown retrieval mode {mode!r}; expected one of {MODES}")
        fetch_k = max(top_k * 4, 30)

        vec_hits: list[tuple[str, float]] = []
        bm_hits: list[tuple[str, float]] = []
        if mode != "bm25":
            vec_hits = self.vector_store.search(self.embedder.embed([query])[0], fetch_k)
        if mode != "vector":
            bm_hits = self.bm25_store.search(query, fetch_k)

        vec_hits = self._filter(vec_hits, kinds, companies, years)
        bm_hits = self._filter(bm_hits, kinds, companies, years)

        if mode == "vector":
            results = self._to_results(vec_hits, "vector")
        elif mode == "bm25":
            results = self._to_results(bm_hits, "bm25")
        elif mode == "hybrid":
            results = self._interpolate(vec_hits, bm_hits)
        else:
            fused = reciprocal_rank_fusion(
                [[cid for cid, _ in vec_hits], [cid for cid, _ in bm_hits]], k=self.rrf_k
            )
            results = self._to_results(fused, "hybrid")

        if mode == "hybrid_rrf_rerank" and self.reranker is not None:
            return self.reranker.rerank(query, results[: top_k * 3], top_k)
        return results[:top_k]

    def _filter(self, hits, kinds, companies, years):
        """Metadata filters: a question about Aurora FY2024 must not cite Cobalt FY2022."""
        out = []
        for cid, score in hits:
            ch = self.chunks.get(cid)
            if ch is None:
                continue
            if kinds and ch.kind not in kinds:
                continue
            if companies and ch.company not in companies:
                continue
            if years and ch.fiscal_year not in years:
                continue
            out.append((cid, score))
        return out

    def _to_results(self, hits: list[tuple[str, float]], source: str) -> list[SearchResult]:
        return [SearchResult(self.chunks[cid], score, source) for cid, score in hits if cid in self.chunks]

    def _interpolate(self, vec_hits, bm_hits, alpha: float = 0.5) -> list[SearchResult]:
        def normalize(hits: list[tuple[str, float]]) -> dict[str, float]:
            if not hits:
                return {}
            lo, hi = min(s for _, s in hits), max(s for _, s in hits)
            span = (hi - lo) or 1.0
            return {cid: (s - lo) / span for cid, s in hits}

        v, b = normalize(vec_hits), normalize(bm_hits)
        combined = {cid: alpha * v.get(cid, 0.0) + (1 - alpha) * b.get(cid, 0.0) for cid in {*v, *b}}
        return self._to_results(sorted(combined.items(), key=lambda kv: -kv[1]), "hybrid")


def unique_docs(results: list[SearchResult]) -> list[str]:
    """Section refs in rank order, de-duplicated (several chunks can share an article)."""
    seen: list[str] = []
    for r in results:
        if r.chunk.ref not in seen:
            seen.append(r.chunk.ref)
    return seen
