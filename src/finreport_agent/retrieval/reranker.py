"""Second-stage rerankers over the fused candidate list.

- ``LexicalReranker``      offline: query-term coverage of title/heading/body + prior rank.
- ``CrossEncoderReranker`` sentence-transformers cross-encoder (optional dependency).
- ``LLMReranker``          asks the LLM to order candidates (costs one call).
"""

from __future__ import annotations

import re

from finreport_agent.logging import get_logger
from finreport_agent.models import SearchResult
from finreport_agent.retrieval.tokenize import content_terms

log = get_logger(__name__)


class LexicalReranker:
    name = "lexical"

    def rerank(self, query: str, results: list[SearchResult], top_k: int) -> list[SearchResult]:
        q = content_terms(query)
        if not q or not results:
            return results[:top_k]
        scored = []
        for rank, r in enumerate(results, start=1):
            title_terms = content_terms(f"{r.chunk.title} {r.chunk.heading}")
            body_terms = content_terms(r.chunk.text)
            coverage = len(q & (title_terms | body_terms)) / len(q)
            title_hit = len(q & title_terms) / len(q)
            prior = 1.0 / (rank + 2)
            scored.append((0.5 * coverage + 0.3 * title_hit + 0.6 * prior, r))
        scored.sort(key=lambda x: -x[0])
        return [SearchResult(r.chunk, s, "rerank") for s, r in scored[:top_k]]


class CrossEncoderReranker:
    name = "cross-encoder"

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder  # optional dependency

        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, results: list[SearchResult], top_k: int) -> list[SearchResult]:
        if not results:
            return []
        scores = self._model.predict([(query, r.chunk.embedding_text) for r in results])
        ordered = sorted(zip(scores, results, strict=True), key=lambda x: -float(x[0]))
        return [SearchResult(r.chunk, float(s), "rerank") for s, r in ordered[:top_k]]


class LLMReranker:
    name = "llm"

    def __init__(self, llm):
        self.llm = llm

    def rerank(self, query: str, results: list[SearchResult], top_k: int) -> list[SearchResult]:
        if not results:
            return []
        listing = "\n".join(
            f"[{i}] {r.chunk.title} / {r.chunk.heading}: {r.chunk.text[:200]}" for i, r in enumerate(results)
        )
        prompt = (
            f"Customer question: {query}\n\nCandidate passages:\n{listing}\n\n"
            "Return the indices of the most relevant passages, best first, as a comma-separated list."
        )
        try:
            raw = self.llm.complete(prompt, max_tokens=100)
        except Exception as exc:  # noqa: BLE001 - reranking must never break retrieval
            log.warning("llm_rerank_failed", error=str(exc))
            return results[:top_k]
        order: list[int] = []
        for m in re.findall(r"\d+", raw):
            i = int(m)
            if i < len(results) and i not in order:
                order.append(i)
        order += [i for i in range(len(results)) if i not in order]
        return [SearchResult(results[i].chunk, 1.0 / (n + 1), "rerank") for n, i in enumerate(order[:top_k])]


def build_reranker(kind: str, llm=None):
    if kind == "lexical":
        return LexicalReranker()
    if kind == "cross-encoder":
        return CrossEncoderReranker()
    if kind == "llm" and llm is not None:
        return LLMReranker(llm)
    return None
