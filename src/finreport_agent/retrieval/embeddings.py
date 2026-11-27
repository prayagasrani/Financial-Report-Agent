"""Embedding providers.

``HashingEmbedder`` is a deterministic, dependency-free feature-hashing embedder
(unigrams + bigrams + character trigrams, L2-normalised). It needs no model
download, so tests and CI stay offline. ``SentenceTransformerEmbedder`` is the
real semantic option (``EMBEDDING_PROVIDER=sentence-transformers``).
"""

from __future__ import annotations

import hashlib
import math
from typing import Protocol

import numpy as np

from finreport_agent.retrieval.tokenize import tokenize


class Embedder(Protocol):
    dim: int
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    name = "hash"

    def __init__(self, dim: int = 768):
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.md5(feature.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        return idx, sign

    def _features(self, text: str) -> dict[str, float]:
        toks = tokenize(text)
        feats: dict[str, float] = {}
        for t in toks:
            feats[f"w:{t}"] = feats.get(f"w:{t}", 0.0) + 1.0
            # Character trigrams give some robustness to typos ("pasword").
            padded = f"#{t}#"
            for i in range(len(padded) - 2):
                key = f"c:{padded[i:i + 3]}"
                feats[key] = feats.get(key, 0.0) + 0.3
        for a, b in zip(toks, toks[1:], strict=False):
            key = f"b:{a}_{b}"
            feats[key] = feats.get(key, 0.0) + 0.7
        return feats

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat, weight in self._features(text).items():
                idx, sign = self._bucket(feat)
                out[row, idx] += sign * (1.0 + math.log(weight)) if weight >= 1 else sign * weight
            norm = np.linalg.norm(out[row])
            if norm > 0:
                out[row] /= norm
        return out


class SentenceTransformerEmbedder:
    name = "sentence-transformers"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


def build_embedder(provider: str = "hash", model: str = "", dim: int = 768) -> Embedder:
    if provider == "sentence-transformers":
        return SentenceTransformerEmbedder(model or "sentence-transformers/all-MiniLM-L6-v2")
    return HashingEmbedder(dim)
