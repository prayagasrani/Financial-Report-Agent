"""Evaluation metrics (pure functions)."""

from __future__ import annotations

import statistics


def recall_at_k(ranked: list[str], expected: str, k: int) -> float:
    return 1.0 if expected in ranked[:k] else 0.0


def reciprocal_rank(ranked: list[str], expected: str) -> float:
    return 1.0 / (ranked.index(expected) + 1) if expected in ranked else 0.0


def value_match(found: list[float], expected: float, rel_tol: float = 0.005, abs_tol: float = 0.051) -> bool:
    return any(abs(v - expected) <= max(abs(expected) * rel_tol, abs_tol) for v in found)


def keyword_coverage(text: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    low = text.lower()
    return sum(1 for k in keywords if k.lower() in low) / len(keywords)


def precision_recall(found: set, expected: set) -> dict:
    tp = len(found & expected)
    p = tp / len(found) if found else 1.0
    r = tp / len(expected) if expected else 1.0
    return {"precision": round(p, 3), "recall": round(r, 3), "tp": tp, "fp": len(found - expected),
            "fn": len(expected - found)}


def mean(xs: list[float]) -> float:
    return round(statistics.fmean(xs), 4) if xs else 0.0


def percentile(xs: list[float], pct: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return round(s[min(len(s) - 1, round(pct / 100 * (len(s) - 1)))], 4)
