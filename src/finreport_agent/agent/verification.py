"""Grounding checks for financial answers.

Citations: every [AURR-FY2024 §Statement of Profit and Loss] must be a ref a
tool actually returned.

Numbers: the costly failure in finance is a *plausible wrong number*. Every
number in the answer (except years, list markers and numbers inside citations)
must match a number present in the evidence within a small relative
tolerance; "₹67,500 million" is also checked as 6,750 crore. Unmatched
numbers are reported so the agent can fall back to a deterministic answer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from finreport_agent.models import Citation

_CITE_RE = re.compile(r"\[([^\[\]]{3,160})\]")
_SPLIT_RE = re.compile(r";\s*|,\s*(?=[A-Z]{2,6}-FY\d{4}|Market:)")
_DOC_RE = re.compile(r"^[A-Z]{2,6}-FY\d{4}$")
_SECTION_RE = re.compile(r"^[A-Z]{2,6}-FY\d{4}\s*§\s*.+$")
_MARKET_RE = re.compile(r"^Market:\s*[A-Z]{2,6}\s+FY\d{4}$", re.I)

_NUM_RE = re.compile(r"(?<![\w.])[-−]?(?:₹\s?)?\d[\d,]*(?:\.\d+)?(?:\s?(%|x|pp|crore|million|cr\b|lakh))?", re.I)
_YEAR_CTX = re.compile(r"FY\s?$|FY\d{2}–?$", re.I)


def normalize_ref(ref: str) -> str:
    ref = re.sub(r"\s+", " ", ref.strip())
    return re.sub(r"\s*§\s*", " §", ref)


def classify_ref(ref: str) -> str | None:
    if _SECTION_RE.match(ref):
        return "section"
    if _DOC_RE.match(ref):
        return "report"
    if _MARKET_RE.match(ref):
        return "market"
    return None


def extract_citations(text: str) -> list[Citation]:
    out, seen = [], set()
    for m in _CITE_RE.finditer(text):
        for part in _SPLIT_RE.split(m.group(1)):
            ref = normalize_ref(part)
            kind = classify_ref(ref)
            if kind and ref.lower() not in seen:
                seen.add(ref.lower())
                out.append(Citation(ref, kind))
    return out


def verify_citations(citations: list[Citation], evidence_refs: Iterable[str]) -> dict:
    known = {normalize_ref(r).lower() for r in evidence_refs}
    docs = {k.split(" §")[0] for k in known}
    supported, unsupported = [], []
    for c in citations:
        key = c.ref.lower()
        ok = key in known or (c.kind == "report" and key in docs)
        (supported if ok else unsupported).append(c.ref)
    return {"supported": supported, "unsupported": unsupported,
            "support_rate": len(supported) / len(citations) if citations else 1.0}


# ---------------------------------------------------------------------- numbers
def _to_float(raw: str) -> float:
    return float(raw.replace(",", "").replace("₹", "").replace("−", "-").strip())


def extract_numbers(text: str) -> list[dict]:
    """Numbers that make a factual claim (years, citations and list markers excluded)."""
    stripped = _CITE_RE.sub(" ", text)
    out = []
    for m in _NUM_RE.finditer(stripped):
        token = m.group(0)
        unit = (m.group(1) or "").lower()
        num_part = re.sub(r"(?i)\s?(%|x|pp|crore|million|cr|lakh)$", "", token).strip()
        try:
            value = _to_float(num_part)
        except ValueError:
            continue
        start = m.start()
        before = stripped[max(0, start - 3):start]
        line_start = stripped.rfind("\n", 0, start) + 1
        is_list_marker = stripped[line_start:start].strip() == "" and stripped[m.end():m.end() + 1] == "." \
            and value < 20 and "." not in num_part
        is_year = (not unit and "," not in num_part and "." not in num_part and 1990 <= abs(value) <= 2100) \
            or bool(_YEAR_CTX.search(before))
        if is_list_marker or is_year:
            continue
        out.append({"text": token.strip(), "value": value, "unit": unit})
    return out


def evidence_numbers(payloads: Iterable[object]) -> list[float]:
    nums: list[float] = []

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, int | float):
            nums.append(float(x))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list | tuple):
            for v in x:
                walk(v)
        elif isinstance(x, str):
            for n in extract_numbers(x):
                nums.append(n["value"])

    for p in payloads:
        walk(p)
    return nums


def _matches(value: float, pool: list[float], rel_tol: float) -> bool:
    for e in pool:
        if abs(value - e) <= max(abs(e) * rel_tol, 0.051):
            return True
        if abs(abs(value) - abs(e)) <= max(abs(e) * rel_tol, 0.051):  # "fell 29.2%" vs growth of -29.2
            return True
    return False


def verify_numbers(answer: str, payloads: Iterable[object], rel_tol: float = 0.005) -> dict:
    pool = evidence_numbers(payloads)
    found = extract_numbers(answer)
    supported, unsupported = [], []
    for n in found:
        candidates = [n["value"]]
        if n["unit"] == "million":
            candidates.append(n["value"] / 10)   # ₹ million -> ₹ crore
        if n["unit"] == "lakh":
            candidates.append(n["value"] / 100)
        ok = any(_matches(c, pool, rel_tol) for c in candidates)
        (supported if ok else unsupported).append(n["text"])
    return {"checked": len(found), "supported": supported, "unsupported": unsupported,
            "support_rate": len(supported) / len(found) if found else 1.0}
