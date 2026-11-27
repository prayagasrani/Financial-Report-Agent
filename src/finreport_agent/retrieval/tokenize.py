"""Tokenizer shared by BM25, the hashing embedder and the reranker.

Financial text needs numbers and fiscal years ("fy2024", "2023") kept as
tokens, plus light stemming so "borrowings"/"borrowing" or "margins"/"margin"
collide.
"""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """a an the is are was were be been am i me my we our you your it its this that these those
    to of in on at for from with by and or but not no so if then than as do does did have has had
    can could should would will shall may might must what when where which who whom why how
    tell show give please about""".split()
)


def _stem(tok: str) -> str:
    if tok.isdigit() or len(tok) <= 3 or any(c.isdigit() for c in tok):
        return tok
    if tok.endswith("ing") and len(tok) >= 6:
        tok = tok[:-3]
    elif tok.endswith("ed") and len(tok) >= 5:
        tok = tok[:-2]
    elif tok.endswith("ies") and len(tok) >= 5:
        tok = tok[:-3] + "y"
    elif tok.endswith("s") and len(tok) >= 4 and not tok.endswith(("ss", "us", "is")):
        tok = tok[:-1]
    if tok.endswith("e") and len(tok) > 4:
        tok = tok[:-1]
    return tok


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return [_stem(t) for t in toks]


def content_terms(text: str) -> set[str]:
    return {t for t in tokenize(text) if len(t) >= 3 or t.isdigit()}
