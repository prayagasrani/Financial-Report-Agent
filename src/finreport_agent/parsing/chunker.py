"""Section-aware chunking of annual reports.

Each "##" section becomes one chunk; long narrative sections are windowed.
Financial tables are kept whole (kind="table") — a table split in half loses
its header row and becomes meaningless.
"""

from __future__ import annotations

import re

from finreport_agent.models import Chunk, ReportDocument

_SECTION_RE = re.compile(r"^#{2,3}\s+(.*)$", re.MULTILINE)


def split_sections(markdown: str) -> list[tuple[str, str]]:
    matches = list(_SECTION_RE.finditer(markdown))
    if not matches:
        return [("", markdown.strip())] if markdown.strip() else []
    out: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
        body = markdown[m.end():end].strip()
        if body:
            out.append((m.group(1).strip(), body))
    return out


def _window(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts, start = [], 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        cut = text.rfind(". ", start + max_chars // 2, end)
        cut = end if cut == -1 or end == len(text) else cut + 1
        parts.append(text[start:cut].strip())
        if cut >= len(text):
            break
        start = max(cut - overlap, start + 1)
    return [p for p in parts if p]


def chunk_report(doc: ReportDocument, max_chars: int = 1200, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading, body in split_sections(doc.text):
        is_table = "|---" in body or body.count("|") > 10
        parts = [body] if is_table else _window(body, max_chars, overlap)
        for part in parts:
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}::{len(chunks)}", doc_id=doc.doc_id, company=doc.company,
                fiscal_year=doc.fiscal_year, title=f"{doc.company_name} FY{doc.fiscal_year}",
                heading=heading, text=part, kind="table" if is_table else "text",
            ))
    return chunks


def chunk_reports(docs: list[ReportDocument]) -> list[Chunk]:
    return [c for d in docs for c in chunk_report(d)]
