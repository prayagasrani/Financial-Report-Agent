"""Financial table parsing.

``parse_number`` understands accounting formats: thousands separators,
negatives in parentheses "(1,250.0)", dashes/"nil" for zero, currency symbols.

``parse_markdown_tables`` reads pipe tables (our markdown reports, or HTML/
Docling output converted to markdown). ``parse_text_tables`` is a heuristic
for PDF text, where a statement row looks like
"Revenue from operations   10,980.0   9,720.0".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_ZERO_TOKENS = {"—", "–", "-", "nil", "na", "n/a", ""}
_YEAR_RE = re.compile(r"(?:FY\s*)?(20\d{2})(?:\s*-\s*(\d{2}))?", re.I)
_HEADING_RE = re.compile(r"^#{1,3}\s+(.*)$")
_PAGE_RE = re.compile(r"^#{1,3}\s+Page\s+\d+\s*$", re.I)
_UNIT_RE = re.compile(r"in\s+(crore|million|lakh|billion)", re.I)
_NUM_TOKEN = r"\(?-?[\d,]+(?:\.\d+)?\)?|—|–"


def parse_number(raw: str) -> float | None:
    s = raw.strip().lower().replace("₹", "").replace("rs.", "").replace("inr", "").replace("%", "").strip()
    if s in _ZERO_TOKENS:
        return 0.0
    negative = s.startswith("(") and s.endswith(")")
    s = s.strip("()").replace(",", "").strip()
    if s.startswith("-"):
        negative, s = True, s[1:]
    try:
        value = float(s)
    except ValueError:
        return None
    return -value if negative else value


def parse_year(header: str) -> int | None:
    """'FY2024' -> 2024, '2023-24' -> 2024 (Indian fiscal year ends in March of the later year)."""
    m = _YEAR_RE.search(header)
    if not m:
        return None
    start = int(m.group(1))
    return 2000 + int(m.group(2)) if m.group(2) else start


@dataclass
class Table:
    section: str
    unit: str | None
    years: list[int]
    rows: list[tuple[str, list[float | None]]] = field(default_factory=list)
    note: str = ""


def _split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse_markdown_tables(markdown: str) -> list[Table]:
    tables: list[Table] = []
    section, section_unit = "", None
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        h = _HEADING_RE.match(line)
        if h:
            section, section_unit = h.group(1).strip(), None
        elif (u := _UNIT_RE.search(line)) and not line.lstrip().startswith("|"):
            section_unit = u.group(1).lower()
        if line.lstrip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            header = _split_row(line)
            years = [parse_year(h) for h in header[1:]]
            table = Table(section=section, unit=section_unit, years=[y for y in years if y])
            i += 2
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                cells = _split_row(lines[i])
                if cells and cells[0]:
                    table.rows.append((cells[0], [parse_number(c) for c in cells[1:1 + len(table.years)]]))
                i += 1
            # A note right under the table (e.g. restatement) is kept for provenance.
            j = i
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith("*Note"):
                table.note = lines[j].strip("* ").strip()
            if table.years and table.rows:
                tables.append(table)
            continue
        i += 1
    return tables


_TEXT_ROW_RE = re.compile(rf"^(?P<label>[A-Za-z][A-Za-z0-9 ,'&()/.\-₹]*?)\s+(?P<nums>(?:(?:{_NUM_TOKEN})\s*){{1,3}})$")


def parse_text_tables(text: str, default_unit: str | None = None) -> list[Table]:
    """Heuristic statement parser for PDF-extracted text."""
    tables: list[Table] = []
    current: Table | None = None
    section, unit = "", default_unit
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _PAGE_RE.match(line):
            continue  # a page break must not end a table that continues on the next page
        if h := _HEADING_RE.match(line):
            section, current = h.group(1).strip(), None
            continue
        if u := _UNIT_RE.search(line):
            unit = u.group(1).lower()
        years = [int(y) if not y2 else 2000 + int(y2) for y, y2 in _YEAR_RE.findall(line)]
        if len(years) >= 1 and not re.search(r"[a-z]{4,}", re.sub(r"(?i)particulars|fy", "", line)):
            current = Table(section=section, unit=unit, years=years)
            tables.append(current)
            continue
        if current is None:
            continue
        m = _TEXT_ROW_RE.match(line)
        if m:
            nums = re.findall(_NUM_TOKEN, m.group("nums"))
            current.rows.append((m.group("label").strip(), [parse_number(n) for n in nums[: len(current.years)]]))
    return [t for t in tables if t.rows]
