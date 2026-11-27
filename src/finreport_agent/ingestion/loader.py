"""Load annual reports into ``ReportDocument`` objects.

Supported inputs in ``<data_dir>/reports``:
  *.md / *.txt   with YAML front matter (company, company_name, fiscal_year, currency_unit, title)
  *.pdf          via pypdf (optional extra). Metadata comes from the file name
                 ``TICKER_FY2024.pdf`` plus ``companies.json``; each page becomes a
                 "## Page N" section so citations can point at pages.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import yaml

from finreport_agent.logging import get_logger
from finreport_agent.models import ReportDocument, doc_id_for

log = get_logger(__name__)

_FILENAME_RE = re.compile(r"^(?P<ticker>[A-Z]{2,6})[_-]FY(?P<year>\d{4})$", re.I)
_UNIT_RE = re.compile(r"in\s+(crore|million|lakh|billion)", re.I)


def content_hash(raw: bytes | str) -> str:
    data = raw.encode("utf-8") if isinstance(raw, str) else raw
    return hashlib.sha256(data).hexdigest()[:16]


def parse_front_matter(raw: str) -> tuple[dict, str]:
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            return yaml.safe_load(parts[1]) or {}, parts[2].lstrip("\n")
    return {}, raw


def detect_unit(text: str, default: str = "crore") -> str:
    m = _UNIT_RE.search(text)
    return m.group(1).lower() if m else default


def load_companies(data_dir: Path) -> dict[str, dict]:
    path = data_dir / "companies.json"
    if not path.exists():
        return {}
    return {c["ticker"]: c for c in json.loads(path.read_text(encoding="utf-8"))}


def _meta_from_filename(path: Path, companies: dict[str, dict]) -> tuple[str, int, str]:
    m = _FILENAME_RE.match(path.stem)
    if not m:
        raise ValueError(f"cannot infer company/year from {path.name}; use TICKER_FY2024.pdf")
    ticker = m.group("ticker").upper()
    return ticker, int(m.group("year")), companies.get(ticker, {}).get("name", ticker)


def load_markdown_report(path: Path, companies: dict[str, dict]) -> ReportDocument:
    raw = path.read_text(encoding="utf-8")
    meta, body = parse_front_matter(raw)
    if meta.get("company") and meta.get("fiscal_year"):
        ticker, year = str(meta["company"]).upper(), int(meta["fiscal_year"])
        name = meta.get("company_name") or companies.get(ticker, {}).get("name", ticker)
    else:
        ticker, year, name = _meta_from_filename(path, companies)
    return ReportDocument(
        doc_id=doc_id_for(ticker, year), company=ticker, company_name=name, fiscal_year=year,
        title=meta.get("title") or f"{name} Annual Report FY{year}", text=body,
        unit=str(meta.get("currency_unit") or detect_unit(body)), source_path=path.as_posix(),
        content_hash=content_hash(raw), metadata={k: v for k, v in meta.items() if k in ("sector",)},
    )


def load_pdf_report(path: Path, companies: dict[str, dict]) -> ReportDocument:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("PDF support needs `pip install -e .[pdf]`") from exc
    ticker, year, name = _meta_from_filename(path, companies)
    reader = PdfReader(str(path))
    pages = [f"## Page {i}\n{(page.extract_text() or '').strip()}" for i, page in enumerate(reader.pages, 1)]
    text = "\n\n".join(pages)
    return ReportDocument(
        doc_id=doc_id_for(ticker, year), company=ticker, company_name=name, fiscal_year=year,
        title=f"{name} Annual Report FY{year}", text=text, unit=detect_unit(text),
        source_path=path.as_posix(), content_hash=content_hash(path.read_bytes()), metadata={"format": "pdf"},
    )


def load_reports(data_dir: str | Path) -> list[ReportDocument]:
    data_dir = Path(data_dir)
    reports_dir = data_dir / "reports"
    if not reports_dir.exists():
        raise FileNotFoundError(f"reports folder not found: {reports_dir}")
    companies = load_companies(data_dir)
    docs: list[ReportDocument] = []
    for path in sorted(reports_dir.iterdir()):
        suffix = path.suffix.lower()
        try:
            if suffix in (".md", ".txt"):
                docs.append(load_markdown_report(path, companies))
            elif suffix == ".pdf":
                docs.append(load_pdf_report(path, companies))
        except (ValueError, ImportError) as exc:
            log.warning("report_skipped", path=str(path), error=str(exc))
    log.info("reports_loaded", count=len(docs), data_dir=str(data_dir))
    return docs
