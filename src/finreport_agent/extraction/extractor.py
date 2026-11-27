"""Turn report tables into normalised ``Fact`` rows.

Every value is converted to a single unit (INR crore; EPS stays INR/share):
  1 crore = 10 million = 100 lakh;  1 billion = 100 crore.
Rows whose label is not in the metric dictionary are counted as "unmapped"
so coverage problems are visible instead of silently dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from finreport_agent.extraction.metrics import REPORTED, canonical_metric
from finreport_agent.logging import get_logger
from finreport_agent.models import Fact, ReportDocument
from finreport_agent.parsing.tables import Table, parse_markdown_tables, parse_text_tables

log = get_logger(__name__)

TO_CRORE = {"crore": 1.0, "million": 0.1, "lakh": 0.01, "billion": 100.0}


def to_crore(value: float, unit: str) -> float:
    return round(value * TO_CRORE.get(unit, 1.0), 4)


@dataclass
class ExtractionResult:
    facts: list[Fact] = field(default_factory=list)
    unmapped_labels: list[str] = field(default_factory=list)
    tables: int = 0
    notes: list[dict] = field(default_factory=list)


def _tables_for(doc: ReportDocument) -> list[Table]:
    tables = parse_markdown_tables(doc.text)
    if not tables and doc.metadata.get("format") == "pdf":
        tables = parse_text_tables(doc.text, default_unit=doc.unit)
    return tables


def extract_facts(doc: ReportDocument) -> ExtractionResult:
    result = ExtractionResult()
    for table in _tables_for(doc):
        result.tables += 1
        unit = table.unit or doc.unit
        if table.note:
            result.notes.append({"doc": doc.doc_id, "section": table.section, "note": table.note})
        for label, values in table.rows:
            metric = canonical_metric(label)
            if metric is None:
                result.unmapped_labels.append(f"{doc.doc_id}: {label}")
                continue
            statement = REPORTED[metric][0]
            for year, value in zip(table.years, values, strict=False):
                if value is None:
                    continue
                if metric == "capex":
                    value = abs(value)  # report shows an outflow in parentheses; store as positive spend
                normalised = value if metric == "eps" else to_crore(value, unit)
                result.facts.append(Fact(
                    company=doc.company, fiscal_year=year, metric=metric, value=normalised,
                    unit="INR" if metric == "eps" else "INR crore", statement=statement,
                    source_doc=doc.doc_id, section=table.section, label=label, report_year=doc.fiscal_year,
                ))
    log.debug("facts_extracted", doc=doc.doc_id, facts=len(result.facts), unmapped=len(result.unmapped_labels))
    return result


def extract_all(docs: list[ReportDocument]) -> ExtractionResult:
    total = ExtractionResult()
    for d in docs:
        r = extract_facts(d)
        total.facts += r.facts
        total.unmapped_labels += r.unmapped_labels
        total.tables += r.tables
        total.notes += r.notes
    log.info("extraction_done", reports=len(docs), facts=len(total.facts), tables=total.tables,
             unmapped=len(total.unmapped_labels))
    return total
