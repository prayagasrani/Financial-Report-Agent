"""FinancialAnalytics: one façade over facts + ratios + trends + quality checks.

Every number it returns carries the citation refs of the statement rows it
was computed from, so tools, reports and the API stay evidence-backed.
"""

from __future__ import annotations

from functools import cached_property

import pandas as pd

from finreport_agent.analytics.compare import compare, rank
from finreport_agent.analytics.ratios import FORMULAS, add_derived, value_at
from finreport_agent.analytics.trends import detect_flags, trend_summary
from finreport_agent.extraction import validators
from finreport_agent.extraction.metrics import DERIVED, REPORTED, display, unit_of
from finreport_agent.indexing.indexer import ReportIndex
from finreport_agent.models import ReportDocument


class FinancialAnalytics:
    def __init__(self, index: ReportIndex, market=None, companies_meta: dict[str, dict] | None = None):
        self.index = index
        self.store = index.facts
        self.market = market
        self.meta = companies_meta or {}

    # ------------------------------------------------------------------ tables
    @cached_property
    def tables(self) -> dict[str, pd.DataFrame]:
        out = {}
        for c in self.store.companies():
            prices = self.market.year_end_prices(c) if self.market else None
            shares = self.meta.get(c, {}).get("shares_outstanding_crore")
            out[c] = add_derived(self.store.wide(c), prices, shares)
        return out

    def table(self, company: str) -> pd.DataFrame:
        return self.tables.get(company, pd.DataFrame())

    def name(self, company: str) -> str:
        return self.index.company_names().get(company) or self.meta.get(company, {}).get("name", company)

    # ------------------------------------------------------------------ refs
    def refs_for(self, company: str, metric: str, year: int) -> list[str]:
        if metric in REPORTED:
            return self.store.refs(company, year, [metric])
        inputs = FORMULAS.get(metric, ("", []))[1]
        refs = self.store.refs(company, year, inputs) if inputs else []
        if metric.endswith("_growth"):
            refs += self.store.refs(company, year - 1, inputs)
        if metric in ("pe_ratio", "market_cap"):
            refs.append(f"Market: {company} FY{year}")
        return sorted(set(refs))

    # ------------------------------------------------------------------ queries
    def metric(self, company: str, metric: str, year: int) -> dict:
        value = value_at(self.table(company), metric, year)
        out = {"company": company, "company_name": self.name(company), "metric": metric,
               "metric_name": display(metric), "fiscal_year": year, "value": value, "unit": unit_of(metric),
               "refs": self.refs_for(company, metric, year) if value is not None else []}
        if metric in FORMULAS:
            out["formula"] = FORMULAS[metric][0]
        if metric in REPORTED:
            fact = self.store.get(company, metric, year)
            if fact:
                out["reported_label"] = fact["label"]
        prev = value_at(self.table(company), metric, year - 1)
        if value is not None and prev not in (None, 0) and unit_of(metric) not in ("%",):
            out["previous_year_value"] = prev
            out["yoy_change_pct"] = round((value / prev - 1) * 100, 2)
            out["refs"] = sorted(set(out["refs"]) | set(self.refs_for(company, metric, year - 1)))
        elif value is not None and prev is not None and unit_of(metric) == "%":
            out["previous_year_value"] = prev
            out["change_pp"] = round(value - prev, 2)
            out["refs"] = sorted(set(out["refs"]) | set(self.refs_for(company, metric, year - 1)))
        return out

    def compare(self, metrics: list[str], companies: list[str] | None = None,
                years: list[int] | None = None) -> dict:
        companies = companies or self.store.companies()
        tables = {c: self.table(c) for c in companies}
        df = compare(tables, metrics, years)
        latest = max(years) if years else max(self.store.years())
        refs = sorted({r for c in companies for m in metrics for y in (years or [latest])
                       for r in self.refs_for(c, m, y)})
        return {"metrics": metrics, "years": years or [latest], "rows": df.to_dict("records"),
                "ranking": {m: rank(tables, m, latest) for m in metrics}, "refs": refs,
                "formulas": {m: FORMULAS[m][0] for m in metrics if m in FORMULAS}}

    def trend(self, company: str, metric: str) -> dict:
        out = trend_summary(self.table(company), metric)
        out.update({"company": company, "metric_name": display(metric), "unit": unit_of(metric),
                    "refs": sorted({r for y in out.get("values", {}) for r in self.refs_for(company, metric, y)})})
        return out

    def flags(self, company: str) -> list[dict]:
        flags = detect_flags(self.table(company))
        for f in flags:
            f["company"] = company
            f["refs"] = sorted({r for m in f["metrics"] for y in (f["fiscal_year"], f["fiscal_year"] - 1)
                                for r in self.refs_for(company, m, y)})
        return flags

    def _docs(self) -> list[ReportDocument]:
        """Rebuild light documents from indexed chunks (narrative checks need the text)."""
        docs = []
        for doc_id, meta in self.index.reports.items():
            text = "\n\n".join(f"## {c.heading}\n{c.text}" for c in self.index.chunks.values() if c.doc_id == doc_id)
            docs.append(ReportDocument(doc_id, meta["company"], meta["company_name"], meta["fiscal_year"],
                                       meta["title"], text, meta.get("unit", "crore")))
        return docs

    def as_reported_table(self, doc_id: str) -> pd.DataFrame:
        """Figures exactly as printed in one report (current + prior-year columns).
        Management commentary must be checked against these, not against later restatements."""
        d = self.store.all_facts[self.store.all_facts.source_doc == doc_id]
        if d.empty:
            return pd.DataFrame()
        wide = d.pivot_table(index="fiscal_year", columns="metric", values="value", aggfunc="first").sort_index()
        return add_derived(wide)

    def quality_issues(self, company: str | None = None) -> list[dict]:
        tables = {c: t for c, t in self.tables.items() if company in (None, c)}
        docs = [d for d in self._docs() if company in (None, d.company)]
        rest = [r for r in self.store.restatements if company in (None, r["company"])]
        issues = validators.run_all(docs, tables, rest, self.as_reported_table)
        for i in issues:
            i.setdefault("ref", f"{i['company']}-FY{i['fiscal_year']}")
        return issues

    def key_metrics(self) -> list[str]:
        return ["revenue", "ebitda", "net_profit", "ebitda_margin", "net_margin", "roe", "debt_to_equity",
                "free_cash_flow", "eps"]

    def is_known_metric(self, metric: str) -> bool:
        return metric in REPORTED or metric in DERIVED
