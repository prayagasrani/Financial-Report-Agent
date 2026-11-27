"""Data-quality checks: trust, but verify the extracted numbers.

1. Accounting identities  — PBT = revenue − all expenses; net profit = PBT − tax;
                             total assets = equity + liabilities.
2. Restatements           — the same year reported differently in two reports.
3. Narrative consistency  — claims in management commentary ("EBITDA margin stood
                             at 11.2%") are re-computed from the statements.
"""

from __future__ import annotations

import re

import pandas as pd

from finreport_agent.analytics.ratios import value_at
from finreport_agent.models import ReportDocument

IDENTITY_TOLERANCE = 0.01  # 1% — rounding in published statements

_CLAIM_GROWTH = re.compile(r"(revenue|net profit)\s+(grew|increased|rose|declined|decreased|fell)\s+(?:by\s+)?"
                           r"(-?[\d.]+)%", re.I)
_CLAIM_MARGIN = re.compile(r"(EBITDA margin|net margin|operating margin|gross margin)\s+(?:stood at|was|of)\s+"
                           r"(-?[\d.]+)%", re.I)
_MARGIN_KEYS = {"ebitda margin": "ebitda_margin", "net margin": "net_margin",
                "operating margin": "operating_margin", "gross margin": "gross_margin"}
_GROWTH_KEYS = {"revenue": "revenue_growth", "net profit": "net_profit_growth"}


def _close(a: float, b: float, tol: float = IDENTITY_TOLERANCE) -> bool:
    return abs(a - b) <= max(abs(a), abs(b), 1.0) * tol


def identity_checks(company: str, table: pd.DataFrame) -> list[dict]:
    issues = []
    for y in table.index:
        y = int(y)

        def v(m, y=y):
            return value_at(table, m, y)

        parts = [v(m) for m in ("revenue", "cost_of_revenue", "employee_expenses", "other_expenses",
                                "depreciation", "finance_costs")]
        pbt = v("profit_before_tax")
        if None not in parts and pbt is not None:
            expected = parts[0] - sum(parts[1:])
            if not _close(expected, pbt):
                issues.append({"type": "identity", "severity": "medium", "company": company, "fiscal_year": y,
                               "message": f"PBT {pbt:,.1f} ≠ revenue − expenses {expected:,.1f} "
                                          "(other income or exceptional items may be missing)"})
        tax, np_ = v("tax_expense"), v("net_profit")
        if None not in (pbt, tax, np_) and not _close(pbt - tax, np_):
            issues.append({"type": "identity", "severity": "high", "company": company, "fiscal_year": y,
                           "message": f"Net profit {np_:,.1f} ≠ PBT − tax {pbt - tax:,.1f}"})
        ta, te, tl = v("total_assets"), v("total_equity"), v("total_liabilities")
        if None not in (ta, te, tl) and not _close(ta, te + tl):
            issues.append({"type": "identity", "severity": "high", "company": company, "fiscal_year": y,
                           "message": f"Total assets {ta:,.1f} ≠ equity + liabilities {te + tl:,.1f}"})
    return issues


def narrative_claims(doc: ReportDocument) -> list[dict]:
    claims = []
    for m in _CLAIM_GROWTH.finditer(doc.text):
        sign = -1 if m.group(2).lower() in ("declined", "decreased", "fell") else 1
        claims.append({"metric": _GROWTH_KEYS[m.group(1).lower()], "claimed": sign * abs(float(m.group(3))),
                       "text": m.group(0)})
    for m in _CLAIM_MARGIN.finditer(doc.text):
        claims.append({"metric": _MARGIN_KEYS[m.group(1).lower()], "claimed": float(m.group(2)), "text": m.group(0)})
    return claims


def narrative_consistency(doc: ReportDocument, table: pd.DataFrame, tolerance_pp: float = 0.3) -> list[dict]:
    issues = []
    for c in narrative_claims(doc):
        actual = value_at(table, c["metric"], doc.fiscal_year)
        if actual is None:
            continue
        if abs(actual - c["claimed"]) > tolerance_pp:
            issues.append({"type": "narrative_mismatch", "severity": "high", "company": doc.company,
                           "fiscal_year": doc.fiscal_year, "ref": f"{doc.doc_id} §Chairman's Message",
                           "metric": c["metric"], "claimed": c["claimed"], "computed": round(actual, 2),
                           "message": f"Commentary says \"{c['text']}\" but the statements give {actual:.1f}%"})
    return issues


def run_all(docs: list[ReportDocument], tables: dict[str, pd.DataFrame], restatements: list[dict],
            as_reported=None) -> list[dict]:
    """``as_reported(doc_id)`` returns that report's own figures; commentary is checked against those."""
    issues: list[dict] = []
    for company, t in tables.items():
        issues += identity_checks(company, t)
    for d in docs:
        own = as_reported(d.doc_id) if as_reported else tables.get(d.company)
        if own is not None and not own.empty:
            issues += narrative_consistency(d, own)
    for r in restatements:
        issues.append({"type": "restatement", "severity": "medium", "company": r["company"],
                       "fiscal_year": int(r["fiscal_year"]), "metric": r["metric"],
                       "message": f"{r['metric']} FY{int(r['fiscal_year'])} restated from {r['original']:,.2f} "
                                  f"({r['original_source']}) to {r['restated']:,.2f} ({r['restated_source']})"})
    return issues
