"""Trend analysis and rule-based red/green flags.

Rules are deliberately simple and explainable, like an analyst's checklist —
each flag says which year, which numbers, and why it matters.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from finreport_agent.analytics.ratios import value_at


def cagr(start: float, end: float, periods: int) -> float | None:
    if periods <= 0 or start is None or end is None or start <= 0 or end <= 0:
        return None
    return round(((end / start) ** (1 / periods) - 1) * 100, 2)


def trend_summary(table: pd.DataFrame, metric: str) -> dict:
    if table.empty or metric not in table.columns:
        return {"metric": metric, "values": {}, "direction": "unknown"}
    s = table[metric].dropna()
    values = {int(y): float(v) for y, v in s.items()}
    years = sorted(values)
    out: dict = {"metric": metric, "values": values, "yoy_change_pct": {}, "direction": "unknown"}
    for a, b in zip(years, years[1:], strict=False):
        if values[a]:
            out["yoy_change_pct"][b] = round((values[b] / values[a] - 1) * 100, 2)
    if len(years) >= 2:
        diffs = np.diff([values[y] for y in years])
        out["direction"] = ("rising" if (diffs > 0).all() else "falling" if (diffs < 0).all() else "mixed")
        out["cagr_pct"] = cagr(values[years[0]], values[years[-1]], years[-1] - years[0])
        slope = np.polyfit(years, [values[y] for y in years], 1)[0]
        out["slope_per_year"] = round(float(slope), 2)
    return out


def _money(v: float) -> str:
    return f"{'-' if v < 0 else ''}₹{abs(v):,.1f} crore"


def _flag(kind: str, severity: str, year: int, message: str, metrics: list[str]) -> dict:
    return {"flag": kind, "severity": severity, "fiscal_year": year, "message": message, "metrics": metrics}


def detect_flags(table: pd.DataFrame) -> list[dict]:
    flags: list[dict] = []
    if table.empty:
        return flags
    years = sorted(int(y) for y in table.index)
    for prev, cur in zip(years, years[1:], strict=False):
        def v(m, y=cur):
            return value_at(table, m, y)

        for m, label in (("ebitda_margin", "EBITDA margin"), ("net_margin", "Net margin")):
            a, b = v(m, prev), v(m)
            if a is not None and b is not None and b - a <= -1.0:
                flags.append(_flag("margin_compression", "high" if b - a <= -2 else "medium", cur,
                                   f"{label} fell {a - b:.1f} pp from {a:.1f}% to {b:.1f}%", [m]))
        rg, pg = v("revenue_growth"), v("net_profit_growth")
        if rg is not None and pg is not None and rg > 0 and pg < -1:
            flags.append(_flag("profit_decline_despite_growth", "high", cur,
                               f"Revenue grew {rg:.1f}% but net profit fell {abs(pg):.1f}%",
                               ["revenue", "net_profit"]))
        for m, label in (("employee_expenses", "Employee costs"), ("cost_of_revenue", "Cost of revenue")):
            a, b = v(m, prev), v(m)
            if a and b and rg is not None:
                g = (b / a - 1) * 100
                if g > rg + 3:
                    flags.append(_flag("costs_outpacing_revenue", "medium", cur,
                                       f"{label} grew {g:.1f}% vs revenue growth of {rg:.1f}%", [m, "revenue"]))
        a, b = v("debt_to_equity", prev), v("debt_to_equity")
        if a is not None and b is not None and (b - a >= 0.3 or b >= 2.0):
            flags.append(_flag("rising_leverage", "high" if b >= 2 else "medium", cur,
                               f"Debt-to-equity rose from {a:.2f}x to {b:.2f}x", ["total_debt", "total_equity"]))
        a, b = v("cash", prev), v("cash")
        if a and b is not None and (b / a - 1) <= -0.15:
            flags.append(_flag("falling_cash", "medium", cur, f"Cash fell {(1 - b / a) * 100:.1f}% to {_money(b)}",
                               ["cash"]))

    for y in years:
        ic = value_at(table, "interest_coverage", y)
        if ic is not None and not math.isinf(ic) and ic < 3:
            flags.append(_flag("weak_interest_coverage", "high" if ic < 1.5 else "medium", y,
                               f"Interest coverage is only {ic:.2f}x (EBIT / finance costs)", ["finance_costs"]))
        fcf = value_at(table, "free_cash_flow", y)
        if fcf is not None and fcf < 0:
            flags.append(_flag("negative_free_cash_flow", "medium", y,
                               f"Free cash flow was negative ({_money(fcf)}): capex exceeded operating cash flow",
                               ["operating_cash_flow", "capex"]))
        ocf, np_ = value_at(table, "operating_cash_flow", y), value_at(table, "net_profit", y)
        if ocf is not None and np_ and np_ > 0 and ocf < np_:
            flags.append(_flag("weak_cash_conversion", "low", y,
                               f"Operating cash flow ({_money(ocf)}) was below net profit ({_money(np_)})",
                               ["operating_cash_flow", "net_profit"]))

    rev = trend_summary(table, "revenue")
    if rev.get("cagr_pct") and rev["cagr_pct"] >= 15:
        flags.append(_flag("strong_revenue_growth", "positive", years[-1],
                           f"Revenue CAGR of {rev['cagr_pct']:.1f}% over FY{years[0]}–FY{years[-1]}", ["revenue"]))
    nm = trend_summary(table, "net_margin")
    if nm.get("direction") == "rising" and len(years) >= 3:
        flags.append(_flag("improving_profitability", "positive", years[-1],
                           "Net margin improved every year", ["net_profit", "revenue"]))
    return flags
