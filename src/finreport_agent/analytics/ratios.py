"""Derived metrics and ratios with Pandas.

All formulas live in ``FORMULAS`` so answers and reports can show exactly how a
number was computed ("EBITDA = revenue − cost of revenue − employee − other").
Assumptions (documented, not hidden):
  * ROE uses closing equity (average equity needs a year we may not have).
  * Interest coverage = EBIT / finance costs; undefined (NaN) when there is no debt cost.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FORMULAS: dict[str, tuple[str, list[str]]] = {
    "gross_profit": ("revenue − cost_of_revenue", ["revenue", "cost_of_revenue"]),
    "ebitda": ("revenue − cost_of_revenue − employee_expenses − other_expenses",
               ["revenue", "cost_of_revenue", "employee_expenses", "other_expenses"]),
    "ebit": ("EBITDA − depreciation", ["revenue", "cost_of_revenue", "employee_expenses", "other_expenses",
                                       "depreciation"]),
    "total_expenses": ("cost_of_revenue + employee + other + depreciation + finance_costs",
                       ["cost_of_revenue", "employee_expenses", "other_expenses", "depreciation", "finance_costs"]),
    "free_cash_flow": ("operating_cash_flow − capex", ["operating_cash_flow", "capex"]),
    "gross_margin": ("gross_profit / revenue × 100", ["revenue", "cost_of_revenue"]),
    "ebitda_margin": ("EBITDA / revenue × 100", ["revenue", "cost_of_revenue", "employee_expenses", "other_expenses"]),
    "operating_margin": ("EBIT / revenue × 100", ["revenue", "cost_of_revenue", "employee_expenses",
                                                  "other_expenses", "depreciation"]),
    "net_margin": ("net_profit / revenue × 100", ["net_profit", "revenue"]),
    "employee_cost_ratio": ("employee_expenses / revenue × 100", ["employee_expenses", "revenue"]),
    "roe": ("net_profit / closing total_equity × 100", ["net_profit", "total_equity"]),
    "debt_to_equity": ("total_debt / total_equity", ["total_debt", "total_equity"]),
    "current_ratio": ("current_assets / current_liabilities", ["current_assets", "current_liabilities"]),
    "interest_coverage": ("EBIT / finance_costs", ["revenue", "cost_of_revenue", "employee_expenses",
                                                   "other_expenses", "depreciation", "finance_costs"]),
    "revenue_growth": ("(revenue_t / revenue_t−1 − 1) × 100", ["revenue"]),
    "net_profit_growth": ("(net_profit_t / net_profit_t−1 − 1) × 100", ["net_profit"]),
    "eps_growth": ("(eps_t / eps_t−1 − 1) × 100", ["eps"]),
    "pe_ratio": ("share price at year end / EPS", ["eps"]),
    "market_cap": ("share price × shares outstanding", []),
}


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    return df[name] if name in df.columns else pd.Series(np.nan, index=df.index)


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.replace(0, np.nan)


def add_derived(wide: pd.DataFrame, prices: dict[int, float] | None = None,
                shares_crore: float | None = None) -> pd.DataFrame:
    """``wide``: index = fiscal_year, columns = reported metrics (INR crore)."""
    if wide.empty:
        return wide
    df = wide.copy().sort_index()
    rev = _col(df, "revenue")
    df["gross_profit"] = rev - _col(df, "cost_of_revenue")
    df["ebitda"] = df["gross_profit"] - _col(df, "employee_expenses") - _col(df, "other_expenses")
    df["ebit"] = df["ebitda"] - _col(df, "depreciation")
    df["total_expenses"] = (_col(df, "cost_of_revenue") + _col(df, "employee_expenses") + _col(df, "other_expenses")
                            + _col(df, "depreciation") + _col(df, "finance_costs"))
    df["free_cash_flow"] = _col(df, "operating_cash_flow") - _col(df, "capex")
    df["gross_margin"] = _safe_div(df["gross_profit"], rev) * 100
    df["ebitda_margin"] = _safe_div(df["ebitda"], rev) * 100
    df["operating_margin"] = _safe_div(df["ebit"], rev) * 100
    df["net_margin"] = _safe_div(_col(df, "net_profit"), rev) * 100
    df["employee_cost_ratio"] = _safe_div(_col(df, "employee_expenses"), rev) * 100
    df["roe"] = _safe_div(_col(df, "net_profit"), _col(df, "total_equity")) * 100
    df["debt_to_equity"] = _safe_div(_col(df, "total_debt"), _col(df, "total_equity"))
    df["current_ratio"] = _safe_div(_col(df, "current_assets"), _col(df, "current_liabilities"))
    df["interest_coverage"] = _safe_div(df["ebit"], _col(df, "finance_costs"))
    df["revenue_growth"] = rev.pct_change(fill_method=None) * 100
    df["net_profit_growth"] = _col(df, "net_profit").pct_change(fill_method=None) * 100
    df["eps_growth"] = _col(df, "eps").pct_change(fill_method=None) * 100
    if prices:
        price = pd.Series({y: prices.get(int(y), np.nan) for y in df.index}, dtype=float)
        df["pe_ratio"] = _safe_div(price, _col(df, "eps"))
        if shares_crore:
            df["market_cap"] = price * shares_crore
    return df.round(2)


def value_at(table: pd.DataFrame, metric: str, year: int) -> float | None:
    if table.empty or metric not in table.columns or year not in table.index:
        return None
    v = table.at[year, metric]
    return None if pd.isna(v) else float(v)
