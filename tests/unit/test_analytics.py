import math

import pandas as pd
import pytest

from finreport_agent.analytics.compare import compare, rank
from finreport_agent.analytics.ratios import add_derived
from finreport_agent.analytics.trends import cagr, detect_flags, trend_summary
from finreport_agent.extraction.validators import identity_checks, narrative_consistency
from finreport_agent.models import ReportDocument


def _wide():
    return pd.DataFrame({
        "revenue": [100.0, 120.0], "cost_of_revenue": [50.0, 66.0], "employee_expenses": [10.0, 14.0],
        "other_expenses": [10.0, 12.0], "depreciation": [5.0, 6.0], "finance_costs": [5.0, 10.0],
        "profit_before_tax": [20.0, 12.0], "tax_expense": [5.0, 3.0], "net_profit": [15.0, 9.0], "eps": [1.5, 0.9],
        "total_assets": [200.0, 260.0], "total_equity": [100.0, 100.0], "total_liabilities": [100.0, 160.0],
        "total_debt": [50.0, 120.0], "cash": [40.0, 20.0], "current_assets": [60.0, 70.0],
        "current_liabilities": [40.0, 60.0], "operating_cash_flow": [20.0, 8.0], "capex": [10.0, 30.0],
    }, index=[2023, 2024])


def test_derived_ratios():
    t = add_derived(_wide(), prices={2024: 18.0}, shares_crore=10)
    assert t.at[2024, "ebitda"] == 28.0 and t.at[2024, "ebit"] == 22.0
    assert t.at[2024, "ebitda_margin"] == pytest.approx(23.33, abs=0.01)
    assert t.at[2024, "net_margin"] == 7.5 and t.at[2024, "roe"] == 9.0
    assert t.at[2024, "debt_to_equity"] == 1.2 and t.at[2024, "interest_coverage"] == 2.2
    assert t.at[2024, "free_cash_flow"] == -22.0 and t.at[2024, "revenue_growth"] == 20.0
    assert t.at[2024, "pe_ratio"] == 20.0 and t.at[2024, "market_cap"] == 180.0
    assert math.isnan(t.at[2023, "revenue_growth"])


def test_zero_debt_cost_gives_nan_not_inf():
    w = _wide()
    w["finance_costs"] = 0.0
    assert math.isnan(add_derived(w).at[2024, "interest_coverage"])


def test_cagr_and_trend():
    assert cagr(100, 121, 2) == 10.0
    assert cagr(-5, 10, 2) is None
    t = trend_summary(add_derived(_wide()), "revenue")
    assert t["direction"] == "rising" and t["yoy_change_pct"][2024] == 20.0


def test_flags_fire_on_deterioration():
    kinds = {f["flag"] for f in detect_flags(add_derived(_wide()))}
    assert {"margin_compression", "profit_decline_despite_growth", "rising_leverage", "weak_interest_coverage",
            "negative_free_cash_flow", "falling_cash", "costs_outpacing_revenue"} <= kinds


def test_compare_and_rank():
    tables = {"A": add_derived(_wide()), "B": add_derived(_wide() * 2)}
    df = compare(tables, ["revenue", "net_margin"], [2024])
    assert set(df.company) == {"A", "B"} and len(df) == 2
    assert rank(tables, "revenue", 2024)[0]["company"] == "B"
    assert rank(tables, "debt_to_equity", 2024)[0]["rank"] == 1  # lower is better, ties keep order


def test_identity_checks():
    t = add_derived(_wide())
    assert identity_checks("A", t) == []
    bad = _wide()
    bad.loc[2024, "net_profit"] = 50.0
    assert any("Net profit" in i["message"] for i in identity_checks("A", add_derived(bad)))


def test_narrative_consistency_catches_wrong_claim():
    t = add_derived(_wide())
    doc = ReportDocument("A-FY2024", "A", "A Ltd", 2024, "t",
                         "## Chairman's Message\nRevenue grew 20.0% and EBITDA margin stood at 30.0%.")
    issues = narrative_consistency(doc, t)
    assert len(issues) == 1 and issues[0]["metric"] == "ebitda_margin" and issues[0]["claimed"] == 30.0
