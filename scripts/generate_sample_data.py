"""Generate the synthetic annual reports used by the demo, tests and evals.

Three fictional listed companies x three fiscal years (FY2022-FY2024). Every
report is internally consistent and deliberately contains the things that make
real annual reports hard to parse:

  * different line-item names for the same metric across companies
    ("Revenue from operations" / "Income from sale of power" / "Revenue")
  * different units (Cobalt reports in ₹ million, the others in ₹ crore)
  * negatives in parentheses, "—" for zero, thousands separators
  * a current-year AND a prior-year column in every statement
  * a restatement (Bharat GreenPower FY2023 revenue, restated in the FY2024 report)
  * a management claim that does not match the statements (Aurora FY2024 EBITDA margin)

Writes sample_data/reports/*.md, companies.json, market_prices.json and
ground_truth_facts.csv (the "answer key" for extraction accuracy).

    python scripts/generate_sample_data.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LF = "\n"  # always write Unix line endings so the files are byte-identical on Windows and Linux CI
OUT = ROOT / "sample_data"
YEARS = [2022, 2023, 2024]

COMPANIES = {
    "AURR": {
        "name": "Aurora Retail Ltd", "sector": "Retail", "unit": "crore", "shares_crore": 50.0,
        "labels": {
            "revenue": "Revenue from operations", "cost_of_revenue": "Cost of goods sold",
            "employee_expenses": "Employee benefits expense", "other_expenses": "Other expenses",
            "depreciation": "Depreciation and amortisation expense", "finance_costs": "Finance costs",
            "profit_before_tax": "Profit before tax", "tax_expense": "Tax expense",
            "net_profit": "Profit for the year", "eps": "Basic EPS (₹)",
            "total_assets": "Total assets", "total_equity": "Total equity",
            "total_liabilities": "Total liabilities", "total_debt": "Borrowings",
            "cash": "Cash and cash equivalents", "current_assets": "Total current assets",
            "current_liabilities": "Total current liabilities",
            "operating_cash_flow": "Net cash from operating activities",
            "capex": "Purchase of property, plant and equipment",
        },
        "inputs": {
            "revenue": [8450.0, 9720.0, 10980.0], "cogs_pct": [0.72, 0.725, 0.75],
            "employee_expenses": [507.0, 583.0, 659.0], "other_expenses": [845.0, 952.0, 1120.0],
            "depreciation": [210.0, 245.0, 290.0], "finance_costs": [60.0, 72.0, 95.0],
            "total_assets": [5200.0, 5900.0, 6850.0], "total_equity": [2600.0, 2980.0, 3310.0],
            "total_debt": [640.0, 760.0, 1150.0], "cash": [420.0, 380.0, 290.0],
            "current_assets": [2300.0, 2620.0, 3050.0], "current_liabilities": [1550.0, 1800.0, 2240.0],
            "operating_cash_flow": [820.0, 930.0, 760.0], "capex": [410.0, 520.0, 780.0],
        },
        "price": [412.0, 468.0, 455.0],
        "business": ("Aurora Retail operates 640 value-fashion and grocery stores across 18 Indian states "
                     "and an e-commerce channel that contributed 14% of sales in FY2024."),
        "drivers": {
            2022: "Footfall recovered strongly after pandemic restrictions eased, and 45 new stores were opened.",
            2023: "Same-store sales grew 9% while the private-label share of apparel sales rose to 38%.",
            2024: ("Revenue growth was led by 70 new stores, but heavier promotional discounting and higher "
                   "freight costs compressed gross margins. Inventory build-up ahead of the festive season "
                   "reduced operating cash flow."),
        },
        "risks": [
            "Intense price competition from quick-commerce and online marketplaces.",
            "Inventory obsolescence risk in fashion categories.",
            "Rising store rentals and freight costs that may compress margins.",
            "Dependence on a limited number of third-party logistics partners.",
        ],
        "outlook": "Management plans 60 new stores in FY2025 and a cost-efficiency programme targeting 1% savings on sales.",
    },
    "BGPL": {
        "name": "Bharat GreenPower Ltd", "sector": "Renewable Energy", "unit": "crore", "shares_crore": 120.0,
        "labels": {
            "revenue": "Income from sale of power", "cost_of_revenue": "Generation and O&M expenses",
            "employee_expenses": "Staff costs", "other_expenses": "Other expenses",
            "depreciation": "Depreciation and amortisation expense", "finance_costs": "Interest expense",
            "profit_before_tax": "Profit before tax", "tax_expense": "Total tax expense",
            "net_profit": "Profit after tax", "eps": "Basic EPS (₹)",
            "total_assets": "Total assets", "total_equity": "Total shareholders' equity",
            "total_liabilities": "Total liabilities", "total_debt": "Total borrowings",
            "cash": "Cash and bank balances", "current_assets": "Total current assets",
            "current_liabilities": "Total current liabilities",
            "operating_cash_flow": "Net cash generated from operating activities",
            "capex": "Capital expenditure on power projects",
        },
        "inputs": {
            "revenue": [2150.0, 2610.0, 3380.0], "cogs_pct": [0.45, 0.45, 0.45],
            "employee_expenses": [129.0, 157.0, 203.0], "other_expenses": [172.0, 209.0, 270.0],
            "depreciation": [330.0, 420.0, 560.0], "finance_costs": [240.0, 330.0, 470.0],
            "total_assets": [11400.0, 14300.0, 19100.0], "total_equity": [3900.0, 4350.0, 5000.0],
            "total_debt": [6800.0, 8900.0, 12400.0], "cash": [610.0, 740.0, 880.0],
            "current_assets": [1350.0, 1600.0, 2050.0], "current_liabilities": [1120.0, 1390.0, 1980.0],
            "operating_cash_flow": [1040.0, 1280.0, 1610.0], "capex": [2600.0, 3400.0, 4950.0],
        },
        "price": [96.0, 118.0, 141.0],
        "business": ("Bharat GreenPower develops and operates solar and wind assets with an operational "
                     "capacity of 4.1 GW at the end of FY2024, selling power under 25-year agreements."),
        "drivers": {
            2022: "Commissioning of 600 MW of solar capacity in Rajasthan drove generation growth.",
            2023: "Wind generation improved on better plant load factors and 750 MW of new capacity.",
            2024: ("Revenue grew on 1.1 GW of new capacity. The expansion was largely debt-funded, so "
                   "interest expense rose sharply and net margins declined."),
        },
        "risks": [
            "High leverage: borrowings funded most of the capacity expansion.",
            "Interest rate risk on floating-rate project loans.",
            "Counterparty risk from delayed payments by state distribution companies.",
            "Weather variability affecting solar irradiation and wind speeds.",
        ],
        "outlook": "The company targets 6 GW of operational capacity by FY2026 and plans to refinance high-cost debt.",
        # FY2023 revenue restated in the FY2024 report (deferred-tariff accounting change)
        "restatement": {"year": 2023, "revenue_delta": -25.0,
                        "note": "FY2023 figures restated for a change in accounting policy for deferred tariffs."},
    },
    "CSSL": {
        "name": "Cobalt Software Systems Ltd", "sector": "IT Services", "unit": "million", "shares_crore": 30.0,
        "labels": {
            "revenue": "Revenue", "cost_of_revenue": "Cost of services",
            "employee_expenses": "Employee benefit costs", "other_expenses": "Other operating expenses",
            "depreciation": "Depreciation and amortization", "finance_costs": "Finance costs",
            "profit_before_tax": "Profit before tax", "tax_expense": "Income tax expense",
            "net_profit": "Net profit", "eps": "Basic EPS (₹)",
            "total_assets": "Total assets", "total_equity": "Total equity",
            "total_liabilities": "Total liabilities", "total_debt": "Borrowings",
            "cash": "Cash and cash equivalents", "current_assets": "Total current assets",
            "current_liabilities": "Total current liabilities",
            "operating_cash_flow": "Net cash from operating activities",
            "capex": "Purchase of property and equipment",
        },
        "inputs": {
            "revenue": [5200.0, 6030.0, 6750.0], "cogs_pct": [0.38, 0.38, 0.38],
            "employee_expenses": [1560.0, 1930.0, 2295.0], "other_expenses": [520.0, 590.0, 650.0],
            "depreciation": [95.0, 110.0, 130.0], "finance_costs": [8.0, 9.0, 10.0],
            "total_assets": [4600.0, 5350.0, 6050.0], "total_equity": [3450.0, 3980.0, 4520.0],
            "total_debt": [0.0, 0.0, 0.0], "cash": [1450.0, 1720.0, 1980.0],
            "current_assets": [2900.0, 3350.0, 3800.0], "current_liabilities": [820.0, 950.0, 1090.0],
            "operating_cash_flow": [1030.0, 1150.0, 1240.0], "capex": [160.0, 190.0, 230.0],
        },
        "price": [1480.0, 1610.0, 1525.0],
        "business": ("Cobalt Software Systems provides cloud migration, data engineering and managed IT "
                     "services to banking and retail clients in North America, Europe and India."),
        "drivers": {
            2022: "Large-deal wins in cloud migration drove broad-based growth across geographies.",
            2023: "Growth continued with 11 new clients above USD 10 million in annual billing.",
            2024: ("Revenue growth slowed as banking clients delayed discretionary projects, while wage "
                   "hikes and higher subcontracting pushed employee costs up faster than revenue."),
        },
        "risks": [
            "Client concentration: the top 5 clients contribute 41% of revenue.",
            "Wage inflation and attrition in the technology talent market.",
            "Currency volatility, since 72% of revenue is billed in US dollars.",
            "Slowdown in discretionary technology spending by banking clients.",
        ],
        "outlook": "Management expects high single-digit revenue growth in FY2025 and aims to restore operating margins through automation.",
    },
}

PL_ROWS = ["revenue", "cost_of_revenue", "employee_expenses", "other_expenses", "depreciation",
           "finance_costs", "profit_before_tax", "tax_expense", "net_profit", "eps"]
BS_ROWS = ["total_assets", "total_equity", "total_liabilities", "total_debt", "cash",
           "current_assets", "current_liabilities"]
CF_ROWS = ["operating_cash_flow", "capex"]
TAX_RATE = 0.25


def compute_year(c: dict, i: int, revenue_delta: float = 0.0) -> dict:
    inp = c["inputs"]
    rev = inp["revenue"][i] + revenue_delta
    cogs = round(inp["revenue"][i] * inp["cogs_pct"][i], 1)  # cost base unchanged by restatement
    pbt = rev - cogs - inp["employee_expenses"][i] - inp["other_expenses"][i] - inp["depreciation"][i] \
        - inp["finance_costs"][i]
    tax = round(pbt * TAX_RATE, 1)
    np_ = round(pbt - tax, 1)
    return {
        "revenue": round(rev, 1), "cost_of_revenue": cogs,
        "employee_expenses": inp["employee_expenses"][i], "other_expenses": inp["other_expenses"][i],
        "depreciation": inp["depreciation"][i], "finance_costs": inp["finance_costs"][i],
        "profit_before_tax": round(pbt, 1), "tax_expense": tax, "net_profit": np_,
        "eps": round(np_ / c["shares_crore"], 2),
        "total_assets": inp["total_assets"][i], "total_equity": inp["total_equity"][i],
        "total_liabilities": round(inp["total_assets"][i] - inp["total_equity"][i], 1),
        "total_debt": inp["total_debt"][i], "cash": inp["cash"][i],
        "current_assets": inp["current_assets"][i], "current_liabilities": inp["current_liabilities"][i],
        "operating_cash_flow": inp["operating_cash_flow"][i], "capex": -inp["capex"][i],
    }


def fmt(value: float, metric: str, unit: str) -> str:
    if metric == "eps":
        return f"{value:,.2f}"
    v = value * 10 if unit == "million" else value  # 1 crore = 10 million
    if v == 0:
        return "—"
    s = f"{abs(v):,.1f}"
    return f"({s})" if v < 0 else s


def table(c: dict, rows: list[str], cur: dict, prev: dict | None, year: int) -> str:
    head = f"| Particulars | FY{year} |" + (f" FY{year - 1} |" if prev else "")
    sep = "|---|---:|" + ("---:|" if prev else "")
    lines = [head, sep]
    for m in rows:
        line = f"| {c['labels'][m]} | {fmt(cur[m], m, c['unit'])} |"
        if prev:
            line += f" {fmt(prev[m], m, c['unit'])} |"
        lines.append(line)
    return "\n".join(lines)


def pct(a: float, b: float) -> float:
    return round((a - b) / abs(b) * 100, 1)


def build_report(ticker: str, c: dict, i: int, years_data: dict) -> str:
    year = YEARS[i]
    cur = years_data[year]
    prev = None
    restated_note = ""
    if i > 0:
        prev = years_data[year - 1]
        rs = c.get("restatement")
        if rs and rs["year"] == year - 1:
            prev = compute_year(c, i - 1, rs["revenue_delta"])
            restated_note = f"\n\n*Note: {rs['note']}*"
    unit_label = "₹ in million" if c["unit"] == "million" else "₹ in crore"
    ebitda = cur["revenue"] - cur["cost_of_revenue"] - cur["employee_expenses"] - cur["other_expenses"]
    ebitda_margin = round(ebitda / cur["revenue"] * 100, 1)
    net_margin = round(cur["net_profit"] / cur["revenue"] * 100, 1)
    claimed_ebitda_margin = 11.2 if (ticker == "AURR" and year == 2024) else ebitda_margin

    def money(v: float) -> str:
        return f"₹{v * 10:,.1f} million" if c["unit"] == "million" else f"₹{v:,.1f} crore"

    if prev:
        rev_line = (f"Revenue grew {pct(cur['revenue'], prev['revenue'])}% to {money(cur['revenue'])} "
                    f"and net profit {'grew' if cur['net_profit'] >= prev['net_profit'] else 'declined'} "
                    f"{abs(pct(cur['net_profit'], prev['net_profit']))}% to {money(cur['net_profit'])}.")
    else:
        rev_line = f"Revenue for the year was {money(cur['revenue'])} and net profit was {money(cur['net_profit'])}."

    return f"""---
company: {ticker}
company_name: {c['name']}
fiscal_year: {year}
sector: {c['sector']}
currency_unit: {c['unit']}
title: {c['name']} Annual Report FY{year}
---
# {c['name']} — Annual Report FY{year}

## Chairman's Message
Dear Shareholders, FY{year} was a year of {'expansion and investment' if i == 2 else 'steady progress'} for {c['name']}.
{rev_line} EBITDA margin stood at {claimed_ebitda_margin}% and net margin was {net_margin}%.

## Business Overview
{c['business']}

## Management Discussion and Analysis
{c['drivers'][year]}
Finance costs for the year were {money(cur['finance_costs'])} and capital expenditure was {money(-cur['capex'])}.

## Statement of Profit and Loss
({unit_label}, except EPS)

{table(c, PL_ROWS, cur, prev, year)}{restated_note}

## Balance Sheet
({unit_label})

{table(c, BS_ROWS, cur, prev, year)}

## Cash Flow Statement
({unit_label})

{table(c, CF_ROWS, cur, prev, year)}

## Risk Factors
{chr(10).join('- ' + r for r in c['risks'])}

## Outlook
{c['outlook']}
"""


def main() -> None:
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    truth_rows, companies, prices = [], [], {}
    for ticker, c in COMPANIES.items():
        data = {YEARS[i]: compute_year(c, i) for i in range(3)}
        for i, year in enumerate(YEARS):
            (OUT / "reports" / f"{ticker}_FY{year}.md").write_text(build_report(ticker, c, i, data),
                                                                    encoding="utf-8", newline=LF)
        # Ground truth = most recent (restated) figures, in ₹ crore, plus as-reported originals.
        rs = c.get("restatement")
        for year in YEARS:
            final = data[year]
            if rs and rs["year"] == year:
                final = compute_year(c, YEARS.index(year), rs["revenue_delta"])
            for m in PL_ROWS + BS_ROWS + CF_ROWS:
                # Convention: capex is stored as a positive amount spent.
                fix = abs if m == "capex" else (lambda v: v)
                truth_rows.append({"company": ticker, "fiscal_year": year, "metric": m, "value": fix(final[m]),
                                   "as_reported": fix(data[year][m]),
                                   "unit": "INR" if m == "eps" else "INR crore"})
        companies.append({"ticker": ticker, "name": c["name"], "sector": c["sector"],
                          "shares_outstanding_crore": c["shares_crore"],
                          "aliases": [c["name"].split()[0], c["name"].replace(" Ltd", "")]})
        prices[ticker] = {f"FY{y}": p for y, p in zip(YEARS, c["price"], strict=True)}
    (OUT / "companies.json").write_text(json.dumps(companies, indent=2, ensure_ascii=False), encoding="utf-8",
                                        newline=LF)
    (OUT / "market_prices.json").write_text(json.dumps({"currency": "INR", "price_at_fiscal_year_end": prices},
                                                       indent=2), encoding="utf-8", newline=LF)
    with (OUT / "ground_truth_facts.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(truth_rows[0]))
        w.writeheader()
        w.writerows(truth_rows)
    known = {"restatements": [{"company": "BGPL", "fiscal_year": 2023, "metric": "revenue",
                               "original": 2610.0, "restated": 2585.0}],
             "narrative_inconsistencies": [{"company": "AURR", "fiscal_year": 2024, "claim": "ebitda_margin",
                                            "claimed": 11.2}]}
    (OUT / "known_issues.json").write_text(json.dumps(known, indent=2), encoding="utf-8", newline=LF)
    print(f"wrote {len(COMPANIES) * len(YEARS)} reports, {len(truth_rows)} ground-truth facts to {OUT}")


if __name__ == "__main__":
    main()
