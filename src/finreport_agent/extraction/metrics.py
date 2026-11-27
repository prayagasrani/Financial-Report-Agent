"""The metric dictionary: one canonical name per financial concept.

Annual reports use many labels for the same line item. ``LABEL_PATTERNS``
maps report row labels to canonical metrics (most specific pattern first);
``QUESTION_SYNONYMS`` maps the words people use in questions ("sales",
"PAT", "bottom line") to the same canonical names.
"""

from __future__ import annotations

import re

# canonical metric -> (statement, display name)
REPORTED: dict[str, tuple[str, str]] = {
    "revenue": ("income_statement", "Revenue"),
    "cost_of_revenue": ("income_statement", "Cost of revenue"),
    "employee_expenses": ("income_statement", "Employee expenses"),
    "other_expenses": ("income_statement", "Other expenses"),
    "depreciation": ("income_statement", "Depreciation & amortisation"),
    "finance_costs": ("income_statement", "Finance costs"),
    "profit_before_tax": ("income_statement", "Profit before tax"),
    "tax_expense": ("income_statement", "Tax expense"),
    "net_profit": ("income_statement", "Net profit"),
    "eps": ("income_statement", "Basic EPS (₹)"),
    "total_assets": ("balance_sheet", "Total assets"),
    "total_equity": ("balance_sheet", "Total equity"),
    "total_liabilities": ("balance_sheet", "Total liabilities"),
    "total_debt": ("balance_sheet", "Total debt"),
    "cash": ("balance_sheet", "Cash & equivalents"),
    "current_assets": ("balance_sheet", "Current assets"),
    "current_liabilities": ("balance_sheet", "Current liabilities"),
    "operating_cash_flow": ("cash_flow", "Operating cash flow"),
    "capex": ("cash_flow", "Capital expenditure"),
}

# derived metric -> (display name, unit, higher_is_better)
DERIVED: dict[str, tuple[str, str, bool]] = {
    "gross_profit": ("Gross profit", "INR crore", True),
    "ebitda": ("EBITDA", "INR crore", True),
    "ebit": ("EBIT", "INR crore", True),
    "total_expenses": ("Total expenses", "INR crore", False),
    "free_cash_flow": ("Free cash flow", "INR crore", True),
    "gross_margin": ("Gross margin %", "%", True),
    "ebitda_margin": ("EBITDA margin %", "%", True),
    "operating_margin": ("Operating (EBIT) margin %", "%", True),
    "net_margin": ("Net margin %", "%", True),
    "employee_cost_ratio": ("Employee cost % of revenue", "%", False),
    "roe": ("Return on equity %", "%", True),
    "debt_to_equity": ("Debt to equity (x)", "x", False),
    "current_ratio": ("Current ratio (x)", "x", True),
    "interest_coverage": ("Interest coverage (x)", "x", True),
    "revenue_growth": ("Revenue growth YoY %", "%", True),
    "net_profit_growth": ("Net profit growth YoY %", "%", True),
    "eps_growth": ("EPS growth YoY %", "%", True),
    "pe_ratio": ("P/E ratio (x)", "x", False),
    "market_cap": ("Market capitalisation", "INR crore", True),
}

ALL_METRICS = {**{k: v[1] for k, v in REPORTED.items()}, **{k: v[0] for k, v in DERIVED.items()}}

# Ordered: specific patterns before generic ones ("profit before tax" before "profit").
LABEL_PATTERNS: list[tuple[str, str]] = [
    (r"profit before tax|pbt", "profit_before_tax"),
    (r"(total )?tax expense|income tax expense|provision for tax", "tax_expense"),
    (r"basic eps|earnings per share|eps", "eps"),
    (r"profit (for the year|after tax)|net profit|pat\b|net income", "net_profit"),
    (r"revenue from operations|income from sale of|^revenue$|^total revenue|^net sales|^sales$|turnover", "revenue"),
    (r"cost of (goods sold|materials|sales|services|revenue)|generation and o&m|cost of operations", "cost_of_revenue"),
    (r"employee benefit|staff cost|personnel", "employee_expenses"),
    (r"depreciation", "depreciation"),
    (r"finance cost|interest expense|borrowing cost", "finance_costs"),
    (r"^other (operating )?expenses", "other_expenses"),
    (r"^total assets", "total_assets"),
    (r"total (shareholders'? )?equity|net worth", "total_equity"),
    (r"^total liabilities", "total_liabilities"),
    (r"borrowings|total debt", "total_debt"),
    (r"cash and (cash equivalents|bank)", "cash"),
    (r"total current assets", "current_assets"),
    (r"total current liabilities", "current_liabilities"),
    (r"net cash (from|generated from|provided by) operating", "operating_cash_flow"),
    (r"purchase of property|capital expenditure|capex|additions to (fixed|property)", "capex"),
]
_COMPILED = [(re.compile(p, re.I), m) for p, m in LABEL_PATTERNS]


def canonical_metric(label: str) -> str | None:
    label = re.sub(r"\s+", " ", label.strip())
    for pattern, metric in _COMPILED:
        if pattern.search(label):
            return metric
    return None


QUESTION_SYNONYMS: list[tuple[str, str]] = [
    (r"ebitda margin", "ebitda_margin"), (r"operating margin|ebit margin", "operating_margin"),
    (r"net (profit )?margin|profit margin", "net_margin"), (r"gross margin", "gross_margin"),
    (r"employee cost (ratio|%|as a)|staff cost ratio", "employee_cost_ratio"),
    (r"return on equity|\broe\b", "roe"), (r"debt[- ]to[- ]equity|leverage|gearing", "debt_to_equity"),
    (r"current ratio|liquidity", "current_ratio"), (r"interest coverage", "interest_coverage"),
    (r"free cash flow|\bfcf\b", "free_cash_flow"), (r"\bp/?e\b|price[- ]to[- ]earnings", "pe_ratio"),
    (r"market cap", "market_cap"), (r"eps growth", "eps_growth"),
    (r"revenue growth|sales growth|top[- ]line growth", "revenue_growth"),
    (r"(net )?profit growth|earnings growth|pat growth", "net_profit_growth"),
    (r"\bebitda\b", "ebitda"), (r"\bebit\b|operating profit", "ebit"), (r"gross profit", "gross_profit"),
    (r"profit before tax|\bpbt\b", "profit_before_tax"),
    (r"net profit|\bpat\b|bottom[- ]line|net income|\bprofits?\b|\bearnings\b", "net_profit"),
    (r"\beps\b|earnings per share", "eps"),
    (r"revenue|\bsales\b|turnover|top[- ]line|\bincome from", "revenue"),
    (r"cost of (goods|revenue|sales|services)|\bcogs\b", "cost_of_revenue"),
    (r"employee (costs?|expenses?|benefits?)|employee|staff costs?|salar(y|ies)|wages?", "employee_expenses"),
    (r"interest (expense|cost)s?|finance costs?", "finance_costs"), (r"depreciation", "depreciation"),
    (r"\btax\b", "tax_expense"), (r"total assets", "total_assets"),
    (r"\bequity\b|net worth", "total_equity"), (r"\bdebt\b|borrowing", "total_debt"),
    (r"operating cash flow|cash from operations|\bcfo\b", "operating_cash_flow"), (r"\bcash\b(?! flow)", "cash"),
    (r"\bcapex\b|capital expenditure", "capex"),
    (r"total expenses|\bexpenses\b|\bcosts\b|spending", "total_expenses"),
]
_Q_COMPILED = [(re.compile(p, re.I), m) for p, m in QUESTION_SYNONYMS]


def metrics_in_question(question: str) -> list[str]:
    """Canonical metrics mentioned in a question, in order of first mention; specific beats generic."""
    found: list[tuple[int, str]] = []
    taken: list[tuple[int, int]] = []
    for pattern, metric in _Q_COMPILED:
        for m in pattern.finditer(question):
            span = m.span()
            if any(s <= span[0] < e or s < span[1] <= e for s, e in taken):
                continue  # already covered by a more specific match ("net profit margin")
            taken.append(span)
            found.append((span[0], metric))
    out: list[str] = []
    for _, metric in sorted(found):
        if metric not in out:
            out.append(metric)
    return out


def display(metric: str) -> str:
    return ALL_METRICS.get(metric, metric.replace("_", " ").title())


def unit_of(metric: str) -> str:
    if metric in DERIVED:
        return DERIVED[metric][1]
    return "INR" if metric == "eps" else "INR crore"
