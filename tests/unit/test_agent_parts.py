import pytest

from finreport_agent.agent.composer import fmt
from finreport_agent.agent.query_parser import QueryParser, find_years
from finreport_agent.agent.verification import (
    extract_citations,
    extract_numbers,
    verify_citations,
    verify_numbers,
)

COMPANIES = {"AURR": {"name": "Aurora Retail Ltd", "aliases": ["Aurora"]},
             "BGPL": {"name": "Bharat GreenPower Ltd", "aliases": ["Bharat", "Bharat GreenPower"]},
             "CSSL": {"name": "Cobalt Software Systems Ltd", "aliases": ["Cobalt"]}}


@pytest.fixture
def parser():
    return QueryParser(COMPANIES, [2022, 2023, 2024])


def test_find_years():
    assert find_years("FY2024 vs FY23 and 2022-23") == [2023, 2024]


@pytest.mark.parametrize("q,intent", [
    ("What was Aurora's net profit in FY2024?", "numeric"),
    ("Compare net margin of Aurora and Cobalt", "comparison"),
    ("Which company has the highest ROE?", "comparison"),
    ("How has Bharat's debt changed over the years?", "trend"),
    ("Any red flags for Cobalt?", "trend"),
    ("What are the key risks for Aurora?", "narrative"),
    ("Why did Aurora's profit fall?", "mixed"),
    ("Generate a report on Cobalt", "report"),
    ("Were any figures restated?", "quality"),
])
def test_intents(parser, q, intent):
    assert parser.parse(q).intent == intent


def test_defaults_and_entities(parser):
    p = parser.parse("What was Aurora's revenue?")
    assert p.companies == ["AURR"] and p.years == [2024] and p.metrics == ["revenue"]
    assert "Aurora" not in p.search_query
    assert parser.parse("Which company has the highest ROE?").companies == ["AURR", "BGPL", "CSSL"]
    assert parser.parse("Bharat GreenPower revenue trend").years == [2022, 2023, 2024]
    assert parser.parse("Why did Aurora's profit fall?").years == [2023, 2024]


def test_follow_up_uses_memory(parser):
    p = parser.parse("What about its debt?", last_companies=["BGPL"])
    assert p.companies == ["BGPL"] and p.used_memory
    assert parser.parse("What about debt?", last_companies=["BGPL"]).companies == []


def test_number_extraction_skips_years_lists_and_citations():
    text = "1. Revenue in FY2024 was ₹10,980.0 crore (up 13.0%) [AURR-FY2024 §Statement of Profit and Loss] in 2024."
    nums = [n["value"] for n in extract_numbers(text)]
    assert nums == [10980.0, 13.0]


def test_number_verification():
    payload = [{"value": 6750.0, "growth": -29.17, "margin": 8.8}]
    ok = verify_numbers("Revenue ₹67,500 million; profit fell 29.2%; margin 8.80%", payload)
    assert ok["unsupported"] == [] and ok["checked"] == 3
    bad = verify_numbers("Revenue was ₹7,200.0 crore", payload)
    assert bad["unsupported"] == ["₹7,200.0 crore"]


def test_citations():
    cites = extract_citations("x [AURR-FY2024 §Risk Factors; BGPL-FY2023] y [Market: AURR FY2024] [random note]")
    assert [c.kind for c in cites] == ["section", "report", "market"]
    v = verify_citations(cites, ["AURR-FY2024 §Risk Factors", "BGPL-FY2023 §Balance Sheet"])
    assert v["unsupported"] == ["Market: AURR FY2024"]


def test_fmt():
    assert fmt(-20.0, "INR crore") == "-₹20.0 crore"
    assert fmt(8.8, "%") == "8.80%" and fmt(1.2, "x") == "1.20x" and fmt(None, "%") == "n/a"
