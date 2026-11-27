import pandas as pd
import pytest

from finreport_agent.extraction.extractor import extract_all, to_crore
from finreport_agent.extraction.fact_store import FactStore
from finreport_agent.extraction.metrics import canonical_metric, metrics_in_question
from finreport_agent.ingestion.loader import detect_unit, load_reports
from finreport_agent.models import Fact
from finreport_agent.parsing.chunker import chunk_report
from finreport_agent.parsing.tables import parse_markdown_tables, parse_number, parse_text_tables, parse_year


@pytest.mark.parametrize("raw,value", [
    ("1,234.5", 1234.5), ("(2,300.0)", -2300.0), ("—", 0.0), ("-", 0.0), ("nil", 0.0),
    ("₹ 45.20", 45.2), ("-12", -12.0), ("12%", 12.0), ("abc", None),
])
def test_parse_number(raw, value):
    assert parse_number(raw) == value


def test_parse_year():
    assert parse_year("FY2024") == 2024
    assert parse_year("2023-24") == 2024
    assert parse_year("Particulars") is None


def test_markdown_table_with_unit_and_note():
    md = """## Statement of Profit and Loss
(₹ in million, except EPS)

| Particulars | FY2024 | FY2023 |
|---|---:|---:|
| Revenue | 67,500.0 | 60,300.0 |
| Purchase of property | (2,300.0) | — |

*Note: FY2023 figures restated.*
"""
    [t] = parse_markdown_tables(md)
    assert t.section == "Statement of Profit and Loss" and t.unit == "million" and t.years == [2024, 2023]
    assert t.rows[1] == ("Purchase of property", [-2300.0, 0.0])
    assert "restated" in t.note


def test_text_table_for_pdf_like_input():
    text = """## Page 4
Statement of Profit and Loss (Rs in crore)
Particulars FY2024 FY2023
Revenue from operations 10,980.0 9,720.0
Finance costs 95.0 72.0
"""
    [t] = parse_text_tables(text)
    assert t.years == [2024, 2023] and t.unit == "crore"
    assert t.rows[0] == ("Revenue from operations", [10980.0, 9720.0])


@pytest.mark.parametrize("label,metric", [
    ("Revenue from operations", "revenue"), ("Income from sale of power", "revenue"), ("Revenue", "revenue"),
    ("Generation and O&M expenses", "cost_of_revenue"), ("Staff costs", "employee_expenses"),
    ("Interest expense", "finance_costs"), ("Profit before tax", "profit_before_tax"),
    ("Profit after tax", "net_profit"), ("Profit for the year", "net_profit"), ("Basic EPS (₹)", "eps"),
    ("Total shareholders' equity", "total_equity"), ("Cash and bank balances", "cash"),
    ("Capital expenditure on power projects", "capex"), ("Goodwill", None),
])
def test_label_mapping(label, metric):
    assert canonical_metric(label) == metric


def test_question_metrics_specific_beats_generic():
    assert metrics_in_question("What is the net profit margin?") == ["net_margin"]
    assert metrics_in_question("revenue and employee expenses") == ["revenue", "employee_expenses"]
    assert metrics_in_question("Show the debt to equity and PAT") == ["debt_to_equity", "net_profit"]


def test_units():
    assert to_crore(67500.0, "million") == 6750.0
    assert to_crore(250.0, "lakh") == 2.5
    assert detect_unit("(₹ in million)") == "million"


def test_load_and_extract_matches_ground_truth(sample_dir):
    docs = load_reports(sample_dir)
    assert len(docs) == 9 and {d.company for d in docs} == {"AURR", "BGPL", "CSSL"}
    result = extract_all(docs)
    assert result.unmapped_labels == []
    store = FactStore.from_facts(result.facts)
    gt = pd.read_csv(sample_dir / "ground_truth_facts.csv")
    merged = gt.merge(store.df, on=["company", "fiscal_year", "metric"], suffixes=("_gt", ""))
    assert len(merged) == len(gt)
    assert ((merged.value - merged.value_gt).abs() <= 0.011).all()


def test_restatement_policy_latest_report_wins(sample_dir):
    store = FactStore.from_facts(extract_all(load_reports(sample_dir)).facts)
    assert store.get("BGPL", "revenue", 2023)["value"] == 2585.0
    assert store.get("BGPL", "revenue", 2023)["ref"] == "BGPL-FY2024 §Statement of Profit and Loss"
    restated = {r["metric"] for r in store.restatements}
    assert "revenue" in restated and all(r["company"] == "BGPL" for r in store.restatements)


def test_fact_store_roundtrip(tmp_path):
    facts = [Fact("X", 2024, "revenue", 10.0, "INR crore", "income_statement", "X-FY2024", "P&L", "Revenue", 2024)]
    store = FactStore.from_facts(facts)
    store.save(tmp_path)
    loaded = FactStore.load(tmp_path)
    assert loaded.get("X", "revenue", 2024)["value"] == 10.0 and loaded.restatements == []


def test_chunker_keeps_tables_whole(sample_dir):
    doc = load_reports(sample_dir)[0]
    chunks = chunk_report(doc)
    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) == 3 and all("|---" in c.text for c in tables)
    assert chunks[0].ref.startswith(doc.doc_id + " §")
