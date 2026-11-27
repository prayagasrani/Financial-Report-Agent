from finreport_agent.agent.graph import FinancialAgent
from finreport_agent.agent.tools import ToolExecutor


def _verified(r):
    return r["number_check"]["unsupported"] == [] and r["citation_check"]["unsupported"] == []


def test_numeric_answer(shared_service):
    r = shared_service.ask("What was Aurora's net profit in FY2024?", user_id="t1")
    assert "₹435.8 crore" in r["answer"] and "29.2%" in r["answer"]
    assert "[AURR-FY2024 §Statement of Profit and Loss]" in r["answer"]
    assert _verified(r) and r["number_check"]["checked"] >= 3


def test_million_reporter_is_normalised(shared_service):
    r = shared_service.ask("What was Cobalt's revenue in FY2024?", user_id="t2")
    assert "₹6,750.0 crore" in r["answer"] and _verified(r)


def test_comparison_ranks_companies(shared_service):
    r = shared_service.ask("Which company has the highest net margin?", user_id="t3")
    assert r["parsed"]["intent"] == "comparison"
    assert r["answer"].index("Cobalt Software Systems Ltd (12.22%)") < r["answer"].index("Aurora Retail Ltd (3.97%)")
    assert _verified(r)


def test_trend_and_flags(shared_service):
    r = shared_service.ask("How has Bharat GreenPower's debt changed over the years?", user_id="t4")
    assert "₹12,400.0 crore" in r["answer"] and "Debt-to-equity rose" in r["answer"]
    assert "Employee costs" not in r["answer"]  # only debt-related flags
    assert _verified(r)


def test_mixed_why_question_quotes_mdna(shared_service):
    r = shared_service.ask("Why did Aurora's net profit fall in FY2024?", user_id="t5")
    assert "compressed gross margins" in r["answer"]
    assert "§Management Discussion and Analysis" in r["answer"] and _verified(r)


def test_narrative_risks(shared_service):
    r = shared_service.ask("What are the key risks for Bharat GreenPower?", user_id="t6")
    assert "High leverage" in r["answer"] and "§Risk Factors" in r["answer"]


def test_quality_finds_planted_issues_only(shared_service):
    issues = shared_service.analytics.quality_issues()
    mismatches = [i for i in issues if i["type"] == "narrative_mismatch"]
    assert [(i["company"], i["fiscal_year"], i["metric"]) for i in mismatches] == [("AURR", 2024, "ebitda_margin")]
    assert not [i for i in issues if i["type"] == "identity"]
    assert {i["company"] for i in issues if i["type"] == "restatement"} == {"BGPL"}


def test_follow_up_question_uses_memory(service):
    service.ask("What was Bharat GreenPower's revenue in FY2024?", user_id="u")
    r = service.ask("What is its debt to equity?", user_id="u")
    assert r["parsed"]["companies"] == ["BGPL"] and r["parsed"]["used_memory"]
    assert "2.48x" in r["answer"]


def test_reports_are_fully_verified(shared_service, tmp_path):
    for c in ("AURR", "BGPL", "CSSL"):
        rep = shared_service.company_report(c, save=False)
        assert rep["number_check"]["unsupported"] == [] and rep["number_check"]["checked"] > 50
        assert "## Key risks" in rep["markdown"] and "<table>" in rep["html"]
    assert "11.2%" in shared_service.company_report("AURR", save=False)["markdown"]  # claim check shown
    peers = shared_service.comparison_report(save=False)
    assert peers["number_check"]["unsupported"] == []


class LyingLLM:
    """Scripted LLM that calls a real tool, then states a number that is not in the evidence."""

    def complete(self, *a, **k):
        return "numeric"

    def run_tools(self, system, user, tools, execute, max_iterations=6):
        out = execute("get_metric", {"company": "AURR", "metric": "net_profit", "fiscal_year": 2024})
        ev = [{"tool": "get_metric", "refs": out.refs}]
        return ("Aurora's net profit was ₹512.0 crore in FY2024 [AURR-FY2024 §Statement of Profit and Loss].", ev)


def test_llm_hallucinated_number_triggers_fallback(shared_service):
    svc = shared_service
    ex = ToolExecutor(svc.analytics, svc.retriever())
    agent = FinancialAgent(ex, svc.parser(), llm=LyingLLM(), memory=None)
    r = agent.ask("What was Aurora's net profit in FY2024?")
    assert r["fell_back"] and r["mode"] == "llm+fallback"
    assert "512" not in r["answer"] and "₹435.8 crore" in r["answer"]
    assert _verified(r)
