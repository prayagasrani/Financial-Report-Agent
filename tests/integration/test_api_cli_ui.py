from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from finreport_agent import cli
from finreport_agent.api.main import create_app


@pytest.fixture
def client(shared_service):
    return TestClient(create_app(shared_service))


def test_api_core(client):
    assert client.get("/health").json()["index"]["facts"] == 171
    assert [c["ticker"] for c in client.get("/companies").json()] == ["AURR", "BGPL", "CSSL"]
    r = client.post("/ask", json={"question": "What was Aurora's revenue in FY2023?"}).json()
    assert "₹9,720.0 crore" in r["answer"] and r["number_check"]["unsupported"] == []
    m = client.get("/metric/bgpl/debt_to_equity/2024").json()
    assert m["value"] == 2.48 and m["formula"] == "total_debt / total_equity"
    assert client.get("/metric/AURR/revenue/1999").status_code == 404
    assert client.get("/metric/NOPE/revenue/2024").status_code == 404


def test_api_analysis_endpoints(client):
    cmp = client.post("/compare", json={"metrics": ["roe"], "years": [2024]}).json()
    assert cmp["ranking"]["roe"][0]["company"] == "CSSL"
    t = client.get("/trends/AURR").json()
    assert t["trends"][0]["direction"] == "rising" and t["flags"]
    assert any(i["type"] == "restatement" for i in client.get("/quality").json())
    assert len(client.get("/facts/CSSL", params={"metric": "revenue"}).json()) == 3
    assert client.post("/search", json={"query": "interest rate risk", "company": "BGPL"}).json()[0]["ref"]
    html = client.get("/reports/CSSL", params={"format": "html"})
    assert html.status_code == 200 and "<table>" in html.text
    assert client.post("/reports/peers", json={}).json()["number_check"]["unsupported"] == []


def test_api_watchlist(client):
    assert client.post("/watchlist", json={"user_id": "w", "company": "bgpl"}).json()["watchlist"] == ["BGPL"]
    items = client.get("/watchlist/w").json()
    assert items[0]["alerts"] and items[0]["net_margin"] == 7.9


def test_cli(env_settings, capsys):
    assert cli.main(["index"]) == 0
    assert '"facts": 171' in capsys.readouterr().out
    assert cli.main(["ask", "What was Aurora's net profit in FY2024?"]) == 0
    out = capsys.readouterr().out
    assert "₹435.8 crore" in out and "Verified: 3/3 numbers" in out
    assert cli.main(["compare", "net_margin", "--year", "2024"]) == 0
    capsys.readouterr()
    assert cli.main(["trends", "BGPL"]) == 0
    assert "Debt-to-equity rose" in capsys.readouterr().out
    assert cli.main(["quality"]) == 0
    out = capsys.readouterr().out
    assert "[restatement] BGPL FY2023" in out and "[narrative_mismatch] AURR FY2024" in out
    assert cli.main(["report", "AURR"]) == 0
    assert (Path(env_settings) / "out" / "AURR_report.html").exists()
    assert cli.main(["report", "--peers"]) == 0
    assert cli.main(["facts", "CSSL", "--metric", "revenue"]) == 0
    assert cli.main(["search", "wage inflation", "--company", "CSSL"]) == 0
    assert cli.main(["refresh"]) == 0


def test_cli_without_index(env_settings, capsys):
    assert cli.main(["ask", "revenue?"]) == 1
    assert "finreport index" in capsys.readouterr().err


def test_streamlit_ui(env_settings):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = Path(__file__).resolve().parents[2] / "src" / "finreport_agent" / "ui" / "streamlit_app.py"
    at = AppTest.from_file(str(app), default_timeout=90)
    at.run()
    assert not at.exception
    next(b for b in at.button if b.label == "Ask").click().run()
    assert not at.exception
    assert any("435.8" in m.value for m in at.markdown)
