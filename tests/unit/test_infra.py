import json
import shutil

import httpx
import numpy as np

from finreport_agent.agent.llm import ChatLLM, ToolOutcome
from finreport_agent.indexing.indexer import ReportIndex
from finreport_agent.ingestion.loader import load_reports
from finreport_agent.market.client import AlphaVantageClient, MockMarketClient
from finreport_agent.memory.store import MemoryStore
from finreport_agent.retrieval.embeddings import HashingEmbedder
from finreport_agent.retrieval.fusion import reciprocal_rank_fusion


class CountingEmbedder(HashingEmbedder):
    def __init__(self):
        super().__init__(128)
        self.calls = 0

    def embed(self, texts):
        self.calls += len(texts)
        return super().embed(texts)


def test_rrf():
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60))
    assert fused["b"] > fused["a"] > 0


def test_index_save_load_and_filters(tmp_path, sample_dir):
    idx = ReportIndex.build(load_reports(sample_dir), HashingEmbedder(128))
    idx.save(tmp_path)
    loaded = ReportIndex.load(tmp_path, HashingEmbedder(128))
    assert loaded.stats["facts"] == 171 and loaded.stats["restatements"] == 5
    hits = loaded.retriever().search("risks competition", top_k=3, companies=["AURR"], years=[2024])
    assert hits and all(h.chunk.company == "AURR" and h.chunk.fiscal_year == 2024 for h in hits)
    try:
        ReportIndex.load(tmp_path, HashingEmbedder(64))
        raise AssertionError("dimension mismatch should fail")
    except ValueError:
        pass


def test_incremental_refresh_only_reembeds_changed(tmp_path, sample_dir):
    data = tmp_path / "data"
    shutil.copytree(sample_dir, data)
    emb = CountingEmbedder()
    idx = ReportIndex.build(load_reports(data), emb)
    emb.calls = 0
    p = data / "reports" / "CSSL_FY2024.md"
    p.write_text(p.read_text(encoding="utf-8").replace("automation.", "automation and AI tooling."), encoding="utf-8")
    rep = idx.refresh(load_reports(data))
    assert rep.changed == ["CSSL-FY2024"] and rep.added == [] and emb.calls == rep.embedded_chunks
    assert 0 < rep.embedded_chunks < rep.reused_chunks
    assert len(idx.facts) == 171


def test_market_clients(sample_dir):
    m = MockMarketClient(sample_dir)
    assert m.year_end_prices("AURR")[2024] == 455.0 and m.latest_price("AURR") == 455.0
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json={"Global Quote": {"05. price": "123.4"}}))
    av = AlphaVantageClient("k", fallback=m, client=httpx.Client(base_url="https://x", transport=transport))
    assert av.latest_price("IBM") == 123.4
    broken = AlphaVantageClient("k", fallback=m, client=httpx.Client(
        base_url="https://x", transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    assert broken.latest_price("AURR") == 455.0  # falls back


def test_memory():
    mem = MemoryStore("sqlite://")
    mem.record(user_id="u", question="q", answer="a", intent="numeric", companies=["AURR"], metrics=["revenue"],
               years=[2024], citation_support=1.0, number_support=0.5)
    mem.record(user_id="u", question="q2", answer="a", intent="narrative", companies=[], metrics=[], years=[],
               citation_support=1.0, number_support=1.0)
    assert mem.last_companies("u") == ["AURR"]
    mem.watch("u", "AURR")
    mem.watch("u", "AURR")
    assert mem.watchlist("u") == ["AURR"]
    mem.unwatch("u", "AURR")
    assert mem.watchlist("u") == []
    assert mem.stats()["avg_number_support"] == 0.75


def test_llm_tool_loop():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, json={"choices": [{"message": {"content": None, "tool_calls": [
                {"id": "1", "function": {"name": "get_metric", "arguments": json.dumps(
                    {"company": "AURR", "metric": "revenue", "fiscal_year": 2024})}}]}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "Revenue was ₹10,980.0 crore."}}]})

    llm = ChatLLM("k", "https://x", "m", client=httpx.Client(base_url="https://x",
                                                            transport=httpx.MockTransport(handler)))
    answer, ev = llm.run_tools("s", "u", [{"name": "get_metric", "input_schema": {}}],
                               lambda n, a: ToolOutcome({"value": 10980.0}, refs=["AURR-FY2024 §P&L"]))
    assert "10,980" in answer and ev[0]["refs"] == ["AURR-FY2024 §P&L"]


def test_hashing_embedder_normalised():
    v = HashingEmbedder(64).embed(["net profit margin"])[0]
    assert abs(np.linalg.norm(v) - 1) < 1e-5
