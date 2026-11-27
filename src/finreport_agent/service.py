"""Application service: wires settings, index, analytics, market data, memory, LLM and agent.

Shared by the CLI, FastAPI app, Streamlit UI and the evaluation runner.
"""

from __future__ import annotations

from pathlib import Path

from finreport_agent.agent.graph import FinancialAgent
from finreport_agent.agent.llm import build_llm
from finreport_agent.agent.query_parser import QueryParser
from finreport_agent.agent.tools import ToolExecutor
from finreport_agent.analytics.engine import FinancialAnalytics
from finreport_agent.config import Settings, get_settings
from finreport_agent.indexing.indexer import ReportIndex
from finreport_agent.ingestion.loader import load_companies, load_reports
from finreport_agent.logging import configure_logging, get_logger
from finreport_agent.market.client import build_market
from finreport_agent.memory.store import MemoryStore
from finreport_agent.reports.generator import ReportGenerator
from finreport_agent.retrieval.embeddings import build_embedder
from finreport_agent.retrieval.reranker import build_reranker

log = get_logger(__name__)


class AppService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        configure_logging(self.settings.log_level)
        self.embedder = build_embedder(self.settings.embedding_provider, self.settings.embedding_model,
                                       self.settings.embedding_dim)
        self.llm = build_llm(self.settings)
        self.market = build_market(self.settings)
        self.memory = MemoryStore(self.settings.database_url)
        self.companies_meta = load_companies(Path(self.settings.data_dir))
        self.index: ReportIndex | None = None
        self._analytics: FinancialAnalytics | None = None
        self._agent: FinancialAgent | None = None
        if ReportIndex.exists(self.settings.index_dir):
            try:
                self.index = ReportIndex.load(self.settings.index_dir, self.embedder)
            except Exception as exc:  # noqa: BLE001 - stale index: user must rebuild
                log.warning("index_load_failed", error=str(exc))

    # ------------------------------------------------------------------ indexing
    def build_index(self, data_dir: str | Path | None = None) -> dict:
        docs = load_reports(data_dir or self.settings.data_dir)
        self.index = ReportIndex.build(docs, self.embedder)
        self.index.save(self.settings.index_dir)
        self._reset()
        return self.index.stats

    def refresh_index(self, data_dir: str | Path | None = None) -> dict:
        if self.index is None:
            return {"rebuilt": True, **self.build_index(data_dir)}
        report = self.index.refresh(load_reports(data_dir or self.settings.data_dir))
        self.index.save(self.settings.index_dir)
        self._reset()
        return report.as_dict()

    def _reset(self) -> None:
        self._analytics = None
        self._agent = None

    def require_index(self) -> ReportIndex:
        if self.index is None:
            raise RuntimeError("No index found. Run `finreport index` (or POST /index) first.")
        return self.index

    # ------------------------------------------------------------------ components
    @property
    def analytics(self) -> FinancialAnalytics:
        if self._analytics is None:
            self._analytics = FinancialAnalytics(self.require_index(), self.market, self.companies_meta)
        return self._analytics

    def retriever(self, use_reranker: bool = True):
        reranker = build_reranker(self.settings.reranker, self.llm) if use_reranker else None
        return self.require_index().retriever(self.settings.rrf_k, reranker)

    def parser(self) -> QueryParser:
        idx = self.require_index()
        companies = {t: {"name": n, "aliases": self.companies_meta.get(t, {}).get("aliases", [])}
                     for t, n in idx.company_names().items()}
        return QueryParser(companies, idx.facts.years(), self.llm)

    @property
    def agent(self) -> FinancialAgent:
        if self._agent is None:
            executor = ToolExecutor(self.analytics, self.retriever(), top_k=self.settings.retrieval_top_k)
            self._agent = FinancialAgent(executor, self.parser(), self.llm, self.memory, self.settings.number_tolerance)
        return self._agent

    # ------------------------------------------------------------------ use cases
    def ask(self, question: str, user_id: str = "default") -> dict:
        return self.agent.ask(question, user_id)

    def company_report(self, company: str, save: bool = True) -> dict:
        gen = ReportGenerator(self.analytics, self.settings.reports_out_dir if save else None)
        return gen.company_report(company.upper())

    def comparison_report(self, companies: list[str] | None = None, year: int | None = None,
                          save: bool = True) -> dict:
        gen = ReportGenerator(self.analytics, self.settings.reports_out_dir if save else None)
        return gen.comparison_report([c.upper() for c in companies] if companies else None, year)

    def search(self, query: str, top_k: int = 5, company: str | None = None, mode: str = "hybrid_rrf") -> list[dict]:
        hits = self.retriever().search(query, top_k=top_k, mode=mode,
                                       companies=[company.upper()] if company else None)
        return [{"ref": h.chunk.ref, "kind": h.chunk.kind, "text": h.chunk.text, "score": round(h.score, 4)}
                for h in hits]

    def health(self) -> dict:
        return {"status": "ok", "index": self.index.stats if self.index else None,
                "llm": {"enabled": self.llm is not None, "model": self.settings.llm_model if self.llm else None},
                "market": self.market.name, "memory": self.memory.stats()}
