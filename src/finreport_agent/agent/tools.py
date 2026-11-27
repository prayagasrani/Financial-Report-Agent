"""Agent tools (provider-neutral JSON schemas) and their executor.

Numbers come from the FactStore/Pandas tools, never from the LLM's memory;
text comes from hybrid retrieval. Every tool returns citation refs.
"""

from __future__ import annotations

from finreport_agent.agent.llm import ToolOutcome
from finreport_agent.analytics.engine import FinancialAnalytics
from finreport_agent.extraction.metrics import ALL_METRICS
from finreport_agent.logging import get_logger
from finreport_agent.retrieval.retriever import HybridRetriever

log = get_logger(__name__)

_METRIC_ENUM = sorted(ALL_METRICS)

TOOL_SPECS: dict[str, dict] = {
    "search_reports": {
        "name": "search_reports",
        "description": "Search annual-report text (management commentary, risks, outlook, business). "
                       "Returns sections with refs like 'AURR-FY2024 §Risk Factors'.",
        "input_schema": {"type": "object", "properties": {
            "query": {"type": "string"},
            "company": {"type": "string", "description": "Ticker, e.g. AURR (optional)"},
            "fiscal_year": {"type": "integer", "description": "e.g. 2024 (optional)"}},
            "required": ["query"]},
    },
    "get_metric": {
        "name": "get_metric",
        "description": "Exact value of a reported or derived financial metric for one company and fiscal year "
                       "(INR crore unless stated), with previous-year change, formula and source refs.",
        "input_schema": {"type": "object", "properties": {
            "company": {"type": "string"}, "metric": {"type": "string", "enum": _METRIC_ENUM},
            "fiscal_year": {"type": "integer"}}, "required": ["company", "metric", "fiscal_year"]},
    },
    "compare_companies": {
        "name": "compare_companies",
        "description": "Compare metrics across companies and years; includes a ranking for the latest year.",
        "input_schema": {"type": "object", "properties": {
            "metrics": {"type": "array", "items": {"type": "string", "enum": _METRIC_ENUM}},
            "companies": {"type": "array", "items": {"type": "string"}},
            "years": {"type": "array", "items": {"type": "integer"}}}, "required": ["metrics"]},
    },
    "analyze_trend": {
        "name": "analyze_trend",
        "description": "Multi-year values, YoY change, CAGR and direction of one metric for one company.",
        "input_schema": {"type": "object", "properties": {
            "company": {"type": "string"}, "metric": {"type": "string", "enum": _METRIC_ENUM}},
            "required": ["company", "metric"]},
    },
    "detect_red_flags": {
        "name": "detect_red_flags",
        "description": "Rule-based analyst checklist: margin compression, rising leverage, weak interest cover, "
                       "negative free cash flow, costs outpacing revenue, and positive signals.",
        "input_schema": {"type": "object", "properties": {"company": {"type": "string"}}, "required": ["company"]},
    },
    "data_quality": {
        "name": "data_quality",
        "description": "Restatements, accounting-identity breaks and management claims that don't match the statements.",
        "input_schema": {"type": "object", "properties": {"company": {"type": "string"}}},
    },
    "list_companies": {
        "name": "list_companies",
        "description": "Companies and fiscal years available in the index.",
        "input_schema": {"type": "object", "properties": {}},
    },
}

INTENT_TOOLS = {
    "numeric": ["get_metric", "list_companies", "search_reports"],
    "comparison": ["compare_companies", "get_metric", "list_companies"],
    "trend": ["analyze_trend", "detect_red_flags", "get_metric", "search_reports"],
    "narrative": ["search_reports", "list_companies"],
    "mixed": ["get_metric", "analyze_trend", "search_reports", "detect_red_flags"],
    "report": list(TOOL_SPECS),
    "quality": ["data_quality", "get_metric", "search_reports"],
}


def tools_for_intent(intent: str) -> list[dict]:
    return [TOOL_SPECS[n] for n in INTENT_TOOLS.get(intent, list(TOOL_SPECS))]


class ToolExecutor:
    def __init__(self, analytics: FinancialAnalytics, retriever: HybridRetriever, top_k: int = 5):
        self.analytics = analytics
        self.retriever = retriever
        self.top_k = top_k

    def execute(self, name: str, args: dict) -> ToolOutcome:
        fn = getattr(self, f"_t_{name}", None)
        if fn is None:
            return ToolOutcome(f"unknown tool {name!r}", is_error=True)
        try:
            return fn(**args)
        except TypeError as exc:
            return ToolOutcome(f"bad arguments for {name}: {exc}", is_error=True)
        except Exception as exc:  # noqa: BLE001 - a failing tool must not crash the agent
            log.warning("tool_failed", tool=name, error=str(exc))
            return ToolOutcome(f"{name} failed: {exc}", is_error=True)

    def _company(self, company: str) -> str:
        c = (company or "").strip().upper()
        if c in self.analytics.store.companies():
            return c
        for ticker, name in self.analytics.index.company_names().items():
            if company and company.lower() in name.lower():
                return ticker
        raise ValueError(f"unknown company {company!r}; known: {self.analytics.store.companies()}")

    # ------------------------------------------------------------------ tools
    def _t_search_reports(self, query: str, company: str | None = None, fiscal_year: int | None = None) -> ToolOutcome:
        companies = [self._company(company)] if company else None
        years = [int(fiscal_year)] if fiscal_year else None
        hits = self.retriever.search(query, top_k=self.top_k, companies=companies, years=years, kinds=("text",))
        payload = [{"ref": h.chunk.ref, "section": h.chunk.heading, "text": h.chunk.text} for h in hits]
        return ToolOutcome(payload, refs=list(dict.fromkeys(h.chunk.ref for h in hits)))

    def _t_get_metric(self, company: str, metric: str, fiscal_year: int) -> ToolOutcome:
        if not self.analytics.is_known_metric(metric):
            return ToolOutcome(f"unknown metric {metric!r}", is_error=True)
        out = self.analytics.metric(self._company(company), metric, int(fiscal_year))
        if out["value"] is None:
            return ToolOutcome(f"no {metric} for {company} FY{fiscal_year} in the reports", is_error=True)
        return ToolOutcome(out, refs=out["refs"])

    def _t_compare_companies(self, metrics: list[str], companies: list[str] | None = None,
                             years: list[int] | None = None) -> ToolOutcome:
        comps = [self._company(c) for c in companies] if companies else None
        out = self.analytics.compare(metrics, comps, [int(y) for y in years] if years else None)
        return ToolOutcome(out, refs=out["refs"])

    def _t_analyze_trend(self, company: str, metric: str) -> ToolOutcome:
        out = self.analytics.trend(self._company(company), metric)
        return ToolOutcome(out, refs=out["refs"])

    def _t_detect_red_flags(self, company: str) -> ToolOutcome:
        flags = self.analytics.flags(self._company(company))
        return ToolOutcome({"company": company, "flags": flags}, refs=sorted({r for f in flags for r in f["refs"]}))

    def _t_data_quality(self, company: str | None = None) -> ToolOutcome:
        issues = self.analytics.quality_issues(self._company(company) if company else None)
        refs = sorted({i["ref"] for i in issues})
        return ToolOutcome({"issues": issues}, refs=refs)

    def _t_list_companies(self) -> ToolOutcome:
        names = self.analytics.index.company_names()
        return ToolOutcome({"companies": [{"ticker": t, "name": n, "years": self.analytics.store.years(t)}
                                          for t, n in names.items()]})
