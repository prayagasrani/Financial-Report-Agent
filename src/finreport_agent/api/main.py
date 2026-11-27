"""FastAPI application — run with ``finreport serve`` and open http://localhost:8000/docs."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from finreport_agent.api.schemas import (
    AskRequest,
    CompareRequest,
    IndexRequest,
    PeerReportRequest,
    SearchRequest,
    WatchRequest,
)
from finreport_agent.extraction.metrics import ALL_METRICS
from finreport_agent.service import AppService


def _clean(obj):
    """Make Pandas/NumPy values JSON-safe (NaN -> None)."""
    import math

    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if hasattr(obj, "item"):
        obj = obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def create_app(service: AppService | None = None) -> FastAPI:
    app = FastAPI(title="Financial Report Intelligence Agent", version="0.1.0",
                  description="Extract, compare and explain annual-report financials with verified numbers.")
    state = {"svc": service}

    def svc() -> AppService:
        if state["svc"] is None:
            state["svc"] = AppService()
        return state["svc"]

    def guard(fn):
        try:
            return _clean(fn())
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    def ticker(company: str) -> str:
        c = company.upper()
        if c not in svc().analytics.store.companies():
            raise KeyError(f"unknown company {company}")
        return c

    @app.get("/health")
    def health():
        return _clean(svc().health())

    @app.post("/index")
    def index(req: IndexRequest | None = None):
        return guard(lambda: svc().build_index(req.data_dir if req else None))

    @app.post("/index/refresh")
    def refresh(req: IndexRequest | None = None):
        return guard(lambda: svc().refresh_index(req.data_dir if req else None))

    @app.post("/ask")
    def ask(req: AskRequest):
        def run():
            r = svc().ask(req.question, req.user_id)
            r.pop("evidence", None)
            return r
        return guard(run)

    @app.get("/companies")
    def companies():
        def run():
            a = svc().analytics
            return [{"ticker": t, "name": a.name(t), "years": a.store.years(t)} for t in a.store.companies()]
        return guard(run)

    @app.get("/metrics")
    def metrics():
        return ALL_METRICS

    @app.get("/facts/{company}")
    def facts(company: str, metric: str | None = None):
        def run():
            df = svc().analytics.store.df
            df = df[df.company == ticker(company)]
            if metric:
                df = df[df.metric == metric]
            return df.to_dict("records")
        return guard(run)

    @app.get("/metric/{company}/{metric}/{year}")
    def metric_value(company: str, metric: str, year: int):
        def run():
            out = svc().analytics.metric(ticker(company), metric, year)
            if out["value"] is None:
                raise KeyError(f"no {metric} for {company} FY{year}")
            return out
        return guard(run)

    @app.post("/compare")
    def compare(req: CompareRequest):
        return guard(lambda: svc().analytics.compare(req.metrics, [c.upper() for c in req.companies]
                                                     if req.companies else None, req.years))

    @app.get("/trends/{company}")
    def trends(company: str, metrics: list[str] = Query(default=["revenue", "net_profit", "net_margin"])):  # noqa: B008
        def run():
            c = ticker(company)
            a = svc().analytics
            return {"trends": [a.trend(c, m) for m in metrics], "flags": a.flags(c)}
        return guard(run)

    @app.get("/quality")
    def quality(company: str | None = None):
        return guard(lambda: svc().analytics.quality_issues(company.upper() if company else None))

    @app.post("/search")
    def search(req: SearchRequest):
        return guard(lambda: svc().search(req.query, req.top_k, req.company, req.mode))

    @app.get("/reports/{company}")
    def company_report(company: str, format: str = "json"):  # noqa: A002
        r = guard(lambda: svc().company_report(ticker(company)))
        if format == "html":
            return HTMLResponse(r["html"])
        r.pop("html", None)
        return r

    @app.post("/reports/peers")
    def peer_report(req: PeerReportRequest):
        def run():
            r = svc().comparison_report(req.companies, req.year)
            r.pop("html", None)
            return r
        return guard(run)

    @app.post("/watchlist")
    def watch(req: WatchRequest):
        def run():
            svc().memory.watch(req.user_id, ticker(req.company))
            return {"watchlist": svc().memory.watchlist(req.user_id)}
        return guard(run)

    @app.get("/watchlist/{user_id}")
    def watchlist(user_id: str):
        def run():
            a = svc().analytics
            out = []
            for c in svc().memory.watchlist(user_id):
                latest = max(a.store.years(c))
                flags = [f for f in a.flags(c) if f["fiscal_year"] == latest and f["severity"] in ("high", "medium")]
                out.append({"company": c, "name": a.name(c), "latest_year": latest,
                            "revenue": a.metric(c, "revenue", latest)["value"],
                            "net_margin": a.metric(c, "net_margin", latest)["value"], "alerts": flags})
            return out
        return guard(run)

    return app


app = create_app()
