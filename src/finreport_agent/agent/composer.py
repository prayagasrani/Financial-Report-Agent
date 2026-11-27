"""Offline (deterministic) answer composer.

Used when no LLM key is configured, and as the safe fallback when an LLM
answer contains numbers or citations that fail verification. It only writes
numbers that came out of the tools, so its answers verify by construction.
"""

from __future__ import annotations

import math
import re

from finreport_agent.agent.prompts import DISCLAIMER
from finreport_agent.agent.query_parser import ParsedQuery
from finreport_agent.analytics.ratios import FORMULAS
from finreport_agent.extraction.metrics import display, unit_of
from finreport_agent.retrieval.tokenize import content_terms


def fmt(value: float | None, unit: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    if unit == "%":
        return f"{value:.2f}%"
    if unit == "x":
        return f"{value:.2f}x"
    sign = "-" if value < 0 else ""
    if unit == "INR":
        return f"{sign}₹{abs(value):,.2f}"
    return f"{sign}₹{abs(value):,.1f} crore"


def cite(refs: list[str], limit: int = 2) -> str:
    refs = list(dict.fromkeys(refs))[:limit]
    return f" [{'; '.join(refs)}]" if refs else ""


def _change_phrase(m: dict) -> str:
    if "yoy_change_pct" in m:
        ch = m["yoy_change_pct"]
        word = "up" if ch >= 0 else "down"
        return (f" ({word} {abs(ch):.1f}% from {fmt(m['previous_year_value'], m['unit'])} "
                f"in FY{m['fiscal_year'] - 1})")
    if "change_pp" in m:
        ch = m["change_pp"]
        word = "up" if ch >= 0 else "down"
        return f" ({word} {abs(ch):.2f} pp from {fmt(m['previous_year_value'], '%')} in FY{m['fiscal_year'] - 1})"
    return ""


def metric_sentence(m: dict) -> str:
    s = (f"**{m['company_name']}** — {m['metric_name']} in FY{m['fiscal_year']} was "
         f"{fmt(m['value'], m['unit'])}{_change_phrase(m)}.")
    if m.get("formula"):
        s += f" _(Formula: {m['formula']})_"
    return s + cite(m["refs"])


def best_sentences(question: str, text: str, n: int = 2) -> list[str]:
    q = content_terms(question)
    lines = [ln.strip("- ").strip() for ln in re.split(r"(?<=[.!?])\s+|\n", text) if len(ln.strip()) > 25]
    scored = sorted(lines, key=lambda s: -len(q & content_terms(s)))
    return scored[:n]


class OfflineComposer:
    def __init__(self, executor):
        self.ex = executor
        self.a = executor.analytics
        self.payloads: list[object] = []
        self.refs: list[str] = []

    def _call(self, name: str, **args):
        out = self.ex.execute(name, args)
        if not out.is_error:
            self.payloads.append(out.payload)
            self.refs += out.refs
        return out

    # ------------------------------------------------------------------ entry
    def compose(self, pq: ParsedQuery) -> str:
        handler = getattr(self, f"_{pq.intent}", self._narrative)
        body = handler(pq)
        return f"{body}\n\n{DISCLAIMER}"

    # ------------------------------------------------------------------ intents
    def _numeric(self, pq: ParsedQuery) -> str:
        if not pq.companies:
            return ("Which company do you mean? Available: "
                    + ", ".join(f"{n} ({t})" for t, n in self.a.index.company_names().items()) + ".")
        metrics = pq.metrics or ["revenue", "net_profit"]
        lines = []
        for c in pq.companies:
            for m in metrics:
                for y in pq.years:
                    out = self._call("get_metric", company=c, metric=m, fiscal_year=y)
                    lines.append(metric_sentence(out.payload) if not out.is_error else f"- {out.payload}.")
        return "\n".join(f"- {ln}" if not ln.startswith("- ") else ln for ln in lines)

    def _comparison(self, pq: ParsedQuery) -> str:
        metrics = pq.metrics or ["revenue", "net_profit", "net_margin", "roe"]
        years = pq.years
        out = self._call("compare_companies", metrics=metrics, companies=pq.companies, years=years)
        if out.is_error:
            return str(out.payload)
        data = out.payload
        import pandas as pd

        from finreport_agent.analytics.compare import to_markdown  # local: avoid cycle at import time

        parts = [f"Comparison for FY{'/FY'.join(str(y) for y in data['years'])}:", "",
                 to_markdown(pd.DataFrame(data["rows"]), metrics), ""]
        latest = max(data["years"])
        for m, ranking in data["ranking"].items():
            if not ranking:
                continue
            order = ", ".join(f"{self.a.name(r['company'])} ({fmt(r['value'], unit_of(m))})" for r in ranking)
            parts.append(f"- **{display(m)} (FY{latest})**, best to worst: {order}.")
        if data.get("formulas"):
            parts.append("- Formulas: " + "; ".join(f"{display(k)} = {v}" for k, v in data["formulas"].items()) + ".")
        parts.append(f"\nSources{cite(data['refs'], limit=6)}")
        return "\n".join(parts)

    def _trend(self, pq: ParsedQuery) -> str:
        if not pq.companies:
            pq.companies = self.a.store.companies()
        wants_flags = bool(re.search(r"red flag|warning|concern|health|risk", pq.question, re.I))
        metrics = pq.metrics or (["revenue", "net_profit", "net_margin"] if not wants_flags else [])
        parts = []
        for c in pq.companies:
            parts.append(f"**{self.a.name(c)}**")
            for m in metrics:
                t = self._call("analyze_trend", company=c, metric=m).payload
                vals = t.get("values", {})
                if not vals:
                    continue
                series = " → ".join(f"FY{y} {fmt(v, t['unit'])}" for y, v in sorted(vals.items()))
                extra = f"; CAGR {t['cagr_pct']:.2f}%" if t.get("cagr_pct") is not None else ""
                parts.append(f"- {t['metric_name']}: {series} ({t['direction']}{extra}).{cite(t['refs'])}")
            flags = self._call("detect_red_flags", company=c).payload["flags"]
            if metrics and not wants_flags:
                related = set(metrics) | {i for m in metrics for i in FORMULAS.get(m, ("", []))[1]}
                if "total_debt" in related:
                    related |= {"finance_costs", "total_equity"}
                flags = [f for f in flags if related & set(f["metrics"])]
            shown = [f for f in flags if f["severity"] != "low"] or flags
            for f in shown[:6]:
                icon = "✅" if f["severity"] == "positive" else "⚠️"
                parts.append(f"- {icon} FY{f['fiscal_year']}: {f['message']}.{cite(f['refs'], 1)}")
            parts.append("")
        return "\n".join(parts).strip()

    def _narrative(self, pq: ParsedQuery) -> str:
        companies = pq.companies or [None]
        parts = []
        years = pq.years if len(pq.years) == 1 else None
        for c in companies:
            out = self._call("search_reports", query=pq.search_query or pq.question, company=c,
                             fiscal_year=years[0] if years else None)
            hits = out.payload if not out.is_error else []
            if not hits:
                continue
            if c:
                parts.append(f"**{self.a.name(c)}**")
            for h in hits[:2]:
                if "|" in h["text"]:
                    continue
                sents = h["text"].splitlines() if h["text"].lstrip().startswith("- ") else \
                    best_sentences(pq.question, h["text"])
                for s in [x.strip("- ").strip() for x in sents if x.strip()][:4]:
                    parts.append(f"- {s}{cite([h['ref']], 1)}")
        if not parts:
            return "I could not find this in the indexed annual reports."
        return "\n".join(parts)

    def _mixed(self, pq: ParsedQuery) -> str:
        parts = []
        if pq.companies and pq.metrics:
            year = max(pq.years)
            parts.append("**What the numbers show**")
            for c in pq.companies:
                for m in pq.metrics:
                    out = self._call("get_metric", company=c, metric=m, fiscal_year=year)
                    if not out.is_error:
                        parts.append(f"- {metric_sentence(out.payload)}")
                for m in ("revenue_growth", "ebitda_margin", "finance_costs", "employee_expenses"):
                    if m not in pq.metrics:
                        out = self._call("get_metric", company=c, metric=m, fiscal_year=year)
                        if not out.is_error:
                            parts.append(f"- {metric_sentence(out.payload)}")
                flags = [f for f in self._call("detect_red_flags", company=c).payload["flags"]
                         if f["fiscal_year"] == year and f["severity"] != "positive"]
                for f in flags[:3]:
                    parts.append(f"- ⚠️ {f['message']}.{cite(f['refs'], 1)}")
        parts.append("\n**What management says**")
        year = max(pq.years) if pq.years else None
        quoted = False
        for c in pq.companies:
            # The MD&A section is where management explains the drivers behind the numbers.
            ch = self.a.index.section(f"{c}-FY{year}", "Management Discussion and Analysis")
            if ch:
                self.refs.append(ch.ref)
                self.payloads.append(ch.text)
                for s in best_sentences(pq.search_query or pq.question, ch.text, 2):
                    parts.append(f"- {s}{cite([ch.ref], 1)}")
                    quoted = True
        if not quoted:
            parts.append(self._narrative(ParsedQuery(pq.question, "narrative", pq.companies,
                                                     [year] if year else [], pq.metrics,
                                                     search_query=pq.search_query)))
        return "\n".join(parts)

    def _report(self, pq: ParsedQuery) -> str:
        companies = pq.companies or self.a.store.companies()
        pq_trend = ParsedQuery(pq.question, "trend", companies, pq.years, ["revenue", "net_profit", "net_margin"])
        body = self._trend(pq_trend)
        return ("Executive summary (use the Reports tab or `finreport report <TICKER>` for the full "
                f"evidence-backed report):\n\n{body}")

    def _quality(self, pq: ParsedQuery) -> str:
        companies = pq.companies or [None]
        parts = []
        for c in companies:
            issues = self._call("data_quality", company=c).payload["issues"]
            for i in issues:
                parts.append(f"- **{i['type'].replace('_', ' ').title()}** ({i['company']} FY{i['fiscal_year']}): "
                             f"{i['message']}.{cite([i['ref']], 1)}")
        return "\n".join(parts) if parts else "No restatements, identity breaks or narrative mismatches were found."
