"""Evidence-backed company and peer-comparison reports (Markdown + HTML).

Every number in a report comes from FinancialAnalytics (which carries source
refs), and the finished report is run through the same number verifier as
chat answers, so the footer states how many figures were checked.
"""

from __future__ import annotations

import base64
import html
import io
import re
from datetime import date
from pathlib import Path

import pandas as pd

from finreport_agent.agent.composer import best_sentences, cite, fmt
from finreport_agent.agent.prompts import DISCLAIMER
from finreport_agent.agent.verification import verify_numbers
from finreport_agent.analytics.engine import FinancialAnalytics
from finreport_agent.extraction.metrics import display, unit_of

KPIS = ["revenue", "ebitda", "net_profit", "eps", "ebitda_margin", "net_margin", "roe", "debt_to_equity",
        "current_ratio", "interest_coverage", "operating_cash_flow", "free_cash_flow", "pe_ratio"]


class ReportGenerator:
    def __init__(self, analytics: FinancialAnalytics, out_dir: str | Path | None = None):
        self.a = analytics
        self.out_dir = Path(out_dir) if out_dir else None

    # ------------------------------------------------------------------ helpers
    def _section_text(self, company: str, year: int, heading: str) -> tuple[str, str]:
        doc_id = f"{company}-FY{year}"
        ch = self.a.index.section(doc_id, heading)
        return (ch.text, ch.ref) if ch else ("", "")

    def _kpi_table(self, company: str, years: list[int]) -> tuple[str, list]:
        t = self.a.table(company)
        rows, payload = ["| Metric | " + " | ".join(f"FY{y}" for y in years) + " |",
                         "|---|" + "---:|" * len(years)], []
        for m in KPIS:
            if m not in t.columns:
                continue
            vals = [t.at[y, m] if y in t.index else None for y in years]
            vals = [None if v is None or pd.isna(v) else float(v) for v in vals]
            if all(v is None for v in vals):
                continue
            payload.append(vals)
            rows.append(f"| {display(m)} | " + " | ".join(fmt(v, unit_of(m)) for v in vals) + " |")
        return "\n".join(rows), payload

    def _chart(self, company: str) -> str | None:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return None
        t = self.a.table(company)
        if t.empty:
            return None
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.2))
        years = [f"FY{y}" for y in t.index]
        ax1.bar(years, t["revenue"], label="Revenue", color="#4C78A8")
        ax1.bar(years, t["net_profit"], label="Net profit", color="#F58518")
        ax1.set_title("₹ crore")
        ax1.legend(fontsize=8)
        for m, c in (("ebitda_margin", "#54A24B"), ("net_margin", "#E45756")):
            ax2.plot(years, t[m], marker="o", label=display(m), color=c)
        ax2.set_title("Margins (%)")
        ax2.legend(fontsize=8)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110)
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode()

    # ------------------------------------------------------------------ company report
    def company_report(self, company: str) -> dict:
        a = self.a
        years = a.store.years(company)
        if not years:
            raise KeyError(f"no data for {company}")
        latest = years[-1]
        payloads: list = []
        name = a.name(company)

        def m(metric, y=latest):
            out = a.metric(company, metric, y)
            payloads.append(out)
            return out

        rev, np_, nm, em = m("revenue"), m("net_profit"), m("net_margin"), m("ebitda_margin")
        flags = a.flags(company)
        payloads.append(flags)
        issues = a.quality_issues(company)
        payloads.append(issues)
        rev_tr, np_tr = a.trend(company, "revenue"), a.trend(company, "net_profit")
        payloads += [rev_tr, np_tr]

        def change(x):
            if "yoy_change_pct" in x:
                return f"{'up' if x['yoy_change_pct'] >= 0 else 'down'} {abs(x['yoy_change_pct']):.1f}% YoY"
            if "change_pp" in x:
                return f"{'up' if x['change_pp'] >= 0 else 'down'} {abs(x['change_pp']):.2f} pp"
            return ""

        lines = [f"# {name} ({company}) — Financial Analysis FY{years[0]}–FY{latest}",
                 f"_Generated {date.today().isoformat()} from {len(years)} annual reports._", "",
                 "## Executive summary",
                 f"- Revenue of {fmt(rev['value'], rev['unit'])} in FY{latest}, {change(rev)}.{cite(rev['refs'], 1)}",
                 f"- Net profit of {fmt(np_['value'], np_['unit'])}, {change(np_)}.{cite(np_['refs'], 1)}",
                 f"- EBITDA margin {fmt(em['value'], '%')} ({change(em)}); net margin {fmt(nm['value'], '%')} "
                 f"({change(nm)}).{cite(nm['refs'], 1)}"]
        top = [f for f in flags if f["severity"] in ("high", "medium") and f["fiscal_year"] == latest]
        if top:
            lines.append(f"- Main concern: {top[0]['message']}.{cite(top[0]['refs'], 1)}")
        pos = [f for f in flags if f["severity"] == "positive"]
        if pos:
            lines.append(f"- Strength: {pos[0]['message']}.{cite(pos[0]['refs'], 1)}")

        table_md, table_payload = self._kpi_table(company, years)
        payloads.append(table_payload)
        lines += ["", "## Key financials", "(₹ crore unless stated; ratios derived from the statements)", "", table_md]

        lines += ["", "## Growth trends"]
        for tr in (rev_tr, np_tr):
            if tr.get("cagr_pct") is not None:
                lines.append(f"- {tr['metric_name']} CAGR FY{years[0]}–FY{latest}: {tr['cagr_pct']:.2f}% "
                             f"({tr['direction']}).{cite(tr['refs'], 1)}")
            elif tr.get("values"):
                lines.append(f"- {tr['metric_name']} trend: {tr['direction']} (CAGR not meaningful).")

        lines += ["", "## Red flags and positives"]
        for f in sorted(flags, key=lambda f: (f["fiscal_year"], f["severity"] != "high"), reverse=True)[:8]:
            icon = "✅" if f["severity"] == "positive" else "⚠️" if f["severity"] != "low" else "ℹ️"
            lines.append(f"- {icon} **FY{f['fiscal_year']}** {f['message']}.{cite(f['refs'], 1)}")
        if not flags:
            lines.append("- No rule-based flags triggered.")

        mdna, mdna_ref = self._section_text(company, latest, "Management Discussion and Analysis")
        if mdna:
            lines += ["", "## What management says"]
            for s in best_sentences("revenue growth margin cost debt drivers", mdna, 2):
                lines.append(f"- {s}{cite([mdna_ref], 1)}")
            payloads.append(mdna)
        mismatches = [i for i in issues if i["type"] == "narrative_mismatch"]
        for i in mismatches:
            lines.append(f"- ❗ Claim check: {i['message']}.{cite([i['ref']], 1)}")

        risks, risk_ref = self._section_text(company, latest, "Risk Factors")
        if risks:
            lines += ["", "## Key risks (as disclosed)"]
            lines += [f"- {r.strip('- ').strip()}{cite([risk_ref], 1)}" for r in risks.splitlines() if r.strip()]
            payloads.append(risks)
        outlook, out_ref = self._section_text(company, latest, "Outlook")
        if outlook:
            lines += ["", "## Outlook", f"{outlook}{cite([out_ref], 1)}"]
            payloads.append(outlook)

        lines += ["", "## Data quality notes"]
        lines += [f"- {i['type'].replace('_', ' ')}: {i['message']}" for i in issues] or ["- No issues detected."]

        used = sorted({r for p in payloads if isinstance(p, dict) for r in p.get("refs", [])}
                      | {r for f in flags for r in f["refs"]} | {x for x in (mdna_ref, risk_ref, out_ref) if x})
        lines += ["", "## Sources", *[f"- {r}" for r in used]]
        md = "\n".join(lines)
        # Check the analysis body only: the header holds the generation date, not financial claims.
        body = md.split("## Executive summary", 1)[-1].split("## Sources")[0]
        check = verify_numbers(body, payloads)
        md += (f"\n\n---\n_Number check: {len(check['supported'])}/{check['checked']} figures matched to extracted "
               f"evidence._ {DISCLAIMER}")
        return self._finish(f"{company}_report", md, check, self._chart(company))

    # ------------------------------------------------------------------ comparison report
    def comparison_report(self, companies: list[str] | None = None, year: int | None = None) -> dict:
        a = self.a
        companies = companies or a.store.companies()
        year = year or max(a.store.years())
        metrics = ["revenue", "revenue_growth", "ebitda_margin", "net_margin", "roe", "debt_to_equity",
                   "interest_coverage", "free_cash_flow", "pe_ratio"]
        data = a.compare(metrics, companies, [year])
        payloads: list = [data]
        lines = [f"# Peer comparison — FY{year}", f"Companies: {', '.join(a.name(c) for c in companies)}", "",
                 "| Metric | " + " | ".join(companies) + " |", "|---|" + "---:|" * len(companies)]
        by = {r["company"]: r for r in data["rows"]}
        for m in metrics:
            lines.append(f"| {display(m)} | " + " | ".join(fmt(by.get(c, {}).get(m), unit_of(m)) for c in companies) + " |")
        lines += ["", "## Rankings"]
        for m, ranking in data["ranking"].items():
            if ranking:
                lines.append(f"- **{display(m)}**: " + " > ".join(f"{r['company']} ({fmt(r['value'], unit_of(m))})"
                                                                  for r in ranking))
        lines += ["", "## Flags by company"]
        for c in companies:
            fl = [f for f in a.flags(c) if f["fiscal_year"] == year and f["severity"] in ("high", "medium")]
            payloads.append(fl)
            lines.append(f"- **{a.name(c)}**: " + ("; ".join(f["message"] for f in fl) or "no major flags") + "."
                         + cite(sorted({r for f in fl for r in f["refs"]}), 1))
        lines += ["", "## Sources", *[f"- {r}" for r in data["refs"]]]
        md = "\n".join(lines)
        check = verify_numbers(md.split("## Sources")[0], payloads)
        md += f"\n\n---\n_Number check: {len(check['supported'])}/{check['checked']} figures matched._ {DISCLAIMER}"
        return self._finish(f"peers_FY{year}", md, check, None)

    # ------------------------------------------------------------------ output
    def _finish(self, stem: str, md: str, check: dict, chart_b64: str | None) -> dict:
        page = markdown_to_html(md)
        if chart_b64:
            page = page.replace("<h2>Key financials</h2>",
                                f'<img alt="Revenue, profit and margins" src="data:image/png;base64,{chart_b64}" '
                                'style="max-width:100%"/>\n<h2>Key financials</h2>', 1)
        doc = (f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(stem)}</title>"
               "<style>body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;"
               "line-height:1.5}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 8px}"
               "td:not(:first-child){text-align:right}code{background:#f3f3f3}</style></head>"
               f"<body>{page}</body></html>")
        result = {"markdown": md, "html": doc, "number_check": check, "has_chart": bool(chart_b64)}
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            (self.out_dir / f"{stem}.md").write_text(md, encoding="utf-8")
            (self.out_dir / f"{stem}.html").write_text(doc, encoding="utf-8")
            result["paths"] = [str(self.out_dir / f"{stem}.md"), str(self.out_dir / f"{stem}.html")]
        return result


def _inline(text: str) -> str:
    t = html.escape(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"<em>\1</em>", t)
    return re.sub(r"\[([^\[\]]+)\]", r"<sup><code>[\1]</code></sup>", t)


def markdown_to_html(md: str) -> str:
    """Tiny Markdown renderer for our own reports (headings, bullets, tables, paragraphs)."""
    out, in_list, table = [], False, []

    def flush_table():
        if not table:
            return
        rows = [r for r in table if not re.match(r"^\|[\s:|-]+\|$", r)]
        cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
        out.append("<table><thead><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in cells[0]) + "</tr></thead><tbody>"
                   + "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in cells[1:])
                   + "</tbody></table>")
        table.clear()

    for line in md.splitlines():
        if line.startswith("|"):
            table.append(line)
            continue
        flush_table()
        if line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline(line[2:])}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        if m := re.match(r"^(#{1,3})\s+(.*)", line):
            lvl = len(m.group(1))
            out.append(f"<h{lvl}>{_inline(m.group(2))}</h{lvl}>")
        elif line.strip() == "---":
            out.append("<hr/>")
        elif line.strip():
            out.append(f"<p>{_inline(line)}</p>")
    flush_table()
    if in_list:
        out.append("</ul>")
    return "\n".join(out)
