"""Streamlit analyst console.

    streamlit run src/finreport_agent/ui/streamlit_app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from finreport_agent.extraction.metrics import ALL_METRICS, display
from finreport_agent.service import AppService

st.set_page_config(page_title="Financial Report Agent", page_icon="📊", layout="wide")


@st.cache_resource
def get_service() -> AppService:
    svc = AppService()
    if svc.index is None:
        svc.build_index()
    return svc


svc = get_service()
a = svc.analytics
companies = a.store.companies()
names = {c: a.name(c) for c in companies}

st.title("📊 Financial Report Intelligence Agent")
st.caption(f"Mode: {'LLM' if svc.llm else 'offline'} · {svc.index.stats['reports']} reports · "
           f"{svc.index.stats['facts']} extracted facts · {', '.join(names.values())}")

tab_ask, tab_cmp, tab_trend, tab_report, tab_quality = st.tabs(
    ["💬 Ask", "⚖️ Compare", "📈 Trends & flags", "📝 Reports", "🔍 Data quality"])

with tab_ask:
    st.write("Examples: *What was Aurora's net profit in FY2024?* · *Why did Aurora's profit fall?* · "
             "*Compare ROE of all companies* · *Any red flags for Bharat GreenPower?*")
    question = st.text_input("Question", "Why did Aurora's net profit fall in FY2024?")
    if st.button("Ask", type="primary"):
        st.session_state["answer"] = svc.ask(question, user_id="ui")
    if "answer" in st.session_state:
        r = st.session_state["answer"]
        st.markdown(r["answer"])
        nc, cc = r["number_check"], r["citation_check"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Numbers verified", f"{len(nc['supported'])}/{nc['checked']}")
        c2.metric("Citations verified", f"{len(cc['supported'])}/{len(r['citations'])}")
        c3.metric("Intent", r["parsed"]["intent"])
        if nc["unsupported"] or cc["unsupported"]:
            st.error(f"Unverified: {nc['unsupported'] + cc['unsupported']}")

with tab_cmp:
    sel = st.multiselect("Companies", companies, default=companies, format_func=names.get)
    metric = st.selectbox("Metric", list(ALL_METRICS), index=list(ALL_METRICS).index("net_margin"),
                          format_func=display)
    res = a.compare([metric], sel)
    df = pd.DataFrame(res["rows"])
    if not df.empty:
        chart = df.pivot(index="fiscal_year", columns="company", values=metric)
        st.line_chart(chart)
        st.dataframe(chart.style.format("{:,.2f}"), use_container_width=True)
        st.caption("Sources: " + "; ".join(res["refs"]))

with tab_trend:
    c = st.selectbox("Company", companies, format_func=names.get, key="trend_co")
    t = a.table(c)
    st.bar_chart(t[["revenue", "net_profit"]])
    st.line_chart(t[["ebitda_margin", "net_margin"]])
    for f in a.flags(c):
        icon = "✅" if f["severity"] == "positive" else "⚠️"
        st.markdown(f"{icon} **FY{f['fiscal_year']}** — {f['message']}  \n`{'; '.join(f['refs'])}`")

with tab_report:
    kind = st.radio("Report", ["Company", "Peer comparison"], horizontal=True)
    if kind == "Company":
        c = st.selectbox("Company", companies, format_func=names.get, key="rep_co")
        if st.button("Generate report"):
            st.session_state["report"] = svc.company_report(c)
    elif st.button("Generate peer report"):
        st.session_state["report"] = svc.comparison_report()
    if "report" in st.session_state:
        rep = st.session_state["report"]
        st.download_button("Download HTML", rep["html"], file_name="report.html", mime="text/html")
        st.markdown(rep["markdown"])

with tab_quality:
    issues = a.quality_issues()
    st.metric("Issues found", len(issues))
    if issues:
        st.dataframe(pd.DataFrame(issues)[["type", "severity", "company", "fiscal_year", "message"]],
                     use_container_width=True)
    if a.store.restatements:
        st.subheader("Restatements")
        st.dataframe(pd.DataFrame(a.store.restatements), use_container_width=True)
