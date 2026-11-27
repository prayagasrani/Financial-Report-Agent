# Interview Guide: Financial Report Intelligence Agent

Know each answer in your own words and be able to open the file that implements it.

## 30-second pitch

> "I built an AI analyst for company annual reports. It parses the financial statements from
> Markdown or PDF, maps different line-item names and units onto one metric dictionary, and stores
> the facts in a Pandas table. It answers questions, compares companies, computes ratios and
> red-flag trends, and generates reports. Text questions go through hybrid RAG (FAISS + BM25 with
> Reciprocal Rank Fusion), filtered by company and year. The key idea is that every number in an
> answer is checked against the extracted statements. If an LLM invents a figure, a LangGraph
> conditional edge rebuilds the answer from the facts. It also catches restatements and
> management claims that don't match the numbers."

## Walk through one question (draw this)

`"Why did Aurora's net profit fall in FY2024?"`

1. **parse** ([agent/query_parser.py](../src/finreport_agent/agent/query_parser.py)): company=AURR,
   metric=net_profit, intent=`mixed` ("why" + metric), years=[2023, 2024]. Company names are removed
   from the search query because the metadata filter already handles them.
2. **gather**: `get_metric` (Pandas FactStore → ₹435.8 cr, −29.2%), ratios (EBITDA margin −2.9 pp),
   `detect_red_flags`, then the MD&A section for management's explanation.
3. **verify** ([agent/verification.py](../src/finreport_agent/agent/verification.py)): every citation
   must be one the tools returned. Every number must match evidence within 0.5%, with "₹67,500
   million" also checked as ₹6,750 crore.
4. **conditional edge**: if an LLM answer fails verification → `fallback` rebuilds it from the facts.
5. **memorize**: stored so "what about its debt?" works next.

## Likely questions

**Q: Why not just put the PDF in a vector database and ask the LLM?**
Three reasons. (1) The numbers live in tables, and chunked tables lose their headers. (2) LLMs
are bad at arithmetic and confidently produce plausible wrong numbers. (3) Comparisons need the
same metric on the same scale across companies. So numbers go into a structured FactStore, and
RAG is used for narrative text only.

**Q: How do you handle different labels across companies?**
A metric dictionary ([extraction/metrics.py](../src/finreport_agent/extraction/metrics.py)) of
ordered regex patterns, most specific first: "Profit before tax" must match before "profit".
Unmapped labels are counted and reported instead of silently dropped (0 on the sample data).

**Q: Units?**
Each table's unit comes from its caption ("₹ in million"). Everything is converted to ₹ crore
(1 crore = 10 million = 100 lakh). EPS stays per share. Cobalt reports in million, and the test
`test_million_reporter_is_normalised` guards that conversion.

**Q: What is a restatement and how do you handle it?**
A company later revises a past year's figure. It shows up as a different prior-year column in the
next report. My policy is that the latest report wins, because analysts compare on a restated
basis. Every conflict is logged with both values and sources. One subtle bug: I first checked old
management commentary against the *restated* numbers and got false alarms. Commentary must be
checked against the numbers in its own report.

**Q: How does the number verifier work, and what are its limits?**
It extracts numeric tokens with units, skips years, list markers and citations, and matches each
against every number found in the tool outputs (relative tolerance 0.5%, or 0.05 absolute for
rounding). Limits: it checks that a number *exists in the evidence*, not that it is attached to
the right metric. "Revenue was ₹435.8 crore" would pass because 435.8 is profit. A stronger
version would check (metric, number) pairs.

**Q: Explain RRF and the ablation result.**
`score(d) = Σ 1/(k + rank_i(d))`, k = 60. It merges rankings without normalising BM25 scores
against cosine scores. The ablation shows Recall@3 of 1.0 with company/year filters vs 0.625
without, because 9 similar reports confuse pure similarity search. Metadata filters beat
choosing a fancier retrieval algorithm here.

**Q: Which ratios do you compute, and any assumptions?**
19 derived metrics in [analytics/ratios.py](../src/finreport_agent/analytics/ratios.py): margins,
ROE, debt/equity, current ratio, interest coverage, FCF, growth, P/E. Assumptions are written
down: ROE uses closing equity, and interest coverage is NaN (not infinity) with zero finance costs.

**Q: How do the red flags work?**
Analyst checklist rules in [analytics/trends.py](../src/finreport_agent/analytics/trends.py):
margin compression ≥ 1 pp, profit falling while revenue grows, costs growing 3 pp faster than
revenue, D/E up 0.3x or above 2x, interest coverage below 3x, negative FCF, cash down 15%. Each
flag carries its year, numbers and source refs.

**Q: How do you evaluate it?**
The data generator also writes a ground-truth answer key, so extraction is graded against an
independent source rather than against itself. The eval measures extraction accuracy, numeric
exact match, ranking accuracy, number and citation support rate, data-quality precision/recall,
intent accuracy and latency. CI fails below thresholds. I'm upfront that the data is synthetic.

**Q: What would you do with real annual reports?**
pdfplumber or camelot for table structure, OCR for scanned pages, XBRL filings where available
(exact tagged values, so no parsing needed), and a consolidated vs standalone distinction. Then a
labelled benchmark on 3–5 real NSE companies.

**Q: How would you scale it?**
Async ingestion workers, FactStore in Postgres or DuckDB instead of CSV, vectors in
Qdrant/pgvector with company/year payload filters, cached ratio tables per company, and LLM calls
only for wording.

## Concepts to revise

- Financial statements: P&L, balance sheet and cash-flow structure; EBITDA vs EBIT vs PAT;
  free cash flow; ROE; leverage; interest coverage; CAGR; restatements; Indian fiscal years
  ("FY2024" = April 2023 to March 2024)
- Pandas: pivot_table, pct_change, groupby, merge, handling NaN
- RAG: chunking (why tables stay whole), BM25, embeddings, RRF, metadata filtering, reranking
- LangGraph: StateGraph, typed state, conditional edges, loops (fallback → verify)
- Evaluation: ground truth vs self-grading, precision/recall, Recall@K, MRR, ablation studies
- FastAPI, SQLAlchemy, Docker, CI quality gates
