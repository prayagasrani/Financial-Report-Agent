# Financial Report Intelligence Agent

An AI analyst for company annual reports. It **extracts** the numbers from the financial
statements (Markdown or PDF), **normalises** them across companies and units, **answers questions**
about revenue, expenses and profit, **compares companies across years**, **finds trends and red
flags**, and **generates evidence-backed reports**.

Every number in an answer is checked against the extracted statements, and every sentence cites
the report section it came from.

**Tech stack:** LangGraph · FAISS + BM25 + Reciprocal Rank Fusion (RAG) · Pandas · FastAPI ·
SQLAlchemy · Streamlit · pypdf · matplotlib · Docker · GitHub Actions. It runs **fully offline
without an API key**; plug in any OpenAI-compatible LLM (Groq free tier works) for free-form answers.

```text
Annual reports (MD / PDF)
   │
   ├── Parsing ─────────── section chunks ──► Hybrid RAG index (FAISS/NumPy vectors + BM25 → RRF)
   │                                          filtered by company + fiscal year
   └── Table extraction ── label → canonical metric, ₹ million/lakh → ₹ crore, (1,250) → −1250
             │
             ▼
        FactStore (Pandas)  ── restatement policy: latest report wins, conflicts logged
             │
             ▼
        Analytics: 19 derived ratios · YoY · CAGR · red-flag rules · peer ranking
        Validators: accounting identities · restatements · "does management's claim match the numbers?"

Question ──► LangGraph:  parse ─► gather ─► verify ─┬─► memorize ─► answer
             (company,    (LLM tool loop   (numbers +│
              year,        or deterministic citations)└─► fallback (rebuild from facts if the
              metric,      composer)                       LLM invented a number) ─► verify
              intent)
```

## What it can do

| Capability | Example |
|---|---|
| **Extract financial information** | 171/171 statement values extracted correctly from 9 reports with different labels, units and formats, plus PDFs (including a table split across pages) |
| **Answer questions** | "What was Aurora's net profit in FY2024?" → ₹435.8 crore, down 29.2% [AURR-FY2024 §Statement of Profit and Loss] |
| **Compare companies** | "Which company has the highest ROE?" → ranked table with formulas and sources |
| **Identify trends** | "How has Bharat GreenPower's debt changed?" → ₹6,800 → ₹12,400 crore, CAGR 35%, debt-to-equity 2.48x, interest coverage 1.76x |
| **Explain *why*** | "Why did Aurora's profit fall?" → the numbers (margin −2.9 pp, cost of revenue outpacing sales) plus what management said in the MD&A |
| **Check management's claims** | Flags that Aurora's chairman claimed an 11.2% EBITDA margin while the statements give 8.8% |
| **Detect restatements** | BGPL's FY2023 revenue was restated from ₹2,610 to ₹2,585 crore in the FY2024 report |
| **Generate reports** | Company and peer-comparison reports (Markdown + HTML with charts). Every figure is verified, e.g. "74/74 figures matched" |
| **Follow-up memory** | "What is its debt to equity?" resolves "its" from your previous question; watchlists with alerts |

## Results (`python -m evals.run_eval`, offline mode)

| Area | Metric | Result |
|---|---|---|
| Extraction | statement values matching ground truth | **171 / 171 (100%)**, 0 unmapped labels |
| Numeric QA | correct number in answer (15 questions) | **100%** |
| Comparison | correct company ranked first | **100%** |
| Grounding | numbers verified / citations verified | **100% / 100%** |
| Data quality | planted restatement + misleading claim found | precision **1.0**, recall **1.0** |
| Routing | intent accuracy (30 questions) | **100%** |
| Latency | p50 / p95 (offline) | ~9 ms / ~70 ms |

**Retrieval ablation.** Section-level Recall@3 on narrative questions, with vs without the
company/fiscal-year metadata filter:

| Mode | With filters | Without filters |
|---|---|---|
| vector (hashing) | 1.000 | 0.500 |
| BM25 | 1.000 | 0.875 |
| **hybrid RRF (default)** | **1.000** | 0.625 |
| hybrid RRF + rerank | 1.000 | 0.875 |

> **What we learned:** with nine near-identical reports, search alone can't tell "Aurora FY2024
> risks" from "Aurora FY2023 risks". Metadata filtering is what makes retrieval reliable, and
> it matters more here than the choice of retrieval algorithm.
>
> **Honest caveat:** the data is synthetic and the benchmark was written by the same author, so
> perfect scores show the pipeline works end to end. They do not show it would score the same on
> real annual reports. Real PDFs (multi-column layouts, scanned pages, notes to accounts) are the
> next challenge; see Limitations.

## Bugs the tests and evals caught during development

- **False restatement alarms.** Management commentary in the FY2023 report was being checked
  against *restated* FY2023 numbers from the FY2024 report, producing 4 false "mismatches".
  Fix: commentary is checked against the figures printed in *its own* report.
- **Tables split across PDF pages.** The "Page 2" marker ended the cash-flow table, losing its
  rows (34/38 values). Fix: page breaks no longer end a table (38/38).
- **Report "hallucinations" that weren't.** The number checker flagged the report's generation
  date. Fix: verify only the analysis body.

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -e ".[dev,pdf,charts,ui,faiss]"

finreport index                        # parse 9 sample reports, extract 171 facts, build the index
finreport ask "What was Aurora's net profit in FY2024?"
finreport ask "Why did Aurora's net profit fall in FY2024?"
finreport ask "Which company has the highest ROE?"
finreport ask "How has Bharat GreenPower's debt changed over the years?"
finreport ask "Were any figures restated?"
finreport trends CSSL                  # red flags and positives
finreport report AURR                  # writes data/reports_out/AURR_report.md + .html (with charts)
finreport report --peers
finreport serve                        # API docs at http://localhost:8000/docs
streamlit run src/finreport_agent/ui/streamlit_app.py
```

**Use your own reports:** put PDFs named `TICKER_FY2024.pdf` (or Markdown with front matter) in
`<folder>/reports/`, add the company to `<folder>/companies.json`, then run
`finreport index --data-dir <folder>`.

**With an LLM:** set `LLM_API_KEY` (and optionally `LLM_BASE_URL`, `LLM_MODEL`). Numbers still come
from the tools. If the model states a number or source that isn't in the evidence, the answer is
automatically rebuilt from the facts and labelled.

**Regenerate the sample data:** `python scripts/generate_sample_data.py` (deterministic; CI checks it).

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/ask` | POST | `{"question", "user_id"}` → answer, parsed intent, number + citation checks |
| `/companies`, `/metrics` | GET | Available companies/years and the metric dictionary |
| `/facts/{company}` | GET | Extracted facts (optionally `?metric=`) |
| `/metric/{company}/{metric}/{year}` | GET | One value with formula, YoY change and sources |
| `/compare` | POST | `{"metrics", "companies?", "years?"}` → table + ranking |
| `/trends/{company}` | GET | Multi-year trends + red flags |
| `/quality` | GET | Restatements, identity breaks, claim mismatches |
| `/search` | POST | Hybrid search over report text |
| `/reports/{company}` | GET | Evidence-backed report (`?format=html` for the page) |
| `/reports/peers` | POST | Peer comparison report |
| `/watchlist` | POST/GET | Watch companies, get alerts for new red flags |
| `/index`, `/index/refresh`, `/health` | | Index management and status |

## Project structure

```text
src/finreport_agent/
├── config.py / logging.py / models.py / service.py   # settings, structlog, domain types, wiring
├── ingestion/loader.py        # Markdown (front matter) + PDF (pypdf, page sections) loaders
├── parsing/                   # tables.py: accounting number/table parser (Markdown + PDF text); chunker.py
├── extraction/                # metrics.py (dictionary), extractor.py (units), fact_store.py (Pandas),
│                              # validators.py (identities, restatements, claim checks)
├── analytics/                 # ratios.py, trends.py (flags), compare.py, engine.py (façade with refs)
├── retrieval/                 # tokenizer, hashing/ST embeddings, FAISS/NumPy, BM25, RRF, rerankers
├── indexing/indexer.py        # build / save / load / incremental refresh
├── market/client.py           # mock prices + Alpha Vantage (P/E, market cap)
├── memory/                    # SQLAlchemy: Q&A history (follow-ups) + watchlists
├── agent/                     # query_parser, tools, composer, verification, LangGraph graph, LLM, prompts
├── reports/generator.py       # company + peer reports, Markdown → HTML, charts
├── api/                       # FastAPI
└── ui/streamlit_app.py        # Ask · Compare · Trends · Reports · Data quality
scripts/generate_sample_data.py  # synthetic reports + ground truth (the answer key)
sample_data/                     # 3 fictional companies × FY2022–FY2024
evals/                           # benchmark.jsonl, metrics, runner with CI thresholds
tests/                           # 79 tests: unit, pipeline, API, CLI, PDF, headless UI
docs/INTERVIEW_GUIDE.md
```

## Design decisions

- **Numbers come from a table, not from the LLM.** Annual-report Q&A is mostly lookup plus
  arithmetic. Pandas does that exactly. The LLM's job is understanding the question and writing the answer.
- **Verify every number.** A plausible wrong figure is the worst failure in finance. A separate
  checker matches each number in the answer to the evidence (±0.5%), and on failure the graph
  takes a conditional edge to a deterministic fallback.
- **One canonical metric dictionary.** "Income from sale of power", "Revenue from operations" and
  "Revenue" all map to `revenue`, and ₹ million and ₹ crore are normalised. Comparisons only make
  sense on the same scale.
- **Explicit restatement policy.** The latest report wins, because analysts compare on a restated
  basis. Every disagreement is logged, never silently overwritten.
- **Rule-based red flags.** Each flag names its year, numbers and source, like an analyst's checklist.
- **Offline-first.** Tests and the CI eval gate need no secrets and give the same result every run.

## Limitations and next steps

- PDF tables are parsed with a line heuristic. Multi-column layouts and scanned reports need
  camelot/pdfplumber or OCR (Tesseract / a layout model like Docling).
- No notes-to-accounts, segment data or consolidated vs standalone distinction yet.
- Hashing embeddings are lexical. Use `EMBEDDING_PROVIDER=sentence-transformers` for semantic search.
- ROE uses closing equity. Average equity needs one more year of data.
- Next: test on 3–5 real NSE annual reports, add XBRL ingestion (exact tagged values), and
  LLM-as-judge for explanation quality.

## Development

```bash
pytest                               # 79 tests, offline
ruff check src tests evals scripts
python -m evals.run_eval --check     # CI quality gate
```

License: MIT. All companies and figures are fictional. This is not investment advice.
