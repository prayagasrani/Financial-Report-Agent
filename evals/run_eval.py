"""Benchmark runner.

Measures the five things that matter for a financial assistant:
  1. Extraction    — every fact vs the generator's independent ground truth (value accuracy, coverage)
  2. Numeric QA    — does the answer contain the right number? (exact-match within tolerance)
  3. Retrieval     — Recall@K / MRR of the right report section, per retrieval mode,
                     with and without company/year metadata filters (ablation)
  4. Grounding     — share of numbers and citations in answers verified against evidence
  5. Data quality  — are the planted restatement and misleading claim detected (precision / recall)?
Plus intent accuracy and latency.

    python -m evals.run_eval            # writes eval_results/summary.json
    python -m evals.run_eval --check    # exit 1 if below thresholds (CI gate)
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

from evals.metrics import (
    keyword_coverage,
    mean,
    percentile,
    precision_recall,
    recall_at_k,
    reciprocal_rank,
    value_match,
)
from finreport_agent.agent.verification import extract_numbers
from finreport_agent.config import Settings
from finreport_agent.retrieval.reranker import LexicalReranker
from finreport_agent.retrieval.retriever import MODES, unique_docs
from finreport_agent.service import AppService

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "sample_data"

THRESHOLDS = {
    "extraction_accuracy": 0.99,
    "numeric_exact_match": 0.95,
    "ranking_accuracy": 1.0,
    "keyword_coverage": 0.90,
    "retrieval_recall_at_3": 0.85,
    "number_support_rate": 0.99,
    "citation_support_rate": 0.99,
    "quality_recall": 1.0,
    "quality_precision": 0.9,
    "intent_accuracy": 0.90,
}


def load_items(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def eval_extraction(svc: AppService) -> dict:
    gt = pd.read_csv(DATA / "ground_truth_facts.csv")
    got = svc.analytics.store.df
    m = gt.merge(got, on=["company", "fiscal_year", "metric"], how="left", suffixes=("_gt", ""))
    m["ok"] = (m["value"] - m["value_gt"]).abs() <= (m["value_gt"].abs() * 0.001 + 0.011)
    per_metric = m.groupby("metric")["ok"].mean().round(3).to_dict()
    return {"facts_expected": len(gt), "facts_found": int(m["value"].notna().sum()),
            "accuracy": round(float(m["ok"].mean()), 4), "unmapped_labels": len(svc.index.unmapped_labels),
            "worst_metrics": {k: v for k, v in per_metric.items() if v < 1.0}}


def eval_retrieval(svc: AppService, items: list[dict]) -> dict:
    parser = svc.parser()
    retriever = svc.require_index().retriever(svc.settings.rrf_k, LexicalReranker())
    out = {}
    labelled = [it for it in items if it["type"] == "retrieval"]
    for mode in MODES:
        for filtered in (True, False):
            r3, mrr = [], []
            for it in labelled:
                pq = parser.parse(it["question"])
                kw = {"companies": pq.companies or None, "years": pq.years or None} if filtered else {}
                query = pq.search_query if filtered else it["question"]
                refs = unique_docs(retriever.search(query, top_k=10, mode=mode, kinds=("text",), **kw))
                r3.append(recall_at_k(refs, it["expected_ref"], 3))
                mrr.append(reciprocal_rank(refs, it["expected_ref"]))
            out[f"{mode}{'' if filtered else ' (no filters)'}"] = {"recall@3": mean(r3), "mrr": mean(mrr)}
    return out


def eval_answers(svc: AppService, items: list[dict]) -> tuple[dict, list[dict]]:
    gt = pd.read_csv(DATA / "ground_truth_facts.csv").set_index(["company", "fiscal_year", "metric"])["value"]
    rows, exact, ranking, kw, nsupp, csupp, intents, lat = [], [], [], [], [], [], [], []
    for it in items:
        t0 = time.time()
        r = svc.ask(it["question"], user_id=f"eval-{it['id']}")
        lat.append(time.time() - t0)
        intents.append(1.0 if r["parsed"]["intent"] == it["intent"] else 0.0)
        nsupp.append(r["number_check"]["support_rate"])
        csupp.append(r["citation_check"]["support_rate"])
        row = {"id": it["id"], "intent": r["parsed"]["intent"], "expected_intent": it["intent"],
               "numbers_unverified": r["number_check"]["unsupported"],
               "citations_unverified": r["citation_check"]["unsupported"]}
        if it["type"] == "value":
            expected = it["expected"] if "expected" in it else float(gt[tuple(it["gt"])])
            ok = value_match([n["value"] for n in extract_numbers(r["answer"])], expected)
            exact.append(1.0 if ok else 0.0)
            row.update(expected=expected, correct=ok)
        elif it["type"] == "ranking":
            ans = r["answer"]
            names = [n for n in ("Aurora Retail Ltd", "Bharat GreenPower Ltd", "Cobalt Software Systems Ltd") if n in ans]
            first = min(names, key=ans.index) if names else None
            ranking.append(1.0 if first == it["expected_first"] else 0.0)
            row.update(expected=it["expected_first"], got=first)
        elif it["type"] == "keywords":
            kw.append(keyword_coverage(r["answer"], it["keywords"]))
            row.update(keyword_coverage=kw[-1])
        rows.append(row)
    summary = {
        "numeric_exact_match": mean(exact), "ranking_accuracy": mean(ranking), "keyword_coverage": mean(kw),
        "number_support_rate": mean(nsupp), "citation_support_rate": mean(csupp), "intent_accuracy": mean(intents),
        "latency_p50_s": percentile(lat, 50), "latency_p95_s": percentile(lat, 95),
    }
    return summary, rows


def eval_quality(svc: AppService) -> dict:
    known = json.loads((DATA / "known_issues.json").read_text(encoding="utf-8"))
    expected = {("restatement", r["company"], r["fiscal_year"], r["metric"]) for r in known["restatements"]}
    expected |= {("narrative_mismatch", n["company"], n["fiscal_year"], n["claim"])
                 for n in known["narrative_inconsistencies"]}
    issues = svc.analytics.quality_issues()
    found = {(i["type"], i["company"], i["fiscal_year"], i.get("metric")) for i in issues
             if i["type"] in ("restatement", "narrative_mismatch")}
    # A restatement of revenue cascades to PBT/tax/profit/EPS; count it once per company-year.
    found_collapsed = {f for f in found if f[0] != "restatement"} | {
        ("restatement", c, y, "revenue") for t, c, y, _ in found if t == "restatement"}
    out = precision_recall(found_collapsed, expected)
    out["identity_breaks"] = sum(1 for i in issues if i["type"] == "identity")
    return out


def check(summary: dict) -> list[str]:
    a, ret, q = summary["answers"], summary["retrieval"]["hybrid_rrf"], summary["quality"]
    values = {
        "extraction_accuracy": summary["extraction"]["accuracy"], "numeric_exact_match": a["numeric_exact_match"],
        "ranking_accuracy": a["ranking_accuracy"], "keyword_coverage": a["keyword_coverage"],
        "retrieval_recall_at_3": ret["recall@3"], "number_support_rate": a["number_support_rate"],
        "citation_support_rate": a["citation_support_rate"], "quality_recall": q["recall"],
        "quality_precision": q["precision"], "intent_accuracy": a["intent_accuracy"],
    }
    return [f"{k}: {v} (needs >= {THRESHOLDS[k]})" for k, v in values.items() if v < THRESHOLDS[k]]


def print_report(s: dict) -> None:
    e = s["extraction"]
    print(f"\nExtraction: {e['facts_found']}/{e['facts_expected']} facts, accuracy {e['accuracy']}, "
          f"unmapped labels {e['unmapped_labels']}")
    print("\nRetrieval (narrative questions, section level)")
    print(f"{'mode':<34}{'R@3':>8}{'MRR':>8}")
    for mode, m in s["retrieval"].items():
        print(f"{mode:<34}{m['recall@3']:>8.3f}{m['mrr']:>8.3f}")
    print(f"\nAnswers ({s['mode']} mode)")
    for k, v in s["answers"].items():
        print(f"  {k:<26}{v}")
    q = s["quality"]
    print(f"\nData-quality detection: precision {q['precision']} recall {q['recall']} "
          f"(tp={q['tp']} fp={q['fp']} fn={q['fn']}), identity breaks {q['identity_breaks']}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "evals" / "benchmark.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "eval_results"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    items = load_items(Path(args.dataset))
    with tempfile.TemporaryDirectory() as tmp:
        svc = AppService(Settings(_env_file=None, data_dir=DATA, index_dir=Path(tmp) / "index",
                                  database_url="sqlite://", log_level="WARNING"))
        svc.build_index()
        summary = {"mode": "llm" if svc.llm else "offline", "n_items": len(items),
                   "extraction": eval_extraction(svc), "retrieval": eval_retrieval(svc, items)}
        summary["answers"], rows = eval_answers(svc, items)
        summary["quality"] = eval_quality(svc)
        svc.memory.engine.dispose()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "per_item.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print_report(summary)
    failures = check(summary)
    if failures:
        print("\nBelow threshold:\n  " + "\n  ".join(failures))
        return 1 if args.check else 0
    print("\nAll quality thresholds met.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
