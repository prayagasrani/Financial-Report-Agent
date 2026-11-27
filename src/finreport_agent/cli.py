"""Command-line interface.

    finreport index                                  # parse reports, extract facts, build search index
    finreport refresh                                # incremental re-index
    finreport ask "What was Aurora's net profit in FY2024?"
    finreport facts AURR [--metric revenue]          # extracted numbers
    finreport compare net_margin roe [--year 2024]
    finreport trends BGPL
    finreport quality                                # restatements, identity breaks, claim mismatches
    finreport report AURR | finreport report --peers
    finreport serve
"""

from __future__ import annotations

import argparse
import json
import sys


def _out(data) -> None:
    print(json.dumps(data, indent=2, default=str, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    # Windows consoles default to cp1252, which cannot print "₹".
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                pass

    parser = argparse.ArgumentParser(prog="finreport", description="Financial Report Intelligence Agent")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index", help="parse reports, extract facts and build the search index")
    p.add_argument("--data-dir", default=None)
    p = sub.add_parser("refresh", help="incremental re-index (only changed reports are re-embedded)")
    p.add_argument("--data-dir", default=None)
    p = sub.add_parser("ask", help="ask a question")
    p.add_argument("question")
    p.add_argument("--user", default="cli")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("facts", help="show extracted facts for a company")
    p.add_argument("company")
    p.add_argument("--metric", default=None)
    p = sub.add_parser("compare", help="compare metrics across companies")
    p.add_argument("metrics", nargs="+")
    p.add_argument("--year", type=int, default=None)
    p = sub.add_parser("trends", help="trends and red flags for a company")
    p.add_argument("company")
    sub.add_parser("quality", help="data-quality issues")
    p = sub.add_parser("report", help="generate an evidence-backed report (Markdown + HTML)")
    p.add_argument("company", nargs="?", default=None)
    p.add_argument("--peers", action="store_true", help="peer comparison report instead")
    p.add_argument("--year", type=int, default=None)
    p = sub.add_parser("search", help="search report text")
    p.add_argument("query")
    p.add_argument("--company", default=None)
    sub.add_parser("serve", help="run the FastAPI server")
    args = parser.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn

        from finreport_agent.config import get_settings

        s = get_settings()
        uvicorn.run("finreport_agent.api.main:app", host=s.api_host, port=s.api_port)
        return 0

    from finreport_agent.service import AppService

    svc = AppService()
    try:
        if args.cmd == "index":
            _out(svc.build_index(args.data_dir))
        elif args.cmd == "refresh":
            _out(svc.refresh_index(args.data_dir))
        elif args.cmd == "ask":
            r = svc.ask(args.question, user_id=args.user)
            if args.json:
                r.pop("evidence", None)
                _out(r)
            else:
                p_ = r["parsed"]
                print(f"[intent={p_['intent']} companies={p_['companies']} years={p_['years']} "
                      f"metrics={p_['metrics']} mode={r['mode']}]\n")
                print(r["answer"])
                nc, cc = r["number_check"], r["citation_check"]
                print(f"\nVerified: {len(nc['supported'])}/{nc['checked']} numbers, "
                      f"{len(cc['supported'])}/{len(r['citations'])} citations"
                      + (f"  UNVERIFIED: {nc['unsupported'] + cc['unsupported']}"
                         if nc["unsupported"] or cc["unsupported"] else ""))
        elif args.cmd == "facts":
            df = svc.analytics.store.df
            df = df[df.company == args.company.upper()]
            if args.metric:
                df = df[df.metric == args.metric]
            print(df[["fiscal_year", "metric", "value", "unit", "label", "source_doc"]].to_string(index=False))
        elif args.cmd == "compare":
            res = svc.analytics.compare(args.metrics, years=[args.year] if args.year else None)
            import pandas as pd

            print(pd.DataFrame(res["rows"]).to_string(index=False))
        elif args.cmd == "trends":
            for f in svc.analytics.flags(args.company.upper()):
                print(f"[{f['severity']:<8}] FY{f['fiscal_year']} {f['message']}")
        elif args.cmd == "quality":
            for i in svc.analytics.quality_issues():
                print(f"[{i['type']}] {i['company']} FY{i['fiscal_year']}: {i['message']}")
        elif args.cmd == "report":
            if args.peers:
                r = svc.comparison_report(year=args.year)
            elif args.company:
                r = svc.company_report(args.company)
            else:
                parser.error("give a company ticker or --peers")
            print(r["markdown"])
            print("\nSaved:", ", ".join(r.get("paths", [])))
        elif args.cmd == "search":
            for h in svc.search(args.query, company=args.company):
                print(f"{h['score']:.4f}  [{h['ref']}] ({h['kind']}) {h['text'][:90].replace(chr(10), ' ')}")
    except (RuntimeError, KeyError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
