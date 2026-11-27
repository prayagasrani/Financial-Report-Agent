"""Cross-company comparison tables (Pandas)."""

from __future__ import annotations

import pandas as pd

from finreport_agent.extraction.metrics import DERIVED, display


def compare(tables: dict[str, pd.DataFrame], metrics: list[str], years: list[int] | None = None) -> pd.DataFrame:
    """Long -> wide: rows = (company, fiscal_year), columns = metrics."""
    frames = []
    for company, t in tables.items():
        if t.empty:
            continue
        cols = [m for m in metrics if m in t.columns]
        part = t[cols].copy()
        part.index.name = "fiscal_year"  # don't rely on the caller having named the index
        if years:
            part = part[part.index.isin(years)]
        part.insert(0, "company", company)
        frames.append(part.reset_index())
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["fiscal_year", "company"]).reset_index(drop=True)


def rank(tables: dict[str, pd.DataFrame], metric: str, year: int) -> list[dict]:
    rows = []
    for company, t in tables.items():
        if metric in t.columns and year in t.index and pd.notna(t.at[year, metric]):
            rows.append({"company": company, "value": float(t.at[year, metric])})
    higher_better = DERIVED.get(metric, ("", "", True))[2]
    rows.sort(key=lambda r: r["value"], reverse=higher_better)
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def to_markdown(df: pd.DataFrame, metrics: list[str]) -> str:
    if df.empty:
        return "_no data_"
    shown = df.rename(columns={m: display(m) for m in metrics})
    shown["fiscal_year"] = shown["fiscal_year"].map(lambda y: f"FY{y}")
    header = "| " + " | ".join(shown.columns) + " |"
    sep = "|" + "|".join("---" if c in ("company", "fiscal_year") else "---:" for c in shown.columns) + "|"
    lines = [header, sep]
    for row in shown.itertuples(index=False):
        cells = [f"{v:,.2f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
