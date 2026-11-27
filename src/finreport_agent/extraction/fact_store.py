"""Pandas-backed store of financial facts.

Each fiscal year usually appears in two reports (as the current year, then as
the prior-year comparative). The store keeps *one* value per
(company, year, metric) using an explicit policy:

    latest report wins: a restated comparative in the FY2024 report replaces
    the figure originally published in the FY2023 report.

This matches how analysts compare years (on the restated basis). Every
disagreement above tolerance is kept in ``restatements`` so it is never silent.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from finreport_agent.models import Fact

COLUMNS = ["company", "fiscal_year", "metric", "value", "unit", "statement", "source_doc", "section",
           "label", "report_year"]


class FactStore:
    def __init__(self, df: pd.DataFrame | None = None, all_facts: pd.DataFrame | None = None,
                 restatements: list[dict] | None = None):
        self.df = df if df is not None else pd.DataFrame(columns=COLUMNS)
        self.all_facts = all_facts if all_facts is not None else self.df.copy()
        self.restatements = restatements or []

    # ------------------------------------------------------------------ build
    @classmethod
    def from_facts(cls, facts: list[Fact], tolerance: float = 0.005) -> FactStore:
        if not facts:
            return cls()
        all_df = pd.DataFrame([{c: getattr(f, c) for c in COLUMNS} for f in facts])
        restatements: list[dict] = []
        for (company, year, metric), grp in all_df.groupby(["company", "fiscal_year", "metric"]):
            if grp["value"].nunique() > 1:
                ordered = grp.sort_values("report_year")
                first, last = ordered.iloc[0], ordered.iloc[-1]
                base = abs(first["value"]) or 1.0
                if abs(last["value"] - first["value"]) / base > tolerance:
                    restatements.append({
                        "company": company, "fiscal_year": int(year), "metric": metric,
                        "original": float(first["value"]), "original_source": first["source_doc"],
                        "restated": float(last["value"]), "restated_source": last["source_doc"],
                        "change_pct": round(float((last["value"] - first["value"]) / base * 100), 2),
                    })
        latest = (all_df.sort_values("report_year")
                  .drop_duplicates(["company", "fiscal_year", "metric"], keep="last")
                  .sort_values(["company", "fiscal_year", "metric"])
                  .reset_index(drop=True))
        return cls(latest, all_df, restatements)

    # ------------------------------------------------------------------ queries
    def companies(self) -> list[str]:
        return sorted(self.df["company"].unique().tolist())

    def years(self, company: str | None = None) -> list[int]:
        d = self.df if company is None else self.df[self.df["company"] == company]
        return sorted(int(y) for y in d["fiscal_year"].unique())

    def get(self, company: str, metric: str, year: int) -> dict | None:
        m = self.df[(self.df.company == company) & (self.df.metric == metric) & (self.df.fiscal_year == year)]
        if m.empty:
            return None
        row = m.iloc[0]
        return {"company": company, "fiscal_year": int(year), "metric": metric, "value": float(row["value"]),
                "unit": row["unit"], "ref": f"{row['source_doc']} §{row['section']}", "label": row["label"]}

    def wide(self, company: str) -> pd.DataFrame:
        """Rows = fiscal years, columns = reported metrics."""
        d = self.df[self.df.company == company]
        if d.empty:
            return pd.DataFrame()
        return d.pivot_table(index="fiscal_year", columns="metric", values="value", aggfunc="first").sort_index()

    def refs(self, company: str, year: int, metrics: list[str] | None = None) -> list[str]:
        d = self.df[(self.df.company == company) & (self.df.fiscal_year == year)]
        if metrics:
            d = d[d.metric.isin(metrics)]
        return sorted({f"{r.source_doc} §{r.section}" for r in d.itertuples()})

    def __len__(self) -> int:
        return len(self.df)

    # ------------------------------------------------------------------ persistence
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(directory / "facts.csv", index=False)
        self.all_facts.to_csv(directory / "facts_all.csv", index=False)
        pd.DataFrame(self.restatements).to_csv(directory / "restatements.csv", index=False)

    @classmethod
    def load(cls, directory: Path) -> FactStore:
        df = pd.read_csv(directory / "facts.csv")
        all_df = pd.read_csv(directory / "facts_all.csv")
        rpath = directory / "restatements.csv"
        try:
            restatements = pd.read_csv(rpath).to_dict("records") if rpath.exists() else []
        except pd.errors.EmptyDataError:
            restatements = []
        return cls(df, all_df, restatements)
