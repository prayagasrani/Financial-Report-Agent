"""Question understanding: which companies, which years, which metrics, what intent.

Deterministic first (fast, testable, works offline); an LLM can refine the
intent when the rules are unsure. Intents decide which tools run:

  numeric     "What was Aurora's net profit in FY2024?"
  comparison  "Compare EBITDA margins of all three companies"
  trend       "How has Bharat's debt changed over the years?"  /  "Any red flags for Cobalt?"
  narrative   "What are the key risks for Aurora?"
  mixed       "Why did Aurora's profit fall in FY2024?"  (numbers + management commentary)
  report      "Generate a report on Cobalt"
  quality     "Were any figures restated?"
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from finreport_agent.extraction.metrics import metrics_in_question

INTENTS = ("numeric", "comparison", "trend", "narrative", "mixed", "report", "quality")

_REPORT = re.compile(r"\b(generate|create|write|prepare|make)\b.*\breport\b|\b(analy[sz]e|overview of|summari[sz]e)\b", re.I)
_QUALITY = re.compile(r"restat|inconsisten|discrepan|mismatch|data quality|accounting (error|identity)|misstat|"
                      r"claims? (vs|versus|match)", re.I)
_TREND = re.compile(r"\btrends?\b|over (the )?(years|time|period)|\bcagr\b|trajector|since fy|improv|deteriorat|"
                    r"red flags?|warning signs?|concerns?|\bhealth\b|changed? over|history", re.I)
_COMPARE = re.compile(r"\bcompare\b|comparison|\bvs\.?\b|versus|which (company|one|firm)|highest|lowest|\bbest\b|"
                      r"\bworst\b|\brank|more profitable|better|among|across (the )?companies|peers?", re.I)
_WHY = re.compile(r"\bwhy\b|reason|driv(e|er|en|ing)|because|explain|cause", re.I)
_NARRATIVE = re.compile(r"\brisks?\b|strateg|outlook|guidance|plan|business|operat(es|ions) in|management (say|comment)|"
                        r"chairman|segment|customers?|competition|expansion|capacity", re.I)
_FOLLOWUP = re.compile(r"\b(its|their|it|they|them|same company|that company)\b", re.I)
_ALL_YEARS = re.compile(r"over (the )?(years|time|period)|all years|each year|every year|last (three|3) years|trend", re.I)
_LATEST = re.compile(r"latest|most recent|current|this year|last year", re.I)
_FY_RE = re.compile(r"\bFY\s?'?(\d{2}|\d{4})\b|\b(20\d{2})\s*-\s*(\d{2})\b|\b(20\d{2})\b", re.I)


@dataclass
class ParsedQuery:
    question: str
    intent: str
    companies: list[str] = field(default_factory=list)
    years: list[int] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    used_memory: bool = False
    search_query: str = ""  # question without company names: the metadata filter already handles them

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def find_years(text: str) -> list[int]:
    years: list[int] = []
    for m in _FY_RE.finditer(text):
        if m.group(1):
            y = int(m.group(1))
            y = y + 2000 if y < 100 else y
        elif m.group(2):
            y = 2000 + int(m.group(3))
        else:
            y = int(m.group(4))
        if 1990 <= y <= 2100 and y not in years:
            years.append(y)
    return sorted(years)


class QueryParser:
    def __init__(self, companies: dict[str, dict], available_years: list[int], llm=None):
        """companies: ticker -> {"name": ..., "aliases": [...]}"""
        self.companies = companies
        self.available_years = sorted(available_years)
        self.llm = llm
        self._patterns: list[tuple[re.Pattern, str]] = []
        for ticker, info in companies.items():
            names = {ticker, info.get("name", ""), *info.get("aliases", [])}
            for n in sorted((n for n in names if n), key=len, reverse=True):
                self._patterns.append((re.compile(rf"\b{re.escape(n)}(?:'s)?\b", re.I), ticker))

    def find_companies(self, text: str) -> list[str]:
        hits: list[tuple[int, str]] = []
        for pattern, ticker in self._patterns:
            m = pattern.search(text)
            if m:
                hits.append((m.start(), ticker))
        out: list[str] = []
        for _, t in sorted(hits):
            if t not in out:
                out.append(t)
        return out

    def parse(self, question: str, last_companies: list[str] | None = None) -> ParsedQuery:
        companies = self.find_companies(question)
        used_memory = False
        if not companies and last_companies and _FOLLOWUP.search(question):
            companies, used_memory = list(last_companies), True
        metrics = metrics_in_question(question)
        intent = self._intent(question, companies, metrics)
        if intent == "comparison" and len(companies) < 2:
            companies = companies + [c for c in self.companies if c not in companies]

        years = [y for y in find_years(question) if not self.available_years or y in self.available_years]
        if not years and self.available_years:
            if intent in ("trend", "report", "quality") or _ALL_YEARS.search(question):
                years = list(self.available_years)
            elif intent == "mixed" and metrics:
                years = self.available_years[-2:]  # explaining a change needs the prior year too
            else:
                years = [self.available_years[-1]]
        elif len(years) == 1 and intent == "trend":
            years = [y for y in self.available_years if y <= years[0]]
        return ParsedQuery(question, intent, companies, years, metrics, used_memory, self.strip_entities(question))

    def strip_entities(self, text: str) -> str:
        for pattern, _ in self._patterns:
            text = pattern.sub(" ", text)
        return re.sub(r"\s+", " ", _FY_RE.sub(" ", text)).strip()

    def _intent(self, q: str, companies: list[str], metrics: list[str]) -> str:
        if _REPORT.search(q):
            return "report"
        if _QUALITY.search(q):
            return "quality"
        if _COMPARE.search(q) or len(companies) >= 2:
            return "comparison"
        if _TREND.search(q):
            return "trend"
        if _WHY.search(q) and metrics:
            return "mixed"
        if metrics and not _NARRATIVE.search(q):
            return "numeric"
        if _NARRATIVE.search(q) or _WHY.search(q):
            return "narrative"
        if metrics:
            return "numeric"
        if self.llm is not None:
            try:
                raw = self.llm.complete(
                    f"Classify this question about company annual reports into one of {', '.join(INTENTS)}. "
                    f"Answer with one word.\n\nQuestion: {q}", max_tokens=10).strip().lower()
                if raw in INTENTS:
                    return raw
            except Exception:  # noqa: BLE001 - rules already gave a safe default
                pass
        return "narrative"
