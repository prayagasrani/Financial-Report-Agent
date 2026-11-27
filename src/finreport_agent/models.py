"""Core domain objects."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


def doc_id_for(company: str, fiscal_year: int) -> str:
    return f"{company}-FY{fiscal_year}"


@dataclass
class ReportDocument:
    """One annual report, e.g. doc_id "AURR-FY2024"."""

    doc_id: str
    company: str          # ticker, e.g. "AURR"
    company_name: str
    fiscal_year: int
    title: str
    text: str             # markdown (or page-marked text for PDFs)
    unit: str = "crore"   # default currency unit declared by the report
    source_path: str = ""
    content_hash: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    """A retrievable section. Citations point at ``ref`` = "AURR-FY2024 §Risk Factors"."""

    chunk_id: str
    doc_id: str
    company: str
    fiscal_year: int
    title: str
    heading: str
    text: str
    kind: str = "text"  # "text" | "table"

    @property
    def ref(self) -> str:
        return f"{self.doc_id} §{self.heading}" if self.heading else self.doc_id

    @property
    def embedding_text(self) -> str:
        return f"{self.title}\n{self.heading}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Chunk:
        return cls(**data)


@dataclass
class Fact:
    """One extracted number, always normalised to INR crore (EPS stays in INR per share)."""

    company: str
    fiscal_year: int
    metric: str
    value: float
    unit: str
    statement: str      # "income_statement" | "balance_sheet" | "cash_flow"
    source_doc: str     # report it was read from
    section: str        # heading of the table
    label: str          # original row label, e.g. "Income from sale of power"
    report_year: int    # fiscal year of the report (a FY2024 report also shows FY2023)

    @property
    def ref(self) -> str:
        return f"{self.source_doc} §{self.section}"


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    source: str


@dataclass
class Citation:
    ref: str
    kind: str  # "section" | "report"
