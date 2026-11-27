"""End-to-end PDF ingestion: render a sample report to a real PDF, then parse it back."""

from pathlib import Path

import pytest

pytest.importorskip("pypdf")
matplotlib = pytest.importorskip("matplotlib")

from finreport_agent.extraction.extractor import extract_facts  # noqa: E402
from finreport_agent.ingestion.loader import load_reports  # noqa: E402


def _render_pdf(md_path: Path, out: Path, lines_per_page: int = 45) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    body = md_path.read_text(encoding="utf-8").split("---", 2)[2]
    lines = ["   ".join(c.strip() for c in ln.strip("|").split("|")) if ln.startswith("|") else ln
             for ln in body.splitlines() if not ln.startswith("|---")]
    with PdfPages(out) as pp:
        for i in range(0, len(lines), lines_per_page):
            fig = plt.figure(figsize=(8.27, 11.69))
            for j, ln in enumerate(lines[i:i + lines_per_page]):
                fig.text(0.05, 0.96 - j * 0.02, ln.replace("₹", "Rs"), fontsize=7)
            pp.savefig(fig)
            plt.close(fig)


def test_pdf_report_extracts_all_statement_values(tmp_path, sample_dir):
    reports = tmp_path / "reports"
    reports.mkdir()
    # 45 lines per page splits the cash-flow table across a page break on purpose.
    _render_pdf(sample_dir / "reports" / "AURR_FY2024.md", reports / "AURR_FY2024.pdf")
    (tmp_path / "companies.json").write_text((sample_dir / "companies.json").read_text(encoding="utf-8"),
                                             encoding="utf-8")
    [doc] = load_reports(tmp_path)
    assert doc.doc_id == "AURR-FY2024" and doc.metadata["format"] == "pdf" and "## Page 2" in doc.text
    result = extract_facts(doc)
    got = {(f.fiscal_year, f.metric): f.value for f in result.facts}
    assert len(got) == 38 and result.unmapped_labels == []
    assert got[(2024, "net_profit")] == 435.8 and got[(2024, "capex")] == 780.0
