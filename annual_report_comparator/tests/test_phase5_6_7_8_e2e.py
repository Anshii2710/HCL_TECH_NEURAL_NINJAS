"""End-to-end tests for Phases 5, 6, 7, and 8."""

from __future__ import annotations

from pathlib import Path
import py_compile
import sys

import pandas as pd
import plotly.graph_objects as go
import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database.database import AnnualReportDatabase
from modules.comparison_engine import generate_comparison_report
from modules.data_cleaner import clean_and_identify_metrics
from modules.document_classifier import AnnualReportClassifier
from modules.normalizer import normalize_metric_records
from modules.pdf_validator import validate_upload_batch
from modules.table_extractor import extract_tables_from_pdf
from modules.text_extractor import extract_text_from_pdf
from modules.visualizations import generate_all_charts
from modules.year_validator import extract_financial_year, validate_same_financial_year


def _build_company_report_pdf(
    company_name: str,
    fy: str,
    unit_header: str,
    metrics: list[tuple[str, str]],
) -> bytes:
    """Create a realistic multi-page digital annual report PDF for end-to-end testing."""
    doc = pymupdf.open()

    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        f"{company_name}\nAnnual Report {fy}\nFor the year ended March 31, 2024\n"
        "Directors' Report: The Board of Directors presents the Annual Report.\n"
        "Independent Auditor's Report on the Standalone Financial Statements.",
        fontsize=11,
    )

    p2 = doc.new_page()
    p2.insert_text(
        (50, 45),
        f"Statement of Profit and Loss, Balance Sheet & Cash Flow Statement ({unit_header})",
        fontsize=10,
    )

    rows = [("Particulars", "FY 2023-24")] + metrics
    x_cols = [50, 320, 480]
    y_start = 70
    row_h = 22
    for r_idx, row in enumerate(rows):
        y = y_start + r_idx * row_h
        p2.draw_line((x_cols[0], y), (x_cols[-1], y))
        for c_idx, cell in enumerate(row):
            p2.insert_text((x_cols[c_idx] + 6, y + 15), cell, fontsize=9)
    y_end = y_start + len(rows) * row_h
    p2.draw_line((x_cols[0], y_end), (x_cols[-1], y_end))
    for x in x_cols:
        p2.draw_line((x, y_start), (x, y_end))

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_end_to_end_three_company_pipeline(tmp_path: Path) -> None:
    """Run all 8 phases end-to-end across three companies with mixed INR units and missing metrics."""
    pdf_a = _build_company_report_pdf(
        "Alpha Industries Limited",
        "FY 2023-24",
        "INR Crores",
        [
            ("Revenue from Operations", "10,000.00"),
            ("Total Income", "10,250.00"),
            ("EBITDA", "2,500.00"),
            ("EBIT", "2,000.00"),
            ("Net Profit", "1,400.00"),
            ("Total Assets", "18,000.00"),
            ("Total Liabilities", "7,000.00"),
            ("Shareholders' Equity", "11,000.00"),
            ("Current Assets", "6,000.00"),
            ("Current Liabilities", "3,000.00"),
            ("Operating Cash Flow", "1,900.00"),
            ("Investing Cash Flow", "(600.00)"),
            ("Financing Cash Flow", "(300.00)"),
        ],
    )
    pdf_b = _build_company_report_pdf(
        "Beta Manufacturing Ltd.",
        "FY 2023-24",
        "INR Lakhs",  # Different unit: should normalize / 100 to INR Crores
        [
            ("Revenue from Operations", "850,000.00"),  # 8,500 Crores
            ("Total Income", "870,000.00"),
            ("EBITDA", "210,000.00"),
            ("Net Profit", "110,000.00"),
            ("Total Assets", "1,500,000.00"),
            ("Total Liabilities", "600,000.00"),
            ("Shareholders' Equity", "900,000.00"),
            ("Operating Cash Flow", "150,000.00"),
            ("Investing Cash Flow", "-"),  # Missing value must stay NaN, not 0
        ],
    )
    pdf_c = _build_company_report_pdf(
        "Gamma Services Corporation",
        "FY 2023-24",
        "INR Millions",  # Different unit: should normalize / 10 to INR Crores
        [
            ("Revenue from Operations", "120,000.00"),  # 12,000 Crores
            ("Total Income", "123,000.00"),
            ("EBITDA", "30,000.00"),
            ("EBIT", "24,000.00"),
            ("Net Profit", "16,500.00"),
            ("Total Assets", "200,000.00"),
            ("Total Liabilities", "80,000.00"),
            ("Shareholders' Equity", "120,000.00"),
            ("Operating Cash Flow", "22,000.00"),
            ("Investing Cash Flow", "(5,000.00)"),
            ("Financing Cash Flow", "(2,500.00)"),
        ],
    )

    payloads = [("alpha.pdf", pdf_a), ("beta.pdf", pdf_b), ("gamma.pdf", pdf_c)]

    # Phase 1: Validation
    batch = validate_upload_batch(payloads)
    assert batch["batch_valid"] is True

    years = [extract_financial_year(r.extracted_sample_text, r.filename) for r in batch["results"]]
    year_check = validate_same_financial_year(years)
    assert year_check["same_year"] is True
    assert year_check["common_year"] == "FY 2023-24"

    classifier = AnnualReportClassifier()
    classifications = [classifier.classify(r.extracted_sample_text, r.filename) for r in batch["results"]]
    assert all(c.is_annual_report for c in classifications)

    # Phases 2, 3, 4: Extract, Clean, Normalize, Store
    db = AnnualReportDatabase(tmp_path / "e2e_annual_reports.db")
    company_names: list[str] = []

    for fname, raw_bytes in payloads:
        txt = extract_text_from_pdf(raw_bytes, fname)
        assert txt.success is True
        tbl = extract_tables_from_pdf(raw_bytes, fname)
        assert tbl.success is True
        cleaned = clean_and_identify_metrics(tbl.rows, fname)
        normalized = normalize_metric_records(cleaned.records, txt.full_text)

        cid = db.upsert_company(
            company_name=txt.company_name,
            filename=fname,
            financial_year=year_check["common_year"],
            reporting_period=txt.reporting_period,
            page_count=txt.total_pages,
        )
        db.save_metrics(cid, txt.company_name, year_check["common_year"], normalized)
        db.log_stage(fname, "E2E", "SUCCESS", "Stored", company_id=cid)
        company_names.append(txt.company_name)

    metrics_df = db.get_metrics(year_check["common_year"], company_names)

    # Phase 5: Comparison Engine
    report = generate_comparison_report(metrics_df, year_check["common_year"], company_names)
    assert len(report.companies) == 3

    rev_row = report.revenue_table[report.revenue_table["Metric"] == "Revenue"].iloc[0]
    alpha_col, beta_col, gamma_col = company_names
    assert rev_row[alpha_col] == 10000.0
    assert rev_row[beta_col] == 8500.0
    assert rev_row[gamma_col] == 12000.0

    # Missing Investing Cash Flow for Beta must remain NaN (not 0)
    inv_cf_row = report.cash_flow_table[
        report.cash_flow_table["Metric"] == "Investing Cash Flow"
    ].iloc[0]
    assert pd.isna(inv_cf_row[beta_col])
    assert inv_cf_row[alpha_col] == -600.0

    # Phase 6: Interactive Plotly Charts
    charts = generate_all_charts(report)
    assert set(charts.keys()) == {"revenue", "net_profit", "ebitda", "assets_liabilities", "cash_flow"}
    for fig in charts.values():
        assert isinstance(fig, go.Figure)
        assert fig.layout.title.text is not None


def test_app_py_compiles_cleanly() -> None:
    """Verify app.py has valid Python syntax and compiles without errors."""
    app_path = PROJECT_ROOT / "app.py"
    py_compile.compile(str(app_path), doraise=True)
