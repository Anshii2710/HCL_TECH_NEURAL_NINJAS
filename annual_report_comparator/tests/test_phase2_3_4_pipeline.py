"""Unit tests for Phases 2, 3, and 4: extraction, cleaning, normalization, and SQLite storage."""

from __future__ import annotations

from pathlib import Path
import sys

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database.database import AnnualReportDatabase
from modules.data_cleaner import (
    clean_and_identify_metrics,
    parse_financial_number,
    standardize_metric_name,
)
from modules.normalizer import (
    TARGET_UNIT,
    detect_currency_and_unit,
    normalize_metric_records,
    normalize_value,
)
from modules.table_extractor import ExtractedTableRow, extract_tables_from_pdf
from modules.text_extractor import extract_text_from_pdf


def _build_sample_annual_report_pdf(company_name: str, fy: str, unit_header: str) -> bytes:
    """Create a multi-page digital PDF with cover text and drawn financial tables."""
    doc = pymupdf.open()

    # Page 1: Cover & Directors' Report
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        f"{company_name}\nAnnual Report {fy}\nFor the year ended March 31, 2024\n"
        "Directors' Report and Independent Auditor's Report",
        fontsize=12,
    )

    # Page 2: Drawn financial table (Profit & Loss + Balance Sheet + Cash Flow)
    p2 = doc.new_page()
    p2.insert_text(
        (50, 45),
        f"Statement of Profit and Loss & Balance Sheet ({unit_header})",
        fontsize=11,
    )

    rows = [
        ("Particulars", "FY 2023-24", "FY 2022-23"),
        ("Revenue from Operations", "12,500.50", "11,000.00"),
        ("Total Income", "12,800.00", "11,250.00"),
        ("EBITDA", "3,200.00", "2,800.00"),
        ("Net Profit", "1,850.25", "1,500.00"),
        ("Total Assets", "25,000.00", "22,000.00"),
        ("Total Liabilities", "10,000.00", "9,000.00"),
        ("Shareholders' Equity", "15,000.00", "13,000.00"),
        ("Operating Cash Flow", "2,400.00", "2,100.00"),
        ("Investing Cash Flow", "(950.00)", "(800.00)"),
        ("Financing Cash Flow", "-", "(400.00)"),
    ]

    x_cols = [50, 280, 400, 520]
    y_start = 70
    row_h = 24
    for r_idx, row in enumerate(rows):
        y = y_start + r_idx * row_h
        p2.draw_line((x_cols[0], y), (x_cols[-1], y))
        for c_idx, cell in enumerate(row):
            p2.insert_text((x_cols[c_idx] + 6, y + 16), cell, fontsize=9)
    y_end = y_start + len(rows) * row_h
    p2.draw_line((x_cols[0], y_end), (x_cols[-1], y_end))
    for x in x_cols:
        p2.draw_line((x, y_start), (x, y_end))

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_text_extraction_extracts_company_year_and_sections() -> None:
    pdf_bytes = _build_sample_annual_report_pdf("Apex Technologies Limited", "FY 2023-24", "INR Crores")
    res = extract_text_from_pdf(pdf_bytes, "apex_2024.pdf")
    assert res.success is True
    assert "Apex Technologies Limited" in res.company_name
    assert res.reporting_year == "FY 2023-24"
    assert res.total_pages == 2
    assert "Directors' Report" in res.financial_sections
    assert "Profit and Loss Statement" in res.financial_sections
    assert 2 in res.financial_sections["Balance Sheet"]


def test_table_extraction_preserves_rows_and_page_numbers() -> None:
    pdf_bytes = _build_sample_annual_report_pdf("Apex Technologies Limited", "FY 2023-24", "INR Crores")
    tbl_res = extract_tables_from_pdf(pdf_bytes, "apex_2024.pdf")
    assert tbl_res.success is True
    assert tbl_res.tables_found >= 1
    labels = [r.raw_label for r in tbl_res.rows]
    assert any("Revenue from Operations" in lbl for lbl in labels)
    assert all(r.page_number == 2 for r in tbl_res.rows)
    assert all("Crores" in (r.unit_context or "") for r in tbl_res.rows)


def test_data_cleaner_handles_negatives_synonyms_and_missing_values() -> None:
    assert standardize_metric_name("Revenue from Operations (a)*") == "Revenue"
    assert standardize_metric_name("Profit After Tax") == "Net Profit"
    assert standardize_metric_name("Non-Current Assets") is None
    assert standardize_metric_name("Current Assets") == "Current Assets"

    assert parse_financial_number("(1,250.50)") == (-1250.50, "valid")
    assert parse_financial_number("₹ 3,200.00") == (3200.0, "valid")
    # Missing values must NEVER become 0.0
    assert parse_financial_number("-") == (None, "missing_value")
    assert parse_financial_number("Nil") == (None, "missing_value")
    assert parse_financial_number(None) == (None, "missing_value")

    raw_rows = [
        ExtractedTableRow("a.pdf", 2, 1, "Revenue from Operations", ["12,500.50"], "12,500.50", "INR Crores"),
        ExtractedTableRow("a.pdf", 3, 1, "Net Sales", ["9,999.00"], "9,999.00", "INR Crores"),  # duplicate
        ExtractedTableRow("a.pdf", 2, 1, "Investing Cash Flow", ["(950.00)"], "(950.00)", "INR Crores"),
        ExtractedTableRow("a.pdf", 2, 1, "Financing Cash Flow", ["-"], "-", "INR Crores"),
    ]
    summary = clean_and_identify_metrics(raw_rows, "a.pdf")
    by_name = {r.metric_name: r for r in summary.records}
    assert by_name["Revenue"].cleaned_value == 12500.50  # kept primary occurrence
    assert by_name["Investing Cash Flow"].cleaned_value == -950.0
    assert by_name["Financing Cash Flow"].cleaned_value is None
    assert "Financing Cash Flow" in summary.missing_metrics


def test_normalizer_converts_inr_units_and_skips_unsupported_currencies() -> None:
    assert detect_currency_and_unit("INR in Lakhs") == ("INR", "Lakhs")
    assert detect_currency_and_unit("USD Millions") == ("USD", "Millions")

    assert normalize_value(500.0, "INR", "Lakhs") == (5.0, TARGET_UNIT, "normalized")
    assert normalize_value(200.0, "INR", "Millions") == (20.0, TARGET_UNIT, "normalized")
    assert normalize_value(2.0, "INR", "Billions") == (200.0, TARGET_UNIT, "normalized")
    assert normalize_value(100.0, "USD", "Millions") == (None, "USD Millions", "unsupported_currency")


def test_sqlite_database_roundtrip(tmp_path: Path) -> None:
    db = AnnualReportDatabase(tmp_path / "test_annual_reports.db")
    pdf_bytes = _build_sample_annual_report_pdf("Apex Technologies Limited", "FY 2023-24", "INR Lakhs")

    txt = extract_text_from_pdf(pdf_bytes, "apex.pdf")
    tbl = extract_tables_from_pdf(pdf_bytes, "apex.pdf")
    cleaned = clean_and_identify_metrics(tbl.rows, "apex.pdf")
    normalized = normalize_metric_records(cleaned.records, txt.full_text)

    company_id = db.upsert_company(
        company_name=txt.company_name,
        filename=txt.filename,
        financial_year=txt.reporting_year or "FY 2023-24",
        reporting_period=txt.reporting_period,
        page_count=txt.total_pages,
    )
    saved_count = db.save_metrics(
        company_id=company_id,
        company_name=txt.company_name,
        financial_year=txt.reporting_year or "FY 2023-24",
        records=normalized,
    )
    db.log_stage("apex.pdf", "Phase 4", "SUCCESS", f"Saved {saved_count} metrics", company_id=company_id)

    companies_df = db.get_companies("FY 2023-24")
    metrics_df = db.get_metrics("FY 2023-24")
    logs_df = db.get_logs()

    assert len(companies_df) == 1
    assert saved_count >= 9
    rev_row = metrics_df[metrics_df["metric_name"] == "Revenue"].iloc[0]
    # 12,500.50 Lakhs -> 125.005 Crores
    assert rev_row["original_value"] == 12500.5
    assert rev_row["normalized_value"] == 125.005
    assert rev_row["normalized_unit"] == "INR Crores"
    assert rev_row["source_page"] == 2
    assert len(logs_df) == 1
