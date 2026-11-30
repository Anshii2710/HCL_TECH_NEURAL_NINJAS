"""Unit tests for Phase 1: PDF upload, validation, year check, and document classification."""

from __future__ import annotations

from pathlib import Path
import sys

import fitz
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.document_classifier import AnnualReportClassifier
from modules.pdf_validator import (
    detect_scanned_pdf,
    validate_extension,
    validate_pdf_integrity,
    validate_upload_batch,
)
from modules.year_validator import extract_financial_year, validate_same_financial_year


def _make_text_pdf(pages: list[str]) -> bytes:
    """Create an in-memory digital PDF with the provided page texts."""
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_blank_pdf(num_pages: int = 3) -> bytes:
    """Create an in-memory PDF with blank pages (simulating image-only/scanned pages with no text layer)."""
    doc = fitz.open()
    for _ in range(num_pages):
        doc.new_page()
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _sample_annual_report_text(company: str, fy_text: str) -> str:
    return (
        f"{company} Annual Report {fy_text}\n"
        f"For the Financial Year ended March 31, 2024 ({fy_text}).\n"
        "Directors' Report and Board's Report: The Board of Directors is pleased to present "
        "the Annual Report together with the audited financial statements.\n"
        "Independent Auditor's Report: We have audited the accompanying Balance Sheet, "
        "Statement of Profit and Loss, and Cash Flow Statement of the Company.\n"
        "Revenue from operations, Total Income, EBITDA, Net Profit, Total Assets, "
        "Total Liabilities, and Shareholders' Equity are reported in INR Crores."
    )


def test_validate_extension() -> None:
    assert validate_extension("report.pdf") is True
    assert validate_extension("REPORT.PDF") is True
    assert validate_extension("report.docx") is False
    assert validate_extension("") is False


def test_validate_pdf_integrity_rejects_corrupted_and_empty() -> None:
    ok_empty, _, _, err_empty = validate_pdf_integrity(b"", "empty.pdf")
    assert ok_empty is False
    assert "empty" in (err_empty or "").lower()

    ok_bad, _, _, err_bad = validate_pdf_integrity(b"not a pdf at all", "bad.pdf")
    assert ok_bad is False
    assert err_bad is not None


def test_detect_scanned_pdf_distinguishes_digital_vs_blank() -> None:
    digital_pdf = _make_text_pdf([_sample_annual_report_text("Alpha Ltd", "FY 2023-24")] * 2)
    digital_res = detect_scanned_pdf(digital_pdf)
    assert digital_res["is_scanned"] is False
    assert digital_res["text_pages"] == 2

    scanned_pdf = _make_blank_pdf(3)
    scanned_res = detect_scanned_pdf(scanned_pdf)
    assert scanned_res["is_scanned"] is True
    assert scanned_res["text_pages"] == 0


def test_validate_upload_batch_requires_exactly_three_valid_pdfs() -> None:
    pdf1 = _make_text_pdf([_sample_annual_report_text("Alpha Ltd", "FY 2023-24")])
    pdf2 = _make_text_pdf([_sample_annual_report_text("Beta Ltd", "FY 2023-24")])
    pdf3 = _make_text_pdf([_sample_annual_report_text("Gamma Ltd", "FY 2023-24")])

    too_few = validate_upload_batch([("a.pdf", pdf1), ("b.pdf", pdf2)])
    assert too_few["batch_valid"] is False
    assert "Exactly 3" in too_few["errors"][0]

    valid_three = validate_upload_batch([("a.pdf", pdf1), ("b.pdf", pdf2), ("c.pdf", pdf3)])
    assert valid_three["batch_valid"] is True
    assert valid_three["errors"] == []


def test_year_extraction_and_matching() -> None:
    y1 = extract_financial_year("Annual Report 2023-24 for the year ended March 31, 2024", "a.pdf")
    y2 = extract_financial_year("Financial Year 2023-2024 Standalone Statements", "b.pdf")
    y3 = extract_financial_year("FY2023-24 Integrated Annual Report", "c.pdf")
    y_mismatch = extract_financial_year("Annual Report FY 2022-23", "d.pdf")

    assert y1.canonical_year == "FY 2023-24"
    assert y2.canonical_year == "FY 2023-24"
    assert y3.canonical_year == "FY 2023-24"
    assert y_mismatch.canonical_year == "FY 2022-23"

    match_res = validate_same_financial_year([y1, y2, y3])
    assert match_res["same_year"] is True
    assert match_res["common_year"] == "FY 2023-24"

    mismatch_res = validate_same_financial_year([y1, y2, y_mismatch])
    assert mismatch_res["same_year"] is False
    assert "do not match" in (mismatch_res["rejection_reason"] or "").lower()


def test_document_classifier_accepts_annual_report_and_rejects_random_doc() -> None:
    classifier = AnnualReportClassifier()
    ar_text = _sample_annual_report_text("Alpha Corp", "FY 2023-24")
    ar_res = classifier.classify(ar_text, "alpha_ar.pdf")
    assert ar_res.is_annual_report is True
    assert ar_res.keyword_score > 0.5
    assert ar_res.combined_score >= classifier.combined_threshold

    random_text = (
        "Classic Chocolate Chip Cookie Recipe. Preheat oven to 350 degrees F. "
        "Mix flour, sugar, butter, eggs, and chocolate chips in a large bowl. "
        "Bake for 10 to 12 minutes until golden brown."
    )
    rand_res = classifier.classify(random_text, "recipe.pdf")
    assert rand_res.is_annual_report is False
    assert rand_res.rejection_reason is not None
