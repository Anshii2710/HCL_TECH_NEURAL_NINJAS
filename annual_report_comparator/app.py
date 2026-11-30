"""Annual Report Comparison System — Streamlit Dashboard (Phase 1)."""

from __future__ import annotations

import streamlit as st

from modules.document_classifier import AnnualReportClassifier
from modules.pdf_validator import REQUIRED_FILE_COUNT, validate_upload_batch
from modules.year_validator import extract_financial_year, validate_same_financial_year


st.set_page_config(
    page_title="Annual Report Comparison System",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading Sentence Transformer classification model...")
def get_classifier() -> AnnualReportClassifier:
    return AnnualReportClassifier()


def main() -> None:
    st.title("📊 Annual Report Comparison System")
    st.caption(
        "Upload exactly three corporate annual report PDFs from the same financial year "
        "to validate, extract, normalize, store, and compare financial metrics."
    )

    st.markdown("---")
    st.header("1. PDF Upload")
    uploaded_files = st.file_uploader(
        f"Upload exactly {REQUIRED_FILE_COUNT} PDF Annual Reports (same financial year)",
        type=None,  # Accept all so extension validator can explicitly report non-PDF files.
        accept_multiple_files=True,
        help="Select 3 digital (non-scanned) corporate annual report PDFs.",
    )

    if not uploaded_files:
        st.info(f"Please upload {REQUIRED_FILE_COUNT} PDF files to begin validation.")
        return

    st.subheader("Uploaded Files")
    for idx, f in enumerate(uploaded_files, start=1):
        size_kb = len(f.getvalue()) / 1024
        st.write(f"**{idx}.** `{f.name}` ({size_kb:,.1f} KB)")

    if len(uploaded_files) != REQUIRED_FILE_COUNT:
        st.error(
            f"Upload Status: Rejected — Exactly {REQUIRED_FILE_COUNT} PDF files are required, "
            f"but {len(uploaded_files)} file(s) were uploaded."
        )
        return

    st.success(f"Upload Status: {REQUIRED_FILE_COUNT} files received. Running validation checks...")

    # Read bytes once
    file_payloads = [(f.name, f.getvalue()) for f in uploaded_files]

    st.markdown("---")
    st.header("2. Validation Results")

    with st.spinner("Validating PDF integrity, scanned pages, financial years, and document type..."):
        batch_result = validate_upload_batch(file_payloads)

        if not batch_result["batch_valid"]:
            st.error("PDF Integrity / Scanned PDF Check Failed")
            for res in batch_result["results"]:
                with st.expander(f"📄 {res.filename} — {'PASSED' if res.passed else 'FAILED'}", expanded=not res.passed):
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Extension", "PDF" if res.is_valid_extension else "Invalid")
                    col2.metric("Integrity", "Valid" if res.is_valid_pdf else "Corrupted/Encrypted")
                    col3.metric("Pages", res.page_count)
                    col4.metric("Text Pages", f"{res.text_pages}/{res.pages_checked}")
                    for reason in res.rejection_reasons:
                        st.error(reason)
            return

        # Step 2B: Same Financial Year Check
        year_results = [
            extract_financial_year(res.extracted_sample_text, res.filename)
            for res in batch_result["results"]
        ]
        year_check = validate_same_financial_year(year_results)

        # Step 2C: Annual Report Classification (Keywords + Sentence Transformers)
        classifier = get_classifier()
        classification_results = [
            classifier.classify(res.extracted_sample_text, res.filename)
            for res in batch_result["results"]
        ]

    # Display per-file validation cards
    for pdf_res, yr_res, cls_res in zip(
        batch_result["results"], year_results, classification_results
    ):
        all_ok = pdf_res.passed and yr_res.found and cls_res.is_annual_report
        status_label = "PASSED" if all_ok else "FAILED"
        with st.expander(f"📄 {pdf_res.filename} — {status_label}", expanded=not all_ok):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Pages", pdf_res.page_count)
            c2.metric("Text Pages", f"{pdf_res.text_pages}/{pdf_res.pages_checked}")
            c3.metric("Financial Year", yr_res.canonical_year or "Not Found")
            c4.metric("Report Score", f"{cls_res.combined_score:.2f}")

            st.write(
                f"**Reporting Period Evidence:** {', '.join(yr_res.evidence) if yr_res.evidence else 'None'}"
            )
            st.write(
                f"**Keyword Score:** `{cls_res.keyword_score:.2f}` | "
                f"**Semantic Score:** `{cls_res.semantic_score:.2f}` "
                f"(`{cls_res.embedding_backend}`)"
            )
            st.write(
                f"**Matched Keywords ({len(cls_res.matched_keywords)}):** "
                f"{', '.join(cls_res.matched_keywords) if cls_res.matched_keywords else 'None'}"
            )
            if cls_res.rejection_reason:
                st.error(cls_res.rejection_reason)

    # Overall Phase 1 gate
    all_classified = all(c.is_annual_report for c in classification_results)
    if not year_check["same_year"]:
        st.error(f"Financial Year Check Failed: {year_check['rejection_reason']}")
        return

    if not all_classified:
        st.error(
            "Annual Report Classification Failed: One or more uploaded PDFs were rejected "
            "as non-annual-report documents."
        )
        return

    st.success(
        f"All Phase 1 Validation Checks Passed! Common Financial Year: **{year_check['common_year']}**"
    )
    st.info(
        "Next Phases (2–7): Text & table extraction, data cleaning & normalization, SQLite storage, "
        "comparison engine, and interactive Plotly charts will plug in here."
    )


if __name__ == "__main__":
    main()
