"""Annual Report Comparison System — Complete 8-Section Streamlit Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.database import AnnualReportDatabase
from modules.comparison_engine import generate_comparison_report
from modules.data_cleaner import clean_and_identify_metrics
from modules.document_classifier import AnnualReportClassifier
from modules.normalizer import normalize_metric_records
from modules.pdf_validator import REQUIRED_FILE_COUNT, validate_upload_batch
from modules.table_extractor import extract_tables_from_pdf
from modules.text_extractor import extract_text_from_pdf
from modules.visualizations import generate_all_charts
from modules.year_validator import extract_financial_year, validate_same_financial_year


if __name__ == "__main__":
    st.set_page_config(
        page_title="Annual Report Comparison System",
        page_icon="📊",
        layout="wide",
    )


@st.cache_resource(show_spinner="Loading Sentence Transformer classification model...")
def get_classifier() -> AnnualReportClassifier:
    return AnnualReportClassifier()


def _render_stage_tracker(stage_statuses: dict[str, str]) -> None:
    """Display a clean status overview for every processing stage."""
    cols = st.columns(len(stage_statuses))
    icons = {"PASS": "✅", "FAIL": "❌", "RUNNING": "⏳", "PENDING": "⚪"}
    for col, (stage, state) in zip(cols, stage_statuses.items()):
        col.metric(stage, f"{icons.get(state, '⚪')} {state}")


def main() -> None:
    st.title("📊 Annual Report Comparison System")
    st.caption(
        "End-to-end financial validation, extraction, normalization, SQLite storage, "
        "and interactive comparison across three corporate annual reports."
    )

    stage_statuses = {
        "1. Upload": "PENDING",
        "2. Validation": "PENDING",
        "3. Text": "PENDING",
        "4. Tables": "PENDING",
        "5. Clean/Norm": "PENDING",
        "6. SQLite": "PENDING",
        "7. Compare": "PENDING",
        "8. Charts": "PENDING",
    }
    tracker_placeholder = st.empty()

    # ------------------------------------------------------------------
    # Section 1: PDF Upload
    # ------------------------------------------------------------------
    st.markdown("---")
    st.header("1. PDF Upload")
    uploaded_files = st.file_uploader(
        f"Upload exactly {REQUIRED_FILE_COUNT} PDF Annual Reports (same financial year)",
        type=None,
        accept_multiple_files=True,
        help="Select 3 digital (non-scanned) corporate annual report PDFs.",
    )

    if not uploaded_files:
        with tracker_placeholder.container():
            _render_stage_tracker(stage_statuses)
        st.info(f"Please upload {REQUIRED_FILE_COUNT} PDF files to begin.")
        return

    st.subheader("Uploaded Files")
    for idx, f in enumerate(uploaded_files, start=1):
        size_kb = len(f.getvalue()) / 1024
        st.write(f"**{idx}.** `{f.name}` ({size_kb:,.1f} KB)")

    if len(uploaded_files) != REQUIRED_FILE_COUNT:
        stage_statuses["1. Upload"] = "FAIL"
        with tracker_placeholder.container():
            _render_stage_tracker(stage_statuses)
        st.error(
            f"Upload Status: Rejected — Exactly {REQUIRED_FILE_COUNT} PDF files are required, "
            f"but {len(uploaded_files)} file(s) were uploaded."
        )
        return

    stage_statuses["1. Upload"] = "PASS"
    file_payloads = [(f.name, f.getvalue()) for f in uploaded_files]

    # ------------------------------------------------------------------
    # Section 2: Validation Results
    # ------------------------------------------------------------------
    st.markdown("---")
    st.header("2. Validation Results")

    with st.spinner("Validating PDF integrity, scanned pages, financial years, and document type..."):
        batch_result = validate_upload_batch(file_payloads)

        if not batch_result["batch_valid"]:
            stage_statuses["2. Validation"] = "FAIL"
            with tracker_placeholder.container():
                _render_stage_tracker(stage_statuses)
            st.error("PDF Integrity / Scanned PDF Check Failed")
            for res in batch_result["results"]:
                with st.expander(
                    f"📄 {res.filename} — {'PASSED' if res.passed else 'FAILED'}",
                    expanded=not res.passed,
                ):
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Extension", "PDF" if res.is_valid_extension else "Invalid")
                    c2.metric("Integrity", "Valid" if res.is_valid_pdf else "Corrupted/Encrypted")
                    c3.metric("Pages", res.page_count)
                    c4.metric("Text Pages", f"{res.text_pages}/{res.pages_checked}")
                    for reason in res.rejection_reasons:
                        st.error(reason)
            return

        year_results = [
            extract_financial_year(res.extracted_sample_text, res.filename)
            for res in batch_result["results"]
        ]
        year_check = validate_same_financial_year(year_results)

        classifier = get_classifier()
        classification_results = [
            classifier.classify(res.extracted_sample_text, res.filename)
            for res in batch_result["results"]
        ]

    for pdf_res, yr_res, cls_res in zip(
        batch_result["results"], year_results, classification_results
    ):
        all_ok = pdf_res.passed and yr_res.found and cls_res.is_annual_report
        with st.expander(
            f"📄 {pdf_res.filename} — {'PASSED' if all_ok else 'FAILED'}",
            expanded=not all_ok,
        ):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Pages", pdf_res.page_count)
            c2.metric("Text Pages", f"{pdf_res.text_pages}/{pdf_res.pages_checked}")
            c3.metric("Financial Year", yr_res.canonical_year or "Not Found")
            c4.metric("Report Score", f"{cls_res.combined_score:.2f}")
            st.write(
                f"**Reporting Period Evidence:** "
                f"{', '.join(yr_res.evidence) if yr_res.evidence else 'None'}"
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

    if not year_check["same_year"]:
        stage_statuses["2. Validation"] = "FAIL"
        with tracker_placeholder.container():
            _render_stage_tracker(stage_statuses)
        st.error(f"Financial Year Check Failed: {year_check['rejection_reason']}")
        return

    if not all(c.is_annual_report for c in classification_results):
        stage_statuses["2. Validation"] = "FAIL"
        with tracker_placeholder.container():
            _render_stage_tracker(stage_statuses)
        st.error(
            "Annual Report Classification Failed: One or more PDFs were rejected as non-annual-report documents."
        )
        return

    stage_statuses["2. Validation"] = "PASS"
    common_year = year_check["common_year"]
    st.success(f"Validation Passed — Common Financial Year: **{common_year}**")

    # ------------------------------------------------------------------
    # Section 3: Text Extraction Results
    # ------------------------------------------------------------------
    st.markdown("---")
    st.header("3. Text Extraction Results")

    with st.spinner("Extracting page-wise text, company names, and financial sections..."):
        text_results = [extract_text_from_pdf(data, name) for name, data in file_payloads]

    if any(not tr.success for tr in text_results):
        stage_statuses["3. Text"] = "FAIL"
        with tracker_placeholder.container():
            _render_stage_tracker(stage_statuses)
        for tr in text_results:
            if not tr.success:
                st.error(tr.error or f"Text extraction failed for {tr.filename}")
        return

    stage_statuses["3. Text"] = "PASS"
    for tr in text_results:
        with st.expander(f"🏢 {tr.company_name} (`{tr.filename}`)", expanded=False):
            c1, c2, c3 = st.columns(3)
            c1.metric("Detected Company", tr.company_name)
            c2.metric("Reporting Year", tr.reporting_year or common_year)
            c3.metric("Total Pages", tr.total_pages)
            if tr.financial_sections:
                sec_rows = [
                    {"Section": sec, "Pages": ", ".join(map(str, pages[:10]))}
                    for sec, pages in tr.financial_sections.items()
                ]
                st.dataframe(pd.DataFrame(sec_rows), use_container_width=True, hide_index=True)
            else:
                st.warning("No standard financial section headings were detected.")

    # ------------------------------------------------------------------
    # Section 4: Extracted Financial Tables
    # ------------------------------------------------------------------
    st.markdown("---")
    st.header("4. Extracted Financial Tables")

    table_results = []
    with st.spinner("Extracting financial tables from candidate statement pages..."):
        for (name, data), tr in zip(file_payloads, text_results):
            candidate_pages: list[int] = []
            for sec_name in ("Balance Sheet", "Profit and Loss Statement", "Cash Flow Statement"):
                candidate_pages.extend(tr.financial_sections.get(sec_name, []))
            tbl_res = extract_tables_from_pdf(
                data,
                filename=name,
                target_pages=sorted(set(candidate_pages)) if candidate_pages else None,
            )
            table_results.append(tbl_res)

    stage_statuses["4. Tables"] = "PASS"
    for tr, tbl_res in zip(text_results, table_results):
        with st.expander(
            f"📋 {tr.company_name} — {tbl_res.tables_found} table(s), {len(tbl_res.rows)} row(s)",
            expanded=False,
        ):
            if tbl_res.error:
                st.error(tbl_res.error)
            elif not tbl_res.rows:
                st.warning("No structured financial table rows were detected.")
            else:
                preview_df = pd.DataFrame(
                    [
                        {
                            "Page": r.page_number,
                            "Table #": r.table_index,
                            "Raw Label": r.raw_label,
                            "Primary Value": r.primary_raw_value,
                            "Unit Context": r.unit_context or "Not detected",
                        }
                        for r in tbl_res.rows[:100]
                    ]
                )
                st.dataframe(preview_df, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # Section 5: Cleaning and Normalization Status
    # ------------------------------------------------------------------
    st.markdown("---")
    st.header("5. Cleaning and Normalization Status")

    cleaning_summaries = []
    normalized_by_company = []
    for tr, tbl_res in zip(text_results, table_results):
        summary = clean_and_identify_metrics(tbl_res.rows, tr.filename)
        norm_records = normalize_metric_records(summary.records, document_text_hint=tr.full_text)
        cleaning_summaries.append(summary)
        normalized_by_company.append(norm_records)

    stage_statuses["5. Clean/Norm"] = "PASS"
    for tr, summary, norm_records in zip(text_results, cleaning_summaries, normalized_by_company):
        with st.expander(
            f"🧹 {tr.company_name} — {summary.deduplicated_metrics} metric(s) standardized",
            expanded=False,
        ):
            c1, c2, c3 = st.columns(3)
            c1.metric("Raw Rows", summary.total_raw_rows)
            c2.metric("Matched Metrics", summary.deduplicated_metrics)
            c3.metric("Missing Metrics", len(summary.missing_metrics))
            if norm_records:
                norm_df = pd.DataFrame(
                    [
                        {
                            "Metric": r.metric_name,
                            "Original Value": r.original_value,
                            "Original Unit": r.original_unit,
                            "Normalized Value": r.normalized_value,
                            "Normalized Unit": r.normalized_unit,
                            "Page": r.source_page,
                            "Status": r.processing_status,
                        }
                        for r in norm_records
                    ]
                )
                st.dataframe(norm_df, use_container_width=True, hide_index=True)
            if summary.missing_metrics:
                st.caption("Missing (kept as null, not zero-filled): " + ", ".join(summary.missing_metrics))

    # ------------------------------------------------------------------
    # Section 6: SQLite Storage Status
    # ------------------------------------------------------------------
    st.markdown("---")
    st.header("6. SQLite Storage Status")

    db = AnnualReportDatabase()
    stored_company_names: list[str] = []
    try:
        for tr, tbl_res, summary, norm_records in zip(
            text_results, table_results, cleaning_summaries, normalized_by_company
        ):
            comp_id = db.upsert_company(
                company_name=tr.company_name,
                filename=tr.filename,
                financial_year=common_year,
                reporting_period=tr.reporting_period,
                page_count=tr.total_pages,
            )
            saved_count = db.save_metrics(
                company_id=comp_id,
                company_name=tr.company_name,
                financial_year=common_year,
                records=norm_records,
            )
            db.log_stage(
                filename=tr.filename,
                stage="Pipeline",
                status="SUCCESS",
                message=f"Stored {saved_count} metrics for {tr.company_name} ({common_year})",
                company_id=comp_id,
            )
            stored_company_names.append(tr.company_name)
        stage_statuses["6. SQLite"] = "PASS"
    except Exception as exc:
        stage_statuses["6. SQLite"] = "FAIL"
        with tracker_placeholder.container():
            _render_stage_tracker(stage_statuses)
        st.error(f"SQLite Storage Failed: {exc}")
        return

    metrics_df = db.get_metrics(financial_year=common_year, company_names=stored_company_names)
    st.success(
        f"Saved **{len(stored_company_names)}** companies and **{len(metrics_df)}** metric rows "
        f"into `{db.db_path}`."
    )
    with st.expander("View Stored SQLite Tables (Companies & Extraction_Logs)", expanded=False):
        st.subheader("Companies")
        st.dataframe(db.get_companies(common_year), use_container_width=True, hide_index=True)
        st.subheader("Recent Extraction Logs")
        st.dataframe(db.get_logs(20), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # Section 7: Financial Comparison Tables
    # ------------------------------------------------------------------
    st.markdown("---")
    st.header("7. Financial Comparison Tables")

    report = generate_comparison_report(
        metrics_df=metrics_df,
        financial_year=common_year,
        companies=stored_company_names,
    )
    stage_statuses["7. Compare"] = "PASS"

    for warn in report.warnings:
        st.warning(warn)

    tab_all, tab_rev, tab_prof, tab_ebitda, tab_bal, tab_cf, tab_trace = st.tabs(
        [
            "All Metrics",
            "Revenue",
            "Profit",
            "EBITDA",
            "Assets & Liabilities",
            "Cash Flow",
            "Source Traceability",
        ]
    )
    with tab_all:
        st.dataframe(report.master_table, use_container_width=True, hide_index=True)
    with tab_rev:
        st.dataframe(report.revenue_table, use_container_width=True, hide_index=True)
    with tab_prof:
        st.dataframe(report.profit_table, use_container_width=True, hide_index=True)
    with tab_ebitda:
        st.dataframe(report.ebitda_table, use_container_width=True, hide_index=True)
    with tab_bal:
        st.dataframe(report.assets_liabilities_table, use_container_width=True, hide_index=True)
    with tab_cf:
        st.dataframe(report.cash_flow_table, use_container_width=True, hide_index=True)
    with tab_trace:
        st.dataframe(report.traceability_table, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # Section 8: Interactive Comparison Charts
    # ------------------------------------------------------------------
    st.markdown("---")
    st.header("8. Interactive Comparison Charts")

    charts = generate_all_charts(report)
    stage_statuses["8. Charts"] = "PASS"

    with tracker_placeholder.container():
        _render_stage_tracker(stage_statuses)

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(charts["revenue"], use_container_width=True)
        st.plotly_chart(charts["ebitda"], use_container_width=True)
    with c_right:
        st.plotly_chart(charts["net_profit"], use_container_width=True)
        st.plotly_chart(charts["cash_flow"], use_container_width=True)

    st.plotly_chart(charts["assets_liabilities"], use_container_width=True)


if __name__ == "__main__":
    main()
