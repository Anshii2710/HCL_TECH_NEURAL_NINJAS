"""Unified Streamlit Application: Annual Report Comparison + Question Answering."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from unified_paths import COMPARATOR_DIR, QA_DIR, configure_sys_path, load_subapp

configure_sys_path()

st.set_page_config(
    page_title="Annual Report Intelligence Suite",
    page_icon="📊",
    layout="wide",
)


def _render_sync_for_qa() -> None:
    """Bridge Annual Report PDFs into the Question Answering index."""
    from modules.text_extractor import extract_text_from_pdf
    from modules.year_validator import extract_financial_year
    from qa.config import DATA_DIR, PDF_DIR
    from qa.pipeline import ingest

    st.title("🔗 Upload & Index Annual Reports for QA")
    st.caption(
        "Upload PDFs here to auto-detect company names and fiscal years using the "
        "Comparator's extractors and build the Hybrid BM25 + ChromaDB index for Question Answering."
    )

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = PDF_DIR.parent / "manifest.json"

    uploaded = st.file_uploader(
        "Upload Annual Report PDFs to index for QA",
        type=["pdf"],
        accept_multiple_files=True,
        key="unified_qa_uploader",
    )

    existing_pdfs = sorted(p.name for p in PDF_DIR.glob("*.pdf"))
    if existing_pdfs:
        st.info(f"Existing PDFs in `{PDF_DIR}`: {', '.join(existing_pdfs)}")

    if not uploaded and not existing_pdfs:
        st.warning("Upload one or more PDF files above to prepare the QA index.")
        return

    entries: list[dict[str, str]] = []
    if uploaded:
        st.subheader("Detected Metadata (Editable)")
        for idx, file_obj in enumerate(uploaded):
            raw_bytes = file_obj.getvalue()
            safe_name = Path(file_obj.name).name
            text_res = extract_text_from_pdf(raw_bytes, safe_name)
            year_res = extract_financial_year(text_res.full_text[:25000], safe_name)

            c1, c2, c3, c4 = st.columns(4)
            c1.text_input("Filename", value=safe_name, disabled=True, key=f"fn_{idx}")
            company = c2.text_input(
                "Company Name",
                value=text_res.company_name or Path(safe_name).stem,
                key=f"co_{idx}",
            )
            report = c3.text_input(
                "Report Name",
                value="Annual Report",
                key=f"rp_{idx}",
            )
            fiscal_year = c4.text_input(
                "Fiscal Year",
                value=year_res.canonical_year or "2025-26",
                key=f"fy_{idx}",
            )
            entries.append(
                {
                    "filename": safe_name,
                    "company_name": company.strip(),
                    "report_name": report.strip(),
                    "fiscal_year": fiscal_year.strip(),
                }
            )

        if st.button("Save PDFs & Build QA Index", type="primary"):
            with st.spinner("Saving PDFs, chunking pages, and indexing into BM25 + ChromaDB..."):
                for file_obj in uploaded:
                    dest = PDF_DIR / Path(file_obj.name).name
                    dest.write_bytes(file_obj.getvalue())
                manifest_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
                chunks = ingest(manifest_path)
            st.success(
                f"Indexed **{len(chunks)}** chunks across **{len(entries)}** PDF(s). "
                "Switch to **Question Answering (RAG)** in the sidebar to ask questions."
            )


def main() -> None:
    with st.sidebar:
        st.title("🧭 Navigation")
        mode = st.radio(
            "Select Workspace",
            [
                "📊 Annual Report Comparison",
                "🔍 Question Answering (RAG)",
                "🔗 Index PDFs for QA",
            ],
            key="unified_nav_mode",
        )
        st.markdown("---")

    if mode == "📊 Annual Report Comparison":
        comparator_app = load_subapp("comparator_app", COMPARATOR_DIR / "app.py")
        comparator_app.main()
    elif mode == "🔍 Question Answering (RAG)":
        qa_app = load_subapp("qa_app", QA_DIR / "app.py")
        qa_app.main()
    else:
        _render_sync_for_qa()


if __name__ == "__main__":
    main()
