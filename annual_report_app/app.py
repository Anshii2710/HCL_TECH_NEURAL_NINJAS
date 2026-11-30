"""Annual report validation, evidence retrieval and comparison dashboard."""
from __future__ import annotations

import hashlib
import re
import tempfile
from pathlib import Path

import fitz
import pandas as pd
import streamlit as st

from modules.pdf_validator import validate_upload_batch
from modules.year_validator import extract_financial_year, validate_same_financial_year
from modules.document_classifier import AnnualReportClassifier
from modules.metrics import extract_revenue
from qa.chunker import chunk_pages
from qa.ingestion import clean_text

st.set_page_config(page_title="Annual report comparison", page_icon="📊", layout="wide")


@st.cache_data(show_spinner=False)
def validate_reports(files):
    batch = validate_upload_batch(files)
    years = [extract_financial_year(r.extracted_sample_text, r.filename) for r in batch["results"]]
    return batch, years, validate_same_financial_year(years)


@st.cache_resource(show_spinner=False)
def embedding_model():
    from qa.embeddings import Embedder
    return Embedder()


@st.cache_resource(show_spinner=False)
def reranker_model():
    from qa.reranker import CrossEncoderReranker
    return CrossEncoderReranker()


@st.cache_resource(show_spinner=False)
def answer_model():
    from qa.answer import LocalAnswerer
    return LocalAnswerer()


def build_index(files, companies, year, directory, progress=None):
    from qa.store import ChromaStore
    from qa.retrieval import HybridRetriever
    chunks = []
    for i, ((filename, data), company) in enumerate(zip(files, companies)):
        with fitz.open(stream=data, filetype="pdf") as pdf:
            pages = []
            for page in pdf:
                text = clean_text(page.get_text("text", sort=True))
                if text:
                    pages.append(dict(text=text, company_name=company, report_name=filename,
                                      fiscal_year=year, page_number=page.number + 1, section_name=""))
            chunks.extend(chunk_pages(pages))
        if progress:
            progress((i + 1) / 4, text=f"Extracted {filename}")
    if not chunks:
        raise ValueError("No extractable text was found.")
    store = ChromaStore(directory, embedding_model())
    store.add(chunks)
    if progress:
        progress(1.0, text=f"Indexed {len(chunks)} passages")
    return HybridRetriever(chunks, store), len(chunks)


def report_signature(files, companies):
    digest = hashlib.sha256()
    for (name, data), company in zip(files, companies):
        digest.update(name.encode("utf-8"))
        digest.update(company.encode("utf-8"))
        digest.update(hashlib.sha256(data).digest())
    return digest.hexdigest()


st.title("📊 Annual report comparison")
st.caption("Upload three annual reports, compare verified figures, and find supporting passages.")
uploaded = st.file_uploader("Upload three annual report PDFs", type=["pdf"], accept_multiple_files=True)
if len(uploaded) != 3:
    st.info("Upload exactly three machine-readable annual report PDFs to begin.")
    st.stop()

files = tuple((item.name, item.getvalue()) for item in uploaded)
with st.spinner("Checking PDF integrity, text and reporting periods..."):
    batch, years, year_check = validate_reports(files)
if not batch["batch_valid"]:
    for error in batch["errors"]:
        st.error(error)
    st.stop()

st.subheader("Report details")
cols = st.columns(3)
companies = []
for i, (col, item, result, year) in enumerate(zip(cols, uploaded, batch["results"], years)):
    with col:
        st.write(f"**{item.name}**")
        st.caption(f"{result.page_count} pages · detected {year.canonical_year or 'year unavailable'}")
        default = Path(item.name).stem.split("_")[0].replace("-", " ").title()
        companies.append(st.text_input("Company name", value=default, key=f"company_{i}"))

if not all(name.strip() for name in companies) or len({name.strip().casefold() for name in companies}) != 3:
    st.warning("Enter a different company name for each report.")
    st.stop()
if not year_check["same_year"]:
    st.warning(year_check["rejection_reason"])
year = st.text_input("Reporting period for comparison", value=year_check.get("common_year") or "")
if not year.strip():
    st.info("Enter the reporting period after checking the reports.")
    st.stop()
st.success("The uploaded PDFs are readable. Check the company names and reporting period before comparing figures.")
signature = report_signature(files, companies) + year

st.subheader("Comparison chart")
st.caption("Extract consolidated revenue from operations from each annual report.")
if st.button("Extract and compare revenue"):
    year_match = re.fullmatch(r"\s*(?:FY\s*)?(20\d{2})\s*[-–/]\s*(\d{2}|\d{4})\s*", year, re.I)
    if not year_match or not year_check["same_year"] or year.strip() != year_check["common_year"]:
        st.error("The chart requires the same detected fiscal year in all three reports. Check the reporting period.")
    else:
        start = int(year_match.group(1))
        end_part = year_match.group(2)
        fiscal_end = int(end_part) if len(end_part) == 4 else (start // 100) * 100 + int(end_part)
        if fiscal_end != start + 1:
            st.error("The reporting period must span consecutive years.")
        else:
            results = []
            with st.spinner("Finding consolidated statements in all three PDFs..."):
                for (filename, data), company in zip(files, companies):
                    candidate, error = extract_revenue(data, fiscal_end)
                    if error:
                        st.warning(f"{company}: {error} No value was plotted for this report.")
                    else:
                        results.append({"Company": company, "Revenue (crore)": candidate["value"],
                                        "Report": filename, "PDF page": candidate["page_number"],
                                        "Extracted row": candidate["source_row"]})
            if len(results) == 3:
                st.session_state["chart_result"] = (signature, pd.DataFrame(results), year)
            else:
                st.session_state.pop("chart_result", None)
                st.info("A comparison needs an unambiguous result from every report. Review the cited statements manually.")
if st.session_state.get("chart_result") and st.session_state["chart_result"][0] == signature:
    _, table, saved_year = st.session_state["chart_result"]
    st.bar_chart(table.set_index("Company")["Revenue (crore)"])
    st.caption(f"Revenue from operations · crore · consolidated · {saved_year}. Verify currency and extracted values on the cited pages.")
    st.dataframe(table, use_container_width=True, hide_index=True)

st.subheader("Ask the reports")
st.caption("The local model selects a supporting passage and cites its report page. Verify important figures in the PDF.")
if st.session_state.get("report_signature") != signature:
    for key in ("retriever", "report_signature", "chunk_count"):
        st.session_state.pop(key, None)
if st.button("Build report index"):
    progress = st.progress(0, text="Preparing reports")
    try:
        folder = tempfile.mkdtemp(prefix="annual_report_index_")
        retriever, count = build_index(files, tuple(name.strip() for name in companies), year, folder, progress.progress)
        st.session_state.update(retriever=retriever, report_signature=signature, chunk_count=count)
        st.success(f"Indexed {count} passages from the three selected reports.")
    except Exception as exc:
        st.error(f"Could not build the index: {exc}")

if "retriever" in st.session_state:
    st.caption(f"Index ready: {st.session_state['chunk_count']} passages.")
    query = st.text_input("Question or search phrase")
    company_filter = st.selectbox("Search reports", ["All companies"] + companies)
    rerank = st.checkbox("Rerank with a cross encoder", value=True)
    if st.button("Answer question", disabled=not query.strip()):
        try:
            with st.spinner("Searching the selected reports..."):
                found = st.session_state["retriever"].hybrid_retrieve(query, top_k=20, company_name=None if company_filter == "All companies" else company_filter)
                if rerank and found:
                    found = reranker_model().rerank(query, found, top_k=5)
                else:
                    found = found[:5]
                answer_error = None
                try:
                    result = answer_model().answer(query, found)
                except Exception as exc:
                    answer_error = str(exc)
                    result = None
            st.markdown("**Answer**")
            if answer_error:
                st.warning(f"The local answer model could not be loaded: {answer_error}. Retrieved passages are shown below.")
            elif result:
                st.write(result["answer"])
            if result and result["citation"]:
                cite = result["citation"]
                st.caption(f"Source: {cite['company_name']} · {cite['report_name']} · PDF page {cite['page_number']}")
            st.markdown("**Retrieved passages**")
            for item in found:
                with st.expander(f"{item['company_name']} · {item['report_name']} · PDF page {item['page_number']}"):
                    st.write(item["text"])
        except Exception as exc:
            st.error(f"Search failed: {exc}")
