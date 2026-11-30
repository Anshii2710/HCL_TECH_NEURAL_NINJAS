"""Streamlit Dashboard for Annual Report Question Answering."""

from __future__ import annotations

import json
import streamlit as st

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from qa.config import CACHE_SIMILARITY_THRESHOLD, DATA_DIR, NOT_FOUND_MESSAGE
from qa.pipeline import answer_question, get_cache


if __name__ == "__main__":
    st.set_page_config(
        page_title="Annual Report QA Dashboard",
        page_icon="🔍",
        layout="wide",
    )


def _load_index_metadata() -> tuple[int, list[str], list[str]]:
    chunks_path = DATA_DIR / "chunks.json"
    if not chunks_path.is_file():
        return 0, [], []
    try:
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    except Exception:
        return 0, [], []
    companies = sorted({c.get("company_name", "") for c in chunks if c.get("company_name")})
    years = sorted({c.get("fiscal_year", "") for c in chunks if c.get("fiscal_year")})
    return len(chunks), companies, years


def main() -> None:
    st.title("🔍 Annual Report Question-Answering Dashboard")
    st.caption(
        "Hybrid Retrieval (BM25 + ChromaDB) → RRF → Cross-Encoder Reranking → "
        "LLM Answer Generation → Citation Validation → Redis Semantic Cache"
    )

    chunk_count, companies, years = _load_index_metadata()
    cache = get_cache()

    with st.sidebar:
        st.header("Index & Cache Status")
        st.metric("Indexed Chunks", chunk_count)
        st.metric("Semantic Cache Backend", cache.backend.upper())

        if st.button("Clear Semantic Cache", use_container_width=True):
            removed = cache.clear()
            st.success(f"Cleared {removed} cached entry/entries.")

        st.markdown("---")
        st.header("Filters & Settings")
        selected_company = st.selectbox("Company", ["All"] + companies)
        selected_year = st.selectbox("Fiscal Year", ["All"] + years)
        provider = st.selectbox("LLM Provider", ["auto", "gemini", "groq"])
        top_k = st.slider("Top-K Evidence Chunks", min_value=1, max_value=15, value=5)
        rerank_candidates = st.slider(
            "RRF Candidates for Reranking", min_value=5, max_value=50, value=20
        )
        use_cache = st.checkbox("Enable Semantic Cache", value=True)
        cache_threshold = st.slider(
            "Cache Similarity Threshold",
            min_value=0.70,
            max_value=0.99,
            value=float(CACHE_SIMILARITY_THRESHOLD),
            step=0.01,
        )

    if chunk_count == 0:
        st.warning(
            "No indexed chunks found in `data/processed/chunks.json`. "
            "Run `python main.py ingest --manifest manifest.json` first."
        )

    query = st.text_input(
        "Ask a question about the annual reports",
        placeholder="e.g., What was the employee attrition rate and revenue growth?",
    )

    if st.button("Ask Question", type="primary", disabled=not query.strip()):
        company_filter = None if selected_company == "All" else selected_company
        year_filter = None if selected_year == "All" else selected_year

        with st.spinner("Running retrieval, reranking, LLM generation, and citation validation..."):
            try:
                result = answer_question(
                    query=query.strip(),
                    top_k=top_k,
                    rerank_candidates=max(rerank_candidates, top_k),
                    company_name=company_filter,
                    fiscal_year=year_filter,
                    provider=provider,
                    cache_threshold=cache_threshold,
                    use_cache=use_cache,
                )
            except Exception as exc:
                st.error(f"Pipeline error: {exc}")
                return

        if result.get("cache_hit"):
            st.info(
                f"⚡ Served from Semantic Cache ({result.get('cache_backend', 'cache')}) — "
                f"similarity: {result.get('cache_similarity', 0):.4f}"
            )
        else:
            st.caption(f"Source: Live RAG Pipeline (cache backend: {result.get('cache_backend')})")

        st.subheader("Final Answer")
        if result.get("found") and result.get("validation_passed"):
            st.success(result.get("answer", ""))
        else:
            st.warning(result.get("answer", NOT_FOUND_MESSAGE))

        citations = result.get("citations") or []
        st.subheader(f"Validated Citations ({len(citations)})")
        if citations:
            for idx, cit in enumerate(citations, 1):
                with st.expander(
                    f"[{idx}] {cit['company_name']} | FY {cit['fiscal_year']} | "
                    f"Page {cit['page_number']} ({cit['chunk_id']})",
                    expanded=True,
                ):
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Company", cit["company_name"])
                    col2.metric("Fiscal Year", cit["fiscal_year"])
                    col3.metric("Page Number", cit["page_number"])
                    col4.metric("Report", cit.get("report_name") or "Annual Report")
                    if cit.get("quote"):
                        st.markdown(f"> {cit['quote']}")
        else:
            st.write("No verified citations available.")

        evidence = result.get("evidence_chunks") or []
        if evidence:
            with st.expander(f"Retrieved & Reranked Evidence ({len(evidence)} chunks)"):
                for chunk in evidence:
                    st.markdown(
                        f"**{chunk['chunk_id']}** — {chunk.get('company_name')} "
                        f"(FY {chunk.get('fiscal_year')}, Page {chunk.get('page_number')}) | "
                        f"Cross-Encoder: `{chunk.get('cross_encoder_score')}` | "
                        f"RRF: `{chunk.get('rrf_score')}`"
                    )
                    st.text(chunk.get("text", "")[:500])
                    st.markdown("---")


if __name__ == "__main__":
    main()
