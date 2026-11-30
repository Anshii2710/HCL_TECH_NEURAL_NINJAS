import json
import logging
from pathlib import Path
from .config import PDF_DIR, DATA_DIR, CHROMA_DIR
from .ingestion import extract_pages, clean_text
from .chunker import chunk_pages
from .embeddings import Embedder
from .store import ChromaStore
from .retrieval import HybridRetriever

def ingest(manifest_path, embedder=None):
    manifest_path = Path(manifest_path)
    reports = json.loads(manifest_path.read_text(encoding="utf-8"))
    chunks = []
    for report in reports:
        path = PDF_DIR / report["filename"]
        if Path(report["filename"]).name != report["filename"]: raise ValueError("filename must be a basename")
        pages = extract_pages(path, report["company_name"], report["report_name"], report["fiscal_year"])
        for page in pages: page["text"] = clean_text(page["text"])
        chunks.extend(chunk_pages(pages))
    ids = [c["chunk_id"] for c in chunks]
    if len(ids) != len(set(ids)): raise ValueError("Duplicate chunks: check report metadata and manifest")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    store = ChromaStore(CHROMA_DIR, embedder or Embedder())
    store.add(chunks)
    # Remove stale IDs so both indexes reflect this manifest, after successful insertion.
    existing = set(store.collection.get(include=[])["ids"])
    stale = existing - set(ids)
    if stale: store.collection.delete(ids=list(stale))
    target = DATA_DIR / "chunks.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)
    logging.info("Indexed %s chunks", len(chunks))
    return len(chunks)

def load_retriever(embedder=None):
    chunks = json.loads((DATA_DIR / "chunks.json").read_text(encoding="utf-8"))
    return HybridRetriever(chunks, ChromaStore(CHROMA_DIR, embedder or Embedder()))

_retriever = None
def hybrid_retrieve(query, top_k=10, **kwargs):
    global _retriever
    if _retriever is None: _retriever = load_retriever()
    return _retriever.hybrid_retrieve(query, top_k=top_k, **kwargs)

_reranker = None
def reranked_retrieve(query, top_k=10, rerank_candidates=30, **kwargs):
    """RRF candidates followed by cross encoder scores, with all metadata retained."""
    if top_k <= 0 or rerank_candidates < top_k:
        raise ValueError("Require 0 < top_k <= rerank_candidates")
    candidates = hybrid_retrieve(query, top_k=rerank_candidates, **kwargs)
    if not candidates:
        return []
    global _reranker
    if _reranker is None:
        from .reranker import CrossEncoderReranker
        _reranker = CrossEncoderReranker()
    return _reranker.rerank(query, candidates, top_k=top_k)


_embedder = None
_cache = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder


def get_cache():
    global _cache
    if _cache is None:
        from .cache import SemanticCache
        _cache = SemanticCache()
    return _cache


def answer_question(
    query,
    top_k=5,
    rerank_candidates=20,
    company_name=None,
    fiscal_year=None,
    provider=None,
    model=None,
    cache_threshold=None,
    use_cache=True,
    cache=None,
    embedder=None,
    generator=None,
):
    """Full QA pipeline: Semantic Cache -> Hybrid+Rerank -> LLM -> Citation Validation -> Cache Store."""
    from .citation_validator import validate_citations
    from .config import NOT_FOUND_MESSAGE
    from .llm import AnswerGenerator

    if not query or not query.strip():
        raise ValueError("query cannot be empty")

    active_cache = cache if cache is not None else (get_cache() if use_cache else None)
    query_embedding = None
    if active_cache is not None:
        active_embedder = embedder or get_embedder()
        query_embedding = active_embedder.encode([query])[0]
        cached = active_cache.lookup(
            query_embedding,
            company_name=company_name,
            fiscal_year=fiscal_year,
            threshold=cache_threshold,
        )
        if cached is not None:
            return cached

    chunks = reranked_retrieve(
        query,
        top_k=top_k,
        rerank_candidates=max(rerank_candidates, top_k),
        company_name=company_name,
        fiscal_year=fiscal_year,
    )
    if not chunks:
        return {
            "query": query,
            "found": False,
            "status": "not_found",
            "answer": NOT_FOUND_MESSAGE,
            "citations": [],
            "rejected_citations": [],
            "validation_passed": False,
            "evidence_chunks": [],
            "cache_hit": False,
            "cache_backend": active_cache.backend if active_cache is not None else "disabled",
        }

    active_generator = generator or AnswerGenerator(provider=provider, model=model)
    llm_result = active_generator.generate(query, chunks)
    validated = validate_citations(llm_result, chunks)

    result = {
        "query": query,
        **validated,
        "evidence_chunks": chunks,
        "cache_hit": False,
        "cache_backend": active_cache.backend if active_cache is not None else "disabled",
    }

    if active_cache is not None and query_embedding is not None and result["found"]:
        active_cache.store(
            query=query,
            query_embedding=query_embedding,
            response=result,
            company_name=company_name,
            fiscal_year=fiscal_year,
        )

    return result
