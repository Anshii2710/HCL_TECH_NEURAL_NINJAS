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
