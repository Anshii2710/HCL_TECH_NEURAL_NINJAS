import math
import fitz
import pytest
from qa.ingestion import extract_pages, clean_text
from qa.chunker import chunk_pages
from qa.retrieval import BM25Retriever, HybridRetriever, reciprocal_rank_fusion
from qa.store import ChromaStore

class FakeEmbedder:
    def encode(self, texts):
        result = []
        for text in texts:
            t = text.lower()
            result.append([1.0 if "attrition" in t else 0.01, 1.0 if "revenue" in t else 0.01, 0.1] + [0.0] * 381)
        return result

def record(text, i, company="A"):
    return dict(chunk_id=str(i), text=text, company_name=company, report_name="Report", fiscal_year="2025-26", page_number=i, section_name="")

def test_pdf_and_chunk_metadata(tmp_path):
    path = tmp_path / "sample.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72,72), "Revenue INR 12,500 crore")
    doc.new_page()
    doc.save(path)
    doc.close()
    pages = extract_pages(path, "Sample", "Annual Report", "2025-26")
    assert len(pages) == 1 and pages[0]["page_number"] == 1
    pages[0]["text"] = clean_text(pages[0]["text"])
    chunks = chunk_pages(pages, 5, 1)
    assert chunks[0]["company_name"] == "Sample" and "12,500" in chunks[0]["text"]
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)

def test_bm25_and_filter():
    chunks = [record("revenue revenue increased", 1), record("attrition rate", 2), record("headcount", 3)]
    index = BM25Retriever(chunks)
    assert index.search("revenue")[0]["chunk_id"] == "1"
    assert index.search("revenue", company_name="missing") == []

def test_rrf():
    a, b, c = record("a", 1), record("b", 2), record("c", 3)
    result = reciprocal_rank_fusion([[dict(a, bm25_score=3), b], [dict(b, semantic_score=0.8), c]], top_k=3)
    assert result[0]["chunk_id"] == "2"
    assert result[0]["rrf_score"] == pytest.approx(1/62 + 1/61)
    assert result[0]["semantic_score"] == 0.8
    assert result[1]["chunk_id"] in ("1", "3")

def test_persistence_semantic_and_hybrid(tmp_path):
    chunks = [record("attrition attrition rate", 1), record("revenue revenue", 2), record("risk factors", 3, "B")]
    store = ChromaStore(tmp_path, FakeEmbedder())
    store.add(chunks)
    store.add(chunks)
    assert store.collection.count() == 3
    reopened = ChromaStore(tmp_path, FakeEmbedder())
    assert reopened.search("attrition")[0]["chunk_id"] == "1"
    assert all(c["company_name"] == "B" for c in reopened.search("risk", company_name="B"))
    results = HybridRetriever(chunks, reopened).hybrid_retrieve("attrition", top_k=2)
    assert results[0]["chunk_id"] == "1"
    assert results[0]["bm25_score"] is not None and results[0]["semantic_distance"] is not None
