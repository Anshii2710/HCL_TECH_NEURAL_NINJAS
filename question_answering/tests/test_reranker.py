import pytest
from qa.reranker import CrossEncoderReranker


class FakeCrossEncoder:
    def predict(self, pairs, **kwargs):
        assert all(pair[0] == "revenue" for pair in pairs)
        return [0.2, 0.9, 0.9]


def test_reranking_preserves_metadata_and_breaks_ties_by_rrf_rank():
    chunks = [{"chunk_id": str(i), "text": str(i), "page_number": i, "rrf_score": 1 / i}
              for i in (1, 2, 3)]
    result = CrossEncoderReranker(model=FakeCrossEncoder()).rerank("revenue", chunks, top_k=2)
    assert [item["chunk_id"] for item in result] == ["2", "3"]
    assert result[0]["page_number"] == 2 and result[0]["rrf_score"] == 0.5
    assert result[0]["rrf_rank"] == 2 and result[0]["cross_encoder_score"] == 0.9
    assert "cross_encoder_score" not in chunks[1]


def test_empty_and_invalid_inputs():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder())
    assert reranker.rerank("revenue", []) == []
    with pytest.raises(ValueError):
        reranker.rerank("", [])
    with pytest.raises(ValueError):
        reranker.rerank("revenue", [], top_k=0)


def test_pipeline_passes_rrf_candidates_to_reranker(monkeypatch):
    from qa import pipeline
    chunks = [{"chunk_id": str(i), "text": str(i), "page_number": i, "rrf_score": 1 / i}
              for i in (1, 2, 3)]
    calls = []
    def fake_retrieve(query, top_k, **kwargs):
        calls.append((query, top_k, kwargs))
        return chunks
    monkeypatch.setattr(pipeline, "hybrid_retrieve", fake_retrieve)
    monkeypatch.setattr(pipeline, "_reranker", CrossEncoderReranker(model=FakeCrossEncoder()))
    result = pipeline.reranked_retrieve("revenue", top_k=2, rerank_candidates=3, company_name="A")
    assert calls == [("revenue", 3, {"company_name": "A"})]
    assert [item["chunk_id"] for item in result] == ["2", "3"]
    with pytest.raises(ValueError):
        pipeline.reranked_retrieve("revenue", top_k=4, rerank_candidates=3)
