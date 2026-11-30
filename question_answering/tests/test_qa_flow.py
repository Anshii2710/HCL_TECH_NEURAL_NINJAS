import json
from qa import pipeline
from qa.cache import SemanticCache
from qa.config import NOT_FOUND_MESSAGE
from qa.llm import AnswerGenerator, parse_llm_json


class FakeEmbedder:
    def encode(self, texts):
        return [[1.0 if "attrition" in t.lower() else 0.0, 0.1] + [0.0] * 382 for t in texts]


def test_parse_llm_json_handles_fenced_blocks():
    raw = '```json\n{"found": true, "answer": "12.8%", "citations": [{"chunk_id": "1"}]}\n```'
    parsed = parse_llm_json(raw)
    assert parsed["found"] is True
    assert parsed["answer"] == "12.8%"


def test_end_to_end_answer_question_caches_validated_result(monkeypatch):
    chunks = [
        {
            "chunk_id": "INFY_015_01",
            "text": "Voluntary attrition stood at 12.6% in FY 2025-26.",
            "company_name": "Infosys",
            "report_name": "Annual Report",
            "fiscal_year": "2025-26",
            "page_number": 15,
            "section_name": "People",
            "cross_encoder_score": 0.94,
            "rrf_score": 0.033,
        }
    ]
    retrieval_calls = []

    def fake_reranked_retrieve(query, **kwargs):
        retrieval_calls.append(query)
        return chunks

    monkeypatch.setattr(pipeline, "reranked_retrieve", fake_reranked_retrieve)

    llm_calls = []

    def fake_llm_client(prompt):
        llm_calls.append(prompt)
        return json.dumps(
            {
                "found": True,
                "answer": "Infosys reported voluntary attrition of 12.6% in FY 2025-26.",
                "citations": [
                    {
                        "chunk_id": "INFY_015_01",
                        "company_name": "Infosys",
                        "fiscal_year": "2025-26",
                        "page_number": 15,
                        "quote": "Voluntary attrition stood at 12.6% in FY 2025-26.",
                    }
                ],
            }
        )

    cache = SemanticCache(use_redis=False, similarity_threshold=0.90)
    generator = AnswerGenerator(client=fake_llm_client)
    embedder = FakeEmbedder()

    first = pipeline.answer_question(
        "What was Infosys attrition?",
        cache=cache,
        embedder=embedder,
        generator=generator,
    )
    assert first["found"] is True
    assert first["cache_hit"] is False
    assert first["validation_passed"] is True
    assert len(retrieval_calls) == 1
    assert len(llm_calls) == 1

    # Second semantically identical query should hit cache without calling retrieval or LLM
    second = pipeline.answer_question(
        "Tell me the attrition rate at Infosys",
        cache=cache,
        embedder=embedder,
        generator=generator,
    )
    assert second["cache_hit"] is True
    assert second["answer"] == first["answer"]
    assert len(retrieval_calls) == 1
    assert len(llm_calls) == 1


def test_answer_question_not_found_is_not_cached(monkeypatch):
    monkeypatch.setattr(pipeline, "reranked_retrieve", lambda *a, **kw: [])
    cache = SemanticCache(use_redis=False)
    res = pipeline.answer_question(
        "What is the Mars budget?",
        cache=cache,
        embedder=FakeEmbedder(),
        generator=AnswerGenerator(client=lambda _: "{}"),
    )
    assert res["found"] is False
    assert res["answer"] == NOT_FOUND_MESSAGE
    assert cache.lookup([0.0, 0.1] + [0.0] * 382) is None
