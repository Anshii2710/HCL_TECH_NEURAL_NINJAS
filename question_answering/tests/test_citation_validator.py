from qa.citation_validator import validate_citations
from qa.config import NOT_FOUND_MESSAGE


def _sample_chunks():
    return [
        {
            "chunk_id": "HCL_042_01",
            "text": "Employee attrition rate was 12.8% in FY 2025-26.",
            "company_name": "HCLTech",
            "report_name": "Annual Report",
            "fiscal_year": "2025-26",
            "page_number": 42,
            "section_name": "Human Resources",
            "cross_encoder_score": 0.91,
            "rrf_score": 0.032,
        }
    ]


def test_valid_citation_passes():
    llm_result = {
        "found": True,
        "answer": "HCLTech's attrition rate was 12.8%.",
        "citations": [
            {
                "chunk_id": "HCL_042_01",
                "company_name": "HCLTech",
                "fiscal_year": "2025-26",
                "page_number": 42,
                "quote": "Employee attrition rate was 12.8% in FY 2025-26.",
            }
        ],
    }
    res = validate_citations(llm_result, _sample_chunks())
    assert res["found"] is True
    assert res["validation_passed"] is True
    assert len(res["citations"]) == 1
    assert res["citations"][0]["page_number"] == 42


def test_mismatched_metadata_fails_closed():
    llm_result = {
        "found": True,
        "answer": "Attrition was 12.8%.",
        "citations": [
            {
                "chunk_id": "HCL_042_01",
                "company_name": "HCLTech",
                "fiscal_year": "2025-26",
                "page_number": 99,  # Wrong page number
            },
            {
                "chunk_id": "UNKNOWN_01",
                "company_name": "Infosys",
                "fiscal_year": "2025-26",
                "page_number": 10,
            },
        ],
    }
    res = validate_citations(llm_result, _sample_chunks())
    assert res["found"] is False
    assert res["validation_passed"] is False
    assert res["answer"] == NOT_FOUND_MESSAGE
    assert len(res["rejected_citations"]) == 2


def test_not_found_from_llm_stays_not_found():
    res = validate_citations({"found": False, "answer": "Not found", "citations": []}, _sample_chunks())
    assert res["found"] is False
    assert res["status"] == "not_found"
    assert res["answer"] == NOT_FOUND_MESSAGE
