"""Citation and evidence validation against retrieved annual-report chunks."""

from __future__ import annotations

from typing import Any

from .config import NOT_FOUND_MESSAGE


def _norm(value: Any) -> str:
    return str(value or "").strip().lower()


def validate_citations(
    llm_result: dict[str, Any],
    reranked_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Validate LLM citations against retrieved chunks (page_number, company_name, fiscal_year).

    Fails closed: if evidence is missing or no citation passes validation, returns Not Found.
    """
    if not llm_result.get("found") or not reranked_chunks:
        return {
            "found": False,
            "status": "not_found",
            "answer": NOT_FOUND_MESSAGE,
            "citations": [],
            "rejected_citations": [],
            "validation_passed": False,
        }

    chunk_map = {str(chunk["chunk_id"]): chunk for chunk in reranked_chunks if "chunk_id" in chunk}
    valid_citations: list[dict[str, Any]] = []
    rejected_citations: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str, int]] = set()

    for raw_cit in llm_result.get("citations") or []:
        if not isinstance(raw_cit, dict):
            rejected_citations.append({"citation": raw_cit, "reason": "citation must be an object"})
            continue

        chunk_id = str(raw_cit.get("chunk_id") or "").strip()
        source = chunk_map.get(chunk_id)
        if source is None:
            rejected_citations.append({"citation": raw_cit, "reason": f"unknown chunk_id: {chunk_id}"})
            continue

        reasons: list[str] = []
        if _norm(raw_cit.get("company_name")) != _norm(source.get("company_name")):
            reasons.append("company_name mismatch")
        if _norm(raw_cit.get("fiscal_year")) != _norm(source.get("fiscal_year")):
            reasons.append("fiscal_year mismatch")

        try:
            cit_page = int(raw_cit.get("page_number"))
            src_page = int(source.get("page_number"))
            if cit_page != src_page:
                reasons.append("page_number mismatch")
        except (TypeError, ValueError):
            reasons.append("invalid page_number")

        if reasons:
            rejected_citations.append({"citation": raw_cit, "reason": "; ".join(reasons)})
            continue

        dedup_key = (
            chunk_id,
            str(source["company_name"]),
            str(source["fiscal_year"]),
            int(source["page_number"]),
        )
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        valid_citations.append(
            {
                "chunk_id": chunk_id,
                "company_name": source["company_name"],
                "report_name": source.get("report_name", ""),
                "fiscal_year": source["fiscal_year"],
                "page_number": int(source["page_number"]),
                "section_name": source.get("section_name", ""),
                "quote": str(raw_cit.get("quote") or "").strip() or source["text"][:220],
                "cross_encoder_score": source.get("cross_encoder_score"),
                "rrf_score": source.get("rrf_score"),
            }
        )

    if not valid_citations:
        return {
            "found": False,
            "status": "not_found",
            "answer": NOT_FOUND_MESSAGE,
            "citations": [],
            "rejected_citations": rejected_citations,
            "validation_passed": False,
        }

    return {
        "found": True,
        "status": "found",
        "answer": str(llm_result.get("answer") or "").strip(),
        "citations": valid_citations,
        "rejected_citations": rejected_citations,
        "validation_passed": True,
    }
