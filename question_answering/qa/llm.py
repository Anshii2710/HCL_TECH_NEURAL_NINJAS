"""Evidence-grounded LLM answer generation (Gemini / Groq) after Cross-Encoder reranking."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable

from .config import NOT_FOUND_MESSAGE

DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
DEFAULT_GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")

SYSTEM_PROMPT = """You are a financial analyst assistant answering questions strictly from annual report excerpts.
Rules:
1. Use ONLY the provided evidence chunks. Never use outside knowledge or assumptions.
2. If the provided chunks do NOT contain sufficient evidence to answer the question, set "found" to false, "answer" to "Not found in the provided annual reports.", and "citations" to [].
3. Every factual claim must be backed by at least one citation referencing the exact "chunk_id", "company_name", "fiscal_year", and "page_number" from the provided chunks.
4. Output valid JSON only with this exact schema:
{
  "found": true,
  "answer": "Concise grounded answer...",
  "citations": [
    {
      "chunk_id": "HCL_042_01",
      "company_name": "HCLTech",
      "fiscal_year": "2025-26",
      "page_number": 42,
      "report_name": "Annual Report",
      "quote": "Short supporting excerpt from the chunk"
    }
  ]
}"""


def format_evidence_context(chunks: list[dict[str, Any]]) -> str:
    """Format reranked chunks into a numbered evidence block for the LLM."""
    blocks = []
    for idx, chunk in enumerate(chunks, 1):
        blocks.append(
            f"[Evidence {idx}]\n"
            f"chunk_id: {chunk.get('chunk_id', '')}\n"
            f"company_name: {chunk.get('company_name', '')}\n"
            f"report_name: {chunk.get('report_name', '')}\n"
            f"fiscal_year: {chunk.get('fiscal_year', '')}\n"
            f"page_number: {chunk.get('page_number', '')}\n"
            f"text: {chunk.get('text', '')}"
        )
    return "\n\n---\n\n".join(blocks)


def parse_llm_json(raw_text: str) -> dict[str, Any]:
    """Extract and validate JSON output from an LLM response string."""
    cleaned = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)

    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("LLM response JSON must be an object")

    found = bool(data.get("found", False))
    answer = str(data.get("answer") or (NOT_FOUND_MESSAGE if not found else "")).strip()
    citations = data.get("citations") or []
    if not isinstance(citations, list):
        citations = []

    if not found:
        return {"found": False, "answer": NOT_FOUND_MESSAGE, "citations": []}

    return {"found": True, "answer": answer or NOT_FOUND_MESSAGE, "citations": citations}


def _call_gemini(prompt: str, model: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    from google import genai

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config={"system_instruction": SYSTEM_PROMPT, "temperature": 0.0},
    )
    return response.text or ""


def _call_groq(prompt: str, model: str) -> str:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set")
    from groq import Groq

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content or ""


def resolve_provider(provider: str | None = None) -> str:
    """Resolve 'gemini' or 'groq' from explicit argument or environment variables."""
    if provider and provider.lower() != "auto":
        chosen = provider.lower()
        if chosen not in ("gemini", "groq"):
            raise ValueError(f"Unsupported LLM provider: {provider}")
        return chosen
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    raise RuntimeError("No LLM API key found. Set GEMINI_API_KEY or GROQ_API_KEY.")


class AnswerGenerator:
    """Generate evidence-grounded answers from reranked annual-report chunks."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        client: Callable[[str], str] | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.client = client

    def generate(self, query: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
        """Generate a structured answer + citations dict from reranked chunks."""
        if not query.strip():
            raise ValueError("query cannot be empty")
        if not chunks:
            return {"found": False, "answer": NOT_FOUND_MESSAGE, "citations": []}

        prompt = (
            f"Question: {query.strip()}\n\n"
            f"Retrieved Annual Report Evidence:\n{format_evidence_context(chunks)}\n\n"
            "Respond in JSON only."
        )

        if self.client is not None:
            raw = self.client(prompt)
        else:
            chosen = resolve_provider(self.provider)
            if chosen == "gemini":
                raw = _call_gemini(prompt, self.model or DEFAULT_GEMINI_MODEL)
            else:
                raw = _call_groq(prompt, self.model or DEFAULT_GROQ_MODEL)

        return parse_llm_json(raw)
