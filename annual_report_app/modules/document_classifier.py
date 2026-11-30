"""Hybrid keyword + semantic similarity classifier for Annual Report verification."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# Core annual report keywords and accepted synonyms/variants.
ANNUAL_REPORT_KEYWORD_GROUPS: dict[str, list[str]] = {
    "Annual Report": ["annual report", "integrated annual report"],
    "Balance Sheet": ["balance sheet", "statement of financial position"],
    "Directors' Report": [
        "directors' report",
        "directors report",
        "board's report",
        "boards report",
        "report of the board of directors",
    ],
    "Auditor's Report": [
        "auditor's report",
        "auditors' report",
        "independent auditor's report",
        "independent auditors' report",
        "auditor report",
    ],
    "Profit and Loss Statement": [
        "profit and loss statement",
        "statement of profit and loss",
        "profit & loss",
        "statement of income",
        "income statement",
    ],
    "Cash Flow Statement": [
        "cash flow statement",
        "statement of cash flows",
        "cash flows statement",
    ],
}

# Reference corpus describing genuine corporate annual reports.
ANNUAL_REPORT_REFERENCE_CORPUS: list[str] = [
    (
        "Annual Report of a public or private corporation containing the Board's Report, "
        "Directors' Report, Management Discussion and Analysis, and Corporate Governance Report."
    ),
    (
        "Independent Auditor's Report on the Standalone and Consolidated Financial Statements, "
        "including Balance Sheet, Statement of Profit and Loss, and Statement of Cash Flows."
    ),
    (
        "Financial Statements for the fiscal year ended March 31 reporting Revenue from Operations, "
        "Total Income, EBITDA, Net Profit, Total Assets, Total Liabilities, and Shareholders' Equity."
    ),
    (
        "Notes to the Financial Statements detailing accounting policies, operating cash flow, "
        "investing cash flow, financing cash flow, earnings per share, and segment performance."
    ),
]

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_COMBINED_THRESHOLD = 0.45
DEFAULT_MIN_KEYWORD_GROUPS = 2


@dataclass
class ClassificationResult:
    """Result of hybrid annual report classification for a single document."""

    filename: str
    is_annual_report: bool
    keyword_score: float
    semantic_score: float
    combined_score: float
    matched_keywords: list[str] = field(default_factory=list)
    missing_keywords: list[str] = field(default_factory=list)
    embedding_backend: str = "sentence-transformers"
    rejection_reason: str | None = None


class AnnualReportClassifier:
    """
    Classifies whether an extracted PDF text is a genuine corporate Annual Report
    using a weighted combination of keyword matching and Sentence Transformer
    cosine similarity against an annual report reference corpus.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        combined_threshold: float = DEFAULT_COMBINED_THRESHOLD,
        min_keyword_groups: int = DEFAULT_MIN_KEYWORD_GROUPS,
        keyword_weight: float = 0.55,
        semantic_weight: float = 0.45,
    ) -> None:
        self.model_name = model_name
        self.combined_threshold = combined_threshold
        self.min_keyword_groups = min_keyword_groups
        self.keyword_weight = keyword_weight
        self.semantic_weight = semantic_weight
        self._model: Any = None
        self._reference_embeddings: np.ndarray | None = None
        self._backend_error: str | None = None

    def _load_model(self) -> Any:
        """Lazily load the SentenceTransformer model and reference corpus embeddings."""
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer

            try:
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self._model = SentenceTransformer(self.model_name)
            self._reference_embeddings = self._model.encode(
                ANNUAL_REPORT_REFERENCE_CORPUS, normalize_embeddings=True
            )
            return self._model
        except Exception as exc:
            self._backend_error = str(exc)
            return None

    @staticmethod
    def score_keywords(text: str) -> tuple[float, list[str], list[str]]:
        """Compute keyword coverage score and return matched/missing canonical keyword groups."""
        normalized = re.sub(r"\s+", " ", text.lower())
        matched: list[str] = []
        missing: list[str] = []

        for canonical_name, variants in ANNUAL_REPORT_KEYWORD_GROUPS.items():
            if any(variant in normalized for variant in variants):
                matched.append(canonical_name)
            else:
                missing.append(canonical_name)

        total = len(ANNUAL_REPORT_KEYWORD_GROUPS)
        score = len(matched) / total if total else 0.0
        return round(score, 4), matched, missing

    def score_semantic_similarity(self, text: str) -> tuple[float, str]:
        """
        Compute cosine similarity between document chunks and the reference corpus.

        Uses Sentence Transformers when available, falling back to TF-IDF cosine
        similarity only if the embedding model cannot be loaded.
        """
        # Sample representative chunks from beginning, middle, and financial sections.
        clean_text = re.sub(r"\s+", " ", text).strip()
        if not clean_text:
            return 0.0, "empty"

        chunks = [clean_text[:2500]]
        if len(clean_text) > 5000:
            mid = len(clean_text) // 2
            chunks.append(clean_text[mid : mid + 2500])
        if len(clean_text) > 10000:
            chunks.append(clean_text[-2500:])

        model = self._load_model()
        if model is not None and self._reference_embeddings is not None:
            doc_embeddings = model.encode(chunks, normalize_embeddings=True)
            sim_matrix = cosine_similarity(doc_embeddings, self._reference_embeddings)
            # Take the maximum similarity across chunks averaged over top reference matches.
            best_score = float(np.max(sim_matrix))
            return round(max(0.0, min(1.0, best_score)), 4), f"sentence-transformers ({self.model_name})"

        # Offline fallback if HuggingFace model cannot be downloaded.
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(stop_words="english")
        corpus = ANNUAL_REPORT_REFERENCE_CORPUS + [" ".join(chunks)]
        tfidf = vectorizer.fit_transform(corpus)
        sim = cosine_similarity(tfidf[-1:], tfidf[:-1])
        best_score = float(np.max(sim))
        return round(max(0.0, min(1.0, best_score)), 4), "tfidf-fallback"

    def classify(self, text: str, filename: str = "") -> ClassificationResult:
        """Classify a document as a genuine Annual Report or reject it with reasons."""
        if not text or not text.strip():
            return ClassificationResult(
                filename=filename,
                is_annual_report=False,
                keyword_score=0.0,
                semantic_score=0.0,
                combined_score=0.0,
                missing_keywords=list(ANNUAL_REPORT_KEYWORD_GROUPS.keys()),
                rejection_reason=f"{filename}: Document contains no extractable text.",
            )

        kw_score, matched, missing = self.score_keywords(text)
        sem_score, backend = self.score_semantic_similarity(text)
        combined = round(
            self.keyword_weight * kw_score + self.semantic_weight * sem_score,
            4,
        )

        enough_keywords = len(matched) >= self.min_keyword_groups
        meets_threshold = combined >= self.combined_threshold
        is_annual_report = enough_keywords and meets_threshold

        rejection_reason: str | None = None
        if not is_annual_report:
            reasons: list[str] = []
            if not enough_keywords:
                reasons.append(
                    f"only {len(matched)}/{len(ANNUAL_REPORT_KEYWORD_GROUPS)} required annual report "
                    f"sections/keywords found ({', '.join(matched) if matched else 'none'})"
                )
            if not meets_threshold:
                reasons.append(
                    f"combined similarity score {combined:.2f} is below threshold {self.combined_threshold:.2f}"
                )
            rejection_reason = (
                f"{filename}: Document does not appear to be a genuine Annual Report — "
                + "; ".join(reasons)
                + "."
            )

        return ClassificationResult(
            filename=filename,
            is_annual_report=is_annual_report,
            keyword_score=kw_score,
            semantic_score=sem_score,
            combined_score=combined,
            matched_keywords=matched,
            missing_keywords=missing,
            embedding_backend=backend,
            rejection_reason=rejection_reason,
        )
