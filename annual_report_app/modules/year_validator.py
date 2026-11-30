"""Financial year extraction and cross-document consistency validation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re


@dataclass
class YearExtractionResult:
    """Extracted financial year and reporting period for one document."""

    filename: str
    canonical_year: str | None
    reporting_period: str | None
    confidence: float
    evidence: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def found(self) -> bool:
        return self.canonical_year is not None


# Ordered regex patterns capturing (pattern, kind, base_confidence)
_YEAR_PATTERNS: list[tuple[re.Pattern[str], str, float]] = [
    # e.g., "FY 2023-24", "FY2023-24", "F.Y. 2023-2024", "Financial Year 2023-24"
    (
        re.compile(
            r"\b(?:F\.?\s*Y\.?|Financial\s+Year|Fiscal\s+Year)\s*[:\-]?\s*(20\d{2})\s*[-–/]\s*(\d{2,4})\b",
            re.IGNORECASE,
        ),
        "span_fy",
        0.95,
    ),
    # e.g., "Annual Report 2023-24", "Annual Report 2023-2024"
    (
        re.compile(
            r"\bAnnual\s+Report\s+(?:for\s+the\s+year\s+)?(20\d{2})\s*[-–/]\s*(\d{2,4})\b",
            re.IGNORECASE,
        ),
        "span_fy",
        0.92,
    ),
    # e.g., "Year Ended March 31, 2024", "31st March 2024", "31 March, 2024"
    (
        re.compile(
            r"\b(?:year\s+ended|ended\s+on|as\s+at|as\s+on)?\s*(?:31(?:st)?\s+March|March\s+31(?:st)?)[,\s]+(20\d{2})\b",
            re.IGNORECASE,
        ),
        "march_end",
        0.90,
    ),
    # e.g., "Year Ended December 31, 2023", "31 December 2023"
    (
        re.compile(
            r"\b(?:year\s+ended|ended\s+on|as\s+at)?\s*(?:31(?:st)?\s+December|December\s+31(?:st)?)[,\s]+(20\d{2})\b",
            re.IGNORECASE,
        ),
        "dec_end",
        0.88,
    ),
    # e.g., "FY 2024", "FY2024", "Fiscal Year 2024"
    (
        re.compile(
            r"\b(?:F\.?\s*Y\.?|Financial\s+Year|Fiscal\s+Year)\s*[:\-]?\s*(20\d{2})\b",
            re.IGNORECASE,
        ),
        "single_fy",
        0.85,
    ),
    # e.g., "Annual Report 2024"
    (
        re.compile(
            r"\bAnnual\s+Report\s+(20\d{2})\b",
            re.IGNORECASE,
        ),
        "single_fy",
        0.80,
    ),
    # Generic year span like "2023-24" or "2023-2024"
    (
        re.compile(r"\b(20\d{2})\s*[-–]\s*(\d{2,4})\b"),
        "span_fy",
        0.72,
    ),
]


def _normalize_span(start_year_str: str, end_part: str) -> str | None:
    """Normalize a start/end year pair into 'FY YYYY-YY' if consecutive."""
    start_year = int(start_year_str)
    if len(end_part) == 2:
        end_year = (start_year // 100) * 100 + int(end_part)
    elif len(end_part) == 4:
        end_year = int(end_part)
    else:
        return None

    if end_year != start_year + 1:
        return None
    if not (2000 <= start_year <= 2099):
        return None
    return f"FY {start_year}-{str(end_year)[-2:]}"


def extract_financial_year(text: str, filename: str = "") -> YearExtractionResult:
    """
    Extract the primary financial year and reporting period from document text.

    Scores candidate matches across the leading pages of the document so cover/header
    references outweigh incidental historical mentions.
    """
    if not text or not text.strip():
        return YearExtractionResult(
            filename=filename,
            canonical_year=None,
            reporting_period=None,
            confidence=0.0,
            error=f"{filename}: No extractable text available to determine financial year.",
        )

    # Focus on first ~25,000 characters where title, director's report, and primary statements appear.
    search_text = text[:25000]
    weighted_votes: Counter[str] = Counter()
    best_period_for_year: dict[str, str] = {}
    evidence_for_year: dict[str, list[str]] = {}
    max_conf_for_year: dict[str, float] = {}

    for pattern, kind, base_weight in _YEAR_PATTERNS:
        for match in pattern.finditer(search_text):
            canonical: str | None = None
            period_label = match.group(0).strip()

            if kind == "span_fy":
                canonical = _normalize_span(match.group(1), match.group(2))
            elif kind == "march_end":
                end_year = int(match.group(1))
                if 2000 <= end_year <= 2099:
                    start_year = end_year - 1
                    canonical = f"FY {start_year}-{str(end_year)[-2:]}"
            elif kind == "dec_end":
                year = int(match.group(1))
                if 2000 <= year <= 2099:
                    canonical = f"FY {year}"
            elif kind == "single_fy":
                year = int(match.group(1))
                if 2000 <= year <= 2099:
                    canonical = f"FY {year}"

            if not canonical:
                continue

            # Earlier mentions (cover page / first pages) get a modest position boost.
            pos_factor = 1.25 if match.start() < 4000 else 1.0
            score = base_weight * pos_factor
            weighted_votes[canonical] += score

            if canonical not in max_conf_for_year or base_weight > max_conf_for_year[canonical]:
                max_conf_for_year[canonical] = base_weight
                best_period_for_year[canonical] = period_label

            snippets = evidence_for_year.setdefault(canonical, [])
            if period_label not in snippets and len(snippets) < 4:
                snippets.append(period_label)

    if not weighted_votes:
        return YearExtractionResult(
            filename=filename,
            canonical_year=None,
            reporting_period=None,
            confidence=0.0,
            error=f"{filename}: Could not identify a financial year or reporting period in the document.",
        )

    winning_year, _ = weighted_votes.most_common(1)[0]
    confidence = round(min(0.99, max_conf_for_year[winning_year]), 2)

    return YearExtractionResult(
        filename=filename,
        canonical_year=winning_year,
        reporting_period=best_period_for_year.get(winning_year),
        confidence=confidence,
        evidence=evidence_for_year.get(winning_year, []),
    )


def validate_same_financial_year(year_results: list[YearExtractionResult]) -> dict:
    """
    Verify that all uploaded documents belong to the exact same financial year.

    Returns:
        Dictionary with same_year (bool), common_year (str | None),
        per_file_years (list[YearExtractionResult]), and rejection_reason (str | None).
    """
    if not year_results:
        return {
            "same_year": False,
            "common_year": None,
            "per_file_years": [],
            "rejection_reason": "No documents provided for financial year validation.",
        }

    missing = [r.filename for r in year_results if not r.found]
    if missing:
        return {
            "same_year": False,
            "common_year": None,
            "per_file_years": year_results,
            "rejection_reason": (
                "Could not determine financial year for: " + ", ".join(missing)
            ),
        }

    distinct_years = {r.canonical_year for r in year_results}
    if len(distinct_years) > 1:
        summary = "; ".join(f"{r.filename} -> {r.canonical_year}" for r in year_results)
        return {
            "same_year": False,
            "common_year": None,
            "per_file_years": year_results,
            "rejection_reason": (
                f"Financial years do not match across the three reports ({summary}). "
                "All three annual reports must belong to the same financial year."
            ),
        }

    common_year = next(iter(distinct_years))
    return {
        "same_year": True,
        "common_year": common_year,
        "per_file_years": year_results,
        "rejection_reason": None,
    }
