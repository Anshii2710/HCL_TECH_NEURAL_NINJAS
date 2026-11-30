"""Data cleaning, numeric parsing, deduplication, and financial metric identification."""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from modules.table_extractor import ExtractedTableRow, TARGET_METRICS


# Canonical metric -> ordered alias phrases (most specific first).
METRIC_SYNONYMS: dict[str, list[str]] = {
    "Revenue": [
        "revenue from operations",
        "operating revenue",
        "net sales",
        "sales revenue",
        "turnover",
        "total revenue",
        "revenue",
    ],
    "Total Income": [
        "total income",
        "gross income",
    ],
    "EBITDA": [
        "ebitda",
        "earnings before interest, tax, depreciation and amortization",
        "earnings before interest, taxes, depreciation and amortization",
        "operating profit before depreciation",
    ],
    "EBIT": [
        "ebit",
        "earnings before interest and tax",
        "operating profit",
        "profit before interest and tax",
        "pbit",
    ],
    "Net Profit": [
        "net profit",
        "profit after tax",
        "profit for the year",
        "profit for the period",
        "net income",
        "pat",
    ],
    "Total Assets": [
        "total assets",
    ],
    "Total Liabilities": [
        "total liabilities",
        "total equity and liabilities",
    ],
    "Shareholders' Equity": [
        "shareholders' equity",
        "shareholders equity",
        "stockholders' equity",
        "total equity",
        "net worth",
        "equity attributable to owners",
    ],
    "Current Assets": [
        "total current assets",
        "current assets",
    ],
    "Current Liabilities": [
        "total current liabilities",
        "current liabilities",
    ],
    "Operating Cash Flow": [
        "net cash from operating activities",
        "net cash generated from operating activities",
        "cash flow from operating activities",
        "operating cash flow",
        "cash generated from operations",
    ],
    "Investing Cash Flow": [
        "net cash from investing activities",
        "net cash used in investing activities",
        "cash flow from investing activities",
        "investing cash flow",
    ],
    "Financing Cash Flow": [
        "net cash from financing activities",
        "net cash used in financing activities",
        "cash flow from financing activities",
        "financing cash flow",
    ],
}

_MISSING_TOKENS = {"", "-", "--", "—", "–", "n/a", "na", "nil", "none", "null", "nm"}


@dataclass
class CleanedMetricRecord:
    """Cleaned and standardized financial metric record."""

    filename: str
    metric_name: str
    raw_label: str
    raw_value_text: str | None
    cleaned_value: float | None
    unit_context: str | None
    source_page: int
    status: str  # "valid", "missing_value", "invalid_number"


@dataclass
class CleaningSummary:
    """Summary of data cleaning and metric identification for one document."""

    filename: str
    total_raw_rows: int
    matched_rows: int
    deduplicated_metrics: int
    missing_metrics: list[str] = field(default_factory=list)
    records: list[CleanedMetricRecord] = field(default_factory=list)


def clean_label_text(label: str) -> str:
    """Remove footnote markers, excess whitespace, and stray punctuation from a metric label."""
    if not label:
        return ""
    text = re.sub(r"\[[^\]]*\]|\(\s*[a-zA-Z0-9]{1,2}\s*\)", " ", label)
    text = re.sub(r"[*#†‡]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" :.-_\t\n")
    return text


def standardize_metric_name(raw_label: str) -> str | None:
    """Map a raw table row label to one of the 13 canonical financial metrics."""
    cleaned = clean_label_text(raw_label).lower()
    if not cleaned:
        return None

    # Exact match first
    for canonical, aliases in METRIC_SYNONYMS.items():
        if cleaned == canonical.lower() or cleaned in aliases:
            return canonical

    # Substring match (avoid matching 'ebit' inside 'ebitda' or 'current assets' inside 'non-current assets')
    for canonical, aliases in METRIC_SYNONYMS.items():
        for alias in aliases:
            if canonical == "Current Assets" and "non-current" in cleaned:
                continue
            if canonical == "Current Liabilities" and "non-current" in cleaned:
                continue
            if canonical == "EBIT" and "ebitda" in cleaned:
                continue
            if re.search(rf"\b{re.escape(alias)}\b", cleaned):
                return canonical

    return None


def parse_financial_number(raw_value: str | float | int | None) -> tuple[float | None, str]:
    """
    Parse a raw financial string into a float, handling parentheses negatives,
    commas, currency symbols, and missing placeholders.

    Never replaces missing values with 0.0.
    """
    if raw_value is None:
        return None, "missing_value"

    if isinstance(raw_value, (int, float)):
        if raw_value != raw_value:  # NaN check
            return None, "missing_value"
        return float(raw_value), "valid"

    text = str(raw_value).strip()
    if text.lower() in _MISSING_TOKENS:
        return None, "missing_value"

    is_negative = False
    if text.startswith("(") and text.endswith(")"):
        is_negative = True
        text = text[1:-1].strip()

    # Strip currency symbols, spaces, commas, and trailing footnote markers
    text = re.sub(r"[₹$€£,\s*#†]", "", text)
    text = re.sub(r"^(?:INR|Rs\.?|USD|EUR|GBP)", "", text, flags=re.IGNORECASE).strip()

    if text.lower() in _MISSING_TOKENS:
        return None, "missing_value"

    if text.startswith("-"):
        is_negative = True
        text = text[1:].strip()
    elif text.startswith("+"):
        text = text[1:].strip()

    if not re.fullmatch(r"\d+(?:\.\d+)?", text):
        return None, "invalid_number"

    val = float(text)
    if is_negative and val != 0.0:
        val = -val
    return val, "valid"


def clean_and_identify_metrics(
    rows: list[ExtractedTableRow],
    filename: str = "",
) -> CleaningSummary:
    """
    Clean extracted table rows, standardize metric names, parse numbers,
    deduplicate by canonical metric, and report missing metrics without zero-filling.
    """
    matched_count = 0
    best_by_metric: dict[str, CleanedMetricRecord] = {}

    for row in rows:
        canonical = standardize_metric_name(row.raw_label)
        if not canonical:
            continue

        matched_count += 1
        parsed_val, status = parse_financial_number(row.primary_raw_value)
        record = CleanedMetricRecord(
            filename=filename or row.filename,
            metric_name=canonical,
            raw_label=clean_label_text(row.raw_label),
            raw_value_text=row.primary_raw_value,
            cleaned_value=parsed_val,
            unit_context=row.unit_context,
            source_page=row.page_number,
            status=status,
        )

        # Deduplication: keep first valid numeric occurrence; replace invalid/missing if a valid one appears.
        existing = best_by_metric.get(canonical)
        if existing is None:
            best_by_metric[canonical] = record
        elif existing.cleaned_value is None and record.cleaned_value is not None:
            best_by_metric[canonical] = record

    records = [best_by_metric[m] for m in TARGET_METRICS if m in best_by_metric]
    missing_metrics = [
        m for m in TARGET_METRICS
        if m not in best_by_metric or best_by_metric[m].cleaned_value is None
    ]

    return CleaningSummary(
        filename=filename,
        total_raw_rows=len(rows),
        matched_rows=matched_count,
        deduplicated_metrics=len(records),
        missing_metrics=missing_metrics,
        records=records,
    )
