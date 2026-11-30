"""Currency and financial unit detection and normalization (target: INR Crores)."""

from __future__ import annotations

from dataclasses import dataclass
import re

from modules.data_cleaner import CleanedMetricRecord


TARGET_UNIT = "INR Crores"

# Multipliers to convert an INR-denominated unit into INR Crores.
_INR_UNIT_MULTIPLIERS: dict[str, float] = {
    "Crores": 1.0,
    "Lakhs": 0.01,
    "Millions": 0.1,
    "Billions": 100.0,
    "Thousands": 0.0001,
    "Absolute": 1e-7,
}

_CURRENCY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?:₹|Rs\.?|INR)\b", re.IGNORECASE), "INR"),
    (re.compile(r"(?:\$|USD)\b", re.IGNORECASE), "USD"),
    (re.compile(r"(?:€|EUR)\b", re.IGNORECASE), "EUR"),
    (re.compile(r"(?:£|GBP)\b", re.IGNORECASE), "GBP"),
]

_UNIT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:crores?|cr\.?)\b", re.IGNORECASE), "Crores"),
    (re.compile(r"\b(?:lakhs?|lacs?)\b", re.IGNORECASE), "Lakhs"),
    (re.compile(r"\b(?:billions?|bn)\b", re.IGNORECASE), "Billions"),
    (re.compile(r"\b(?:millions?|mn)\b", re.IGNORECASE), "Millions"),
    (re.compile(r"\b(?:thousands?|'000)\b", re.IGNORECASE), "Thousands"),
]


@dataclass
class NormalizedMetricRecord:
    """Metric record preserving original values/units alongside normalized INR Crores."""

    filename: str
    metric_name: str
    raw_label: str
    original_value: float | None
    original_value_text: str | None
    original_unit: str
    currency: str
    normalized_value: float | None
    normalized_unit: str | None
    source_page: int
    processing_status: str


def detect_currency_and_unit(
    unit_context: str | None,
    raw_value_text: str | None = None,
    document_text_hint: str = "",
) -> tuple[str, str]:
    """
    Detect currency ('INR', 'USD', etc.) and scale ('Crores', 'Lakhs', 'Millions', 'Billions', etc.).
    """
    combined = " ".join(
        part for part in (unit_context or "", raw_value_text or "", document_text_hint[:3000]) if part
    )

    currency = "INR"
    for pattern, code in _CURRENCY_PATTERNS:
        if pattern.search(unit_context or "") or pattern.search(raw_value_text or ""):
            currency = code
            break
    else:
        for pattern, code in _CURRENCY_PATTERNS:
            if pattern.search(combined):
                currency = code
                break

    unit = "Absolute"
    for pattern, unit_name in _UNIT_PATTERNS:
        if pattern.search(unit_context or ""):
            unit = unit_name
            break
    else:
        for pattern, unit_name in _UNIT_PATTERNS:
            if pattern.search(combined):
                unit = unit_name
                break

    return currency, unit


def normalize_value(
    value: float | None,
    currency: str,
    unit: str,
) -> tuple[float | None, str | None, str]:
    """
    Convert INR-denominated values to INR Crores.

    Does NOT perform unsupported foreign currency conversions.
    """
    if value is None:
        return None, None, "missing_value"

    if currency != "INR":
        return None, f"{currency} {unit}", "unsupported_currency"

    multiplier = _INR_UNIT_MULTIPLIERS.get(unit)
    if multiplier is None:
        return None, f"{currency} {unit}", "unsupported_unit"

    normalized = round(value * multiplier, 4)
    return normalized, TARGET_UNIT, "normalized"


def normalize_metric_records(
    cleaned_records: list[CleanedMetricRecord],
    document_text_hint: str = "",
) -> list[NormalizedMetricRecord]:
    """Normalize a list of cleaned metric records while preserving original values and units."""
    results: list[NormalizedMetricRecord] = []
    for rec in cleaned_records:
        currency, unit = detect_currency_and_unit(
            rec.unit_context,
            rec.raw_value_text,
            document_text_hint=document_text_hint,
        )
        norm_val, norm_unit, norm_status = normalize_value(rec.cleaned_value, currency, unit)
        final_status = rec.status if rec.cleaned_value is None else norm_status

        results.append(
            NormalizedMetricRecord(
                filename=rec.filename,
                metric_name=rec.metric_name,
                raw_label=rec.raw_label,
                original_value=rec.cleaned_value,
                original_value_text=rec.raw_value_text,
                original_unit=f"{currency} {unit}",
                currency=currency,
                normalized_value=norm_val,
                normalized_unit=norm_unit,
                source_page=rec.source_page,
                processing_status=final_status,
            )
        )
    return results
