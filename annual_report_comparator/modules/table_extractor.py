"""Financial table extraction module using pdfplumber (with Camelot support if available)."""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import re
from typing import Iterable

import pdfplumber


TARGET_METRICS: list[str] = [
    "Revenue",
    "Total Income",
    "EBITDA",
    "EBIT",
    "Net Profit",
    "Total Assets",
    "Total Liabilities",
    "Shareholders' Equity",
    "Current Assets",
    "Current Liabilities",
    "Operating Cash Flow",
    "Investing Cash Flow",
    "Financing Cash Flow",
]

# Keywords used to spot financial-statement pages before running expensive table extraction.
_FINANCIAL_PAGE_HINTS = (
    "balance sheet",
    "profit and loss",
    "income statement",
    "cash flow",
    "revenue",
    "total income",
    "ebitda",
    "total assets",
    "shareholders",
    "current assets",
    "current liabilities",
    "operating activities",
)

_UNIT_CONTEXT_RE = re.compile(
    r"(?:₹|Rs\.?|INR|USD|\$|EUR|€|GBP|£)?\s*(?:in|amounts?\s+in)?\s*"
    r"(Crores?|Cr\.?|Lakhs?|Millions?|Mn|Billions?|Bn|Thousands?)",
    re.IGNORECASE,
)


@dataclass
class ExtractedTableRow:
    """Single row extracted from a PDF financial table with page traceability."""

    filename: str
    page_number: int
    table_index: int
    raw_label: str
    raw_values: list[str]
    primary_raw_value: str | None
    unit_context: str | None = None


@dataclass
class TableExtractionResult:
    """Container for all tables and candidate financial rows extracted from one PDF."""

    filename: str
    pages_scanned: list[int] = field(default_factory=list)
    tables_found: int = 0
    rows: list[ExtractedTableRow] = field(default_factory=list)
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None


def _detect_unit_context(page_text: str) -> str | None:
    """Extract unit/currency hint (e.g., 'INR Crores', 'USD Millions') from page header/text."""
    if not page_text:
        return None
    header_slice = page_text[:1500]
    match = _UNIT_CONTEXT_RE.search(header_slice)
    if match:
        return re.sub(r"\s+", " ", match.group(0)).strip()
    return None


def _pick_primary_value(cells: list[str]) -> str | None:
    """
    Pick the first cell that looks like a numeric financial figure (current reporting period
    is typically the first numeric column in annual report tables).
    """
    for cell in cells:
        cleaned = cell.strip()
        if not cleaned:
            continue
        if re.search(r"\d", cleaned):
            return cleaned
    return None


def _clean_cell(cell: str | None) -> str:
    if cell is None:
        return ""
    return re.sub(r"\s+", " ", str(cell)).strip()


def select_candidate_pages(
    pages_text: Iterable[tuple[int, str]],
    target_pages: list[int] | None = None,
) -> list[int]:
    """
    Select 1-based page numbers likely to contain financial tables.

    If target_pages is provided, those are prioritized; otherwise pages containing
    financial statement hints are selected.
    """
    if target_pages:
        return sorted(set(target_pages))

    selected: list[int] = []
    for page_num, text in pages_text:
        lower = (text or "").lower()
        if any(hint in lower for hint in _FINANCIAL_PAGE_HINTS):
            selected.append(page_num)
    return selected


def extract_tables_from_pdf(
    file_bytes: bytes,
    filename: str = "",
    target_pages: list[int] | None = None,
) -> TableExtractionResult:
    """
    Extract financial tables from a PDF using pdfplumber, preserving raw cell values,
    unit context, and 1-based source page numbers.
    """
    if not file_bytes:
        return TableExtractionResult(filename=filename, error=f"{filename}: Empty PDF bytes.")

    rows: list[ExtractedTableRow] = []
    pages_scanned: list[int] = []
    tables_found = 0

    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            total_pages = len(pdf.pages)
            if total_pages == 0:
                return TableExtractionResult(filename=filename, error=f"{filename}: PDF has 0 pages.")

            if target_pages:
                candidate_pages = [p for p in sorted(set(target_pages)) if 1 <= p <= total_pages]
            else:
                page_texts = [
                    (idx + 1, pdf.pages[idx].extract_text() or "")
                    for idx in range(total_pages)
                ]
                candidate_pages = select_candidate_pages(page_texts)
                # If no hints matched (e.g., compact test PDF), scan all pages up to 40.
                if not candidate_pages:
                    candidate_pages = list(range(1, min(total_pages, 40) + 1))

            for page_num in candidate_pages:
                pages_scanned.append(page_num)
                page = pdf.pages[page_num - 1]
                page_text = page.extract_text() or ""
                unit_ctx = _detect_unit_context(page_text)

                extracted_tables = page.extract_tables() or []
                # Fallback to text-based table strategy if default line-based finds nothing
                if not extracted_tables:
                    extracted_tables = (
                        page.extract_tables(
                            table_settings={
                                "vertical_strategy": "text",
                                "horizontal_strategy": "text",
                            }
                        )
                        or []
                    )

                for tbl_idx, table in enumerate(extracted_tables, start=1):
                    if not table:
                        continue
                    tables_found += 1
                    for raw_row in table:
                        if not raw_row:
                            continue
                        cleaned_cells = [_clean_cell(c) for c in raw_row]
                        non_empty = [c for c in cleaned_cells if c]
                        if len(non_empty) < 2:
                            continue
                        label = cleaned_cells[0]
                        if not label:
                            # Sometimes first column is a row number or blank spacer
                            label = non_empty[0]
                            value_cells = non_empty[1:]
                        else:
                            value_cells = cleaned_cells[1:]

                        if not label or not any(re.search(r"\d", c) for c in value_cells):
                            continue

                        primary_val = _pick_primary_value(value_cells)
                        rows.append(
                            ExtractedTableRow(
                                filename=filename,
                                page_number=page_num,
                                table_index=tbl_idx,
                                raw_label=label,
                                raw_values=value_cells,
                                primary_raw_value=primary_val,
                                unit_context=unit_ctx,
                            )
                        )

        return TableExtractionResult(
            filename=filename,
            pages_scanned=pages_scanned,
            tables_found=tables_found,
            rows=rows,
        )
    except Exception as exc:
        return TableExtractionResult(
            filename=filename,
            pages_scanned=pages_scanned,
            tables_found=tables_found,
            rows=rows,
            error=f"{filename}: Table extraction failed ({exc}).",
        )
