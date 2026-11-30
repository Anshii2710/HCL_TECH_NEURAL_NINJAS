"""Page-wise text, company metadata, and financial section extractor."""

from __future__ import annotations

from dataclasses import dataclass, field
import re

import pymupdf

from modules.year_validator import extract_financial_year


SECTION_PATTERNS: dict[str, list[str]] = {
    "Directors' Report": [
        "directors' report",
        "directors report",
        "board's report",
        "boards report",
        "report of the board of directors",
    ],
    "Auditor's Report": [
        "independent auditor's report",
        "independent auditors' report",
        "auditor's report",
        "auditors' report",
    ],
    "Balance Sheet": [
        "balance sheet",
        "statement of financial position",
    ],
    "Profit and Loss Statement": [
        "statement of profit and loss",
        "profit and loss statement",
        "income statement",
        "statement of income",
    ],
    "Cash Flow Statement": [
        "cash flow statement",
        "statement of cash flows",
    ],
    "Notes to Financial Statements": [
        "notes to financial statements",
        "notes to the financial statements",
        "notes forming part of the financial statements",
    ],
}

_COMPANY_SUFFIX_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9&.,'\- ]{2,65}?\s+"
    r"(?:Limited|Ltd\.?|Private Limited|Pvt\.?\s*Ltd\.?|Inc\.?|Corporation|Corp\.?|PLC|LLP))\b"
)


@dataclass
class PageText:
    """Extracted text and metadata for a single PDF page."""

    page_number: int
    text: str
    char_count: int


@dataclass
class TextExtractionResult:
    """Structured text extraction output for one annual report PDF."""

    filename: str
    company_name: str
    reporting_year: str | None
    reporting_period: str | None
    total_pages: int
    pages: list[PageText] = field(default_factory=list)
    financial_sections: dict[str, list[int]] = field(default_factory=dict)
    full_text: str = ""
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None and len(self.pages) > 0


def _clean_company_candidate(candidate: str) -> str:
    cleaned = re.sub(r"\s+", " ", candidate).strip(" ,.-:\n\t")
    # Strip common leading noise words if captured
    cleaned = re.sub(
        r"^(?:Annual Report(?:\s+of)?|Integrated Annual Report(?:\s+of)?|Welcome to)\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    return cleaned


def extract_company_name(pages: list[PageText], pdf_metadata: dict | None = None, filename: str = "") -> str:
    """
    Infer the company name from the first few pages or PDF metadata.

    Falls back to a cleaned filename stem if no explicit corporate entity name is found.
    """
    leading_text = "\n".join(p.text for p in pages[:5])
    if leading_text.strip():
        # Check line-by-line first on cover/title pages for clean entity names
        for line in leading_text.splitlines()[:80]:
            line_stripped = re.sub(r"\s+", " ", line).strip()
            if not line_stripped or len(line_stripped) > 100:
                continue
            match = _COMPANY_SUFFIX_RE.search(line_stripped)
            if match:
                candidate = _clean_company_candidate(match.group(1))
                if 4 <= len(candidate) <= 80:
                    return candidate

        # Fallback regex across full leading text
        match = _COMPANY_SUFFIX_RE.search(leading_text)
        if match:
            candidate = _clean_company_candidate(match.group(1))
            if 4 <= len(candidate) <= 80:
                return candidate

    if pdf_metadata:
        for key in ("title", "author"):
            val = (pdf_metadata.get(key) or "").strip()
            if val and len(val) >= 3 and "annual report" not in val.lower():
                return val[:80]

    stem = filename.rsplit(".", 1)[0] if "." in filename else filename
    stem = re.sub(r"[_\-]+", " ", stem).strip()
    return stem or "Unknown Company"


def identify_financial_sections(pages: list[PageText]) -> dict[str, list[int]]:
    """Map canonical financial report sections to the 1-based page numbers where they appear."""
    sections: dict[str, list[int]] = {name: [] for name in SECTION_PATTERNS}
    for page in pages:
        lower = re.sub(r"\s+", " ", page.text.lower())
        for section_name, keywords in SECTION_PATTERNS.items():
            if any(kw in lower for kw in keywords):
                sections[section_name].append(page.page_number)
    return {k: v for k, v in sections.items() if v}


def extract_text_from_pdf(file_bytes: bytes, filename: str = "") -> TextExtractionResult:
    """
    Extract page-wise text, company name, reporting year, and financial sections from a PDF.
    """
    if not file_bytes:
        return TextExtractionResult(
            filename=filename,
            company_name="Unknown Company",
            reporting_year=None,
            reporting_period=None,
            total_pages=0,
            error=f"{filename}: Empty PDF bytes.",
        )

    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        return TextExtractionResult(
            filename=filename,
            company_name="Unknown Company",
            reporting_year=None,
            reporting_period=None,
            total_pages=0,
            error=f"{filename}: Failed to open PDF for text extraction ({exc}).",
        )

    try:
        pages: list[PageText] = []
        for idx in range(doc.page_count):
            page = doc.load_page(idx)
            raw_text = page.get_text("text") or ""
            pages.append(
                PageText(
                    page_number=idx + 1,
                    text=raw_text,
                    char_count=len(raw_text.strip()),
                )
            )

        full_text = "\n\n".join(p.text for p in pages if p.text.strip())
        company_name = extract_company_name(pages, doc.metadata, filename)
        year_res = extract_financial_year(full_text, filename)
        sections = identify_financial_sections(pages)

        return TextExtractionResult(
            filename=filename,
            company_name=company_name,
            reporting_year=year_res.canonical_year,
            reporting_period=year_res.reporting_period,
            total_pages=doc.page_count,
            pages=pages,
            financial_sections=sections,
            full_text=full_text,
        )
    except Exception as exc:
        return TextExtractionResult(
            filename=filename,
            company_name="Unknown Company",
            reporting_year=None,
            reporting_period=None,
            total_pages=0,
            error=f"{filename}: Text extraction failed ({exc}).",
        )
    finally:
        doc.close()
