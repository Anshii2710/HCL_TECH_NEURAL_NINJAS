"""PDF upload, integrity, and scanned-document validation module."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import fitz  # PyMuPDF


REQUIRED_FILE_COUNT = 3
DEFAULT_MIN_CHARS_PER_PAGE = 40
DEFAULT_MIN_TEXT_PAGE_RATIO = 0.40
DEFAULT_MAX_SAMPLE_PAGES = 30


@dataclass
class PageTextStat:
    """Text extraction statistics for a single PDF page."""

    page_number: int
    char_count: int
    has_text: bool


@dataclass
class PDFValidationResult:
    """Validation result for a single uploaded PDF."""

    filename: str
    is_valid_extension: bool
    is_valid_pdf: bool
    is_encrypted: bool
    is_scanned: bool
    page_count: int = 0
    pages_checked: int = 0
    text_pages: int = 0
    image_only_pages: int = 0
    avg_chars_per_page: float = 0.0
    text_page_ratio: float = 0.0
    extracted_sample_text: str = ""
    rejection_reasons: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return (
            self.is_valid_extension
            and self.is_valid_pdf
            and not self.is_encrypted
            and not self.is_scanned
            and not self.rejection_reasons
        )


def validate_extension(filename: str) -> bool:
    """Return True if the filename has a .pdf extension (case-insensitive)."""
    if not filename:
        return False
    return Path(filename).suffix.lower() == ".pdf"


def validate_pdf_integrity(file_bytes: bytes, filename: str) -> tuple[bool, bool, int, str | None]:
    """
    Validate that file_bytes represent a non-empty, unencrypted, readable PDF.

    Returns:
        (is_valid_pdf, is_encrypted, page_count, error_message)
    """
    if not file_bytes:
        return False, False, 0, f"{filename}: Uploaded file is empty."

    if not file_bytes.lstrip().startswith(b"%PDF-"):
        return False, False, 0, f"{filename}: File does not have a valid PDF header."

    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        return False, False, 0, f"{filename}: Corrupted or unreadable PDF ({exc})."

    try:
        if doc.is_encrypted:
            return False, True, doc.page_count, f"{filename}: PDF is password-protected/encrypted."

        page_count = doc.page_count
        if page_count <= 0:
            return False, False, 0, f"{filename}: PDF contains zero pages."

        # Touch first page to verify page tree integrity.
        _ = doc.load_page(0).get_text("text")
        return True, False, page_count, None
    except Exception as exc:
        return False, False, 0, f"{filename}: Failed to read PDF pages ({exc})."
    finally:
        doc.close()


def detect_scanned_pdf(
    file_bytes: bytes,
    min_chars_per_page: int = DEFAULT_MIN_CHARS_PER_PAGE,
    min_text_page_ratio: float = DEFAULT_MIN_TEXT_PAGE_RATIO,
    max_pages_to_sample: int | None = None,
) -> dict:
    """
    Inspect extractable text on each page using PyMuPDF to detect scanned/image-only PDFs.

    Args:
        file_bytes: Raw PDF bytes.
        min_chars_per_page: Minimum non-whitespace characters for a page to count as text-bearing.
        min_text_page_ratio: Minimum fraction of checked pages that must contain extractable text.
        max_pages_to_sample: Optional cap for very large documents; None checks all pages.

    Returns:
        Dictionary with page-level stats, is_scanned flag, and sample extracted text.
    """
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    try:
        total_pages = doc.page_count
        if total_pages == 0:
            return {
                "is_scanned": True,
                "page_count": 0,
                "pages_checked": 0,
                "text_pages": 0,
                "image_only_pages": 0,
                "avg_chars_per_page": 0.0,
                "text_page_ratio": 0.0,
                "page_stats": [],
                "sample_text": "",
            }

        indices = list(range(total_pages))
        if max_pages_to_sample is not None and total_pages > max_pages_to_sample:
            indices = indices[:max_pages_to_sample]

        page_stats: list[PageTextStat] = []
        text_chunks: list[str] = []
        financial_chunks: list[str] = []
        total_chars = 0
        text_pages = 0

        for idx in indices:
            page = doc.load_page(idx)
            raw_text = page.get_text("text") or ""
            stripped_len = len("".join(raw_text.split()))
            has_text = stripped_len >= min_chars_per_page
            if has_text:
                text_pages += 1
            total_chars += stripped_len
            page_stats.append(
                PageTextStat(page_number=idx + 1, char_count=stripped_len, has_text=has_text)
            )
            if idx < DEFAULT_MAX_SAMPLE_PAGES and raw_text.strip():
                text_chunks.append(raw_text)
            elif raw_text.strip() and len(financial_chunks) < 12:
                normalized = " ".join(raw_text.lower().split())
                if any(term in normalized for term in ("consolidated balance sheet", "statement of profit and loss", "statement of cash flows", "independent auditor")):
                    financial_chunks.append(raw_text)

        pages_checked = len(indices)
        image_only_pages = pages_checked - text_pages
        avg_chars = total_chars / pages_checked if pages_checked else 0.0
        text_ratio = text_pages / pages_checked if pages_checked else 0.0

        # A document is considered scanned if either too few pages have text or total text is negligible.
        is_scanned = text_pages == 0 or text_ratio < min_text_page_ratio

        return {
            "is_scanned": is_scanned,
            "page_count": total_pages,
            "pages_checked": pages_checked,
            "text_pages": text_pages,
            "image_only_pages": image_only_pages,
            "avg_chars_per_page": round(avg_chars, 2),
            "text_page_ratio": round(text_ratio, 4),
            "page_stats": page_stats,
            "sample_text": "\n".join(text_chunks + financial_chunks),
        }
    finally:
        doc.close()


def validate_single_pdf(
    filename: str,
    file_bytes: bytes,
    min_chars_per_page: int = DEFAULT_MIN_CHARS_PER_PAGE,
    min_text_page_ratio: float = DEFAULT_MIN_TEXT_PAGE_RATIO,
) -> PDFValidationResult:
    """Run extension, integrity, and scanned-PDF checks for one uploaded PDF."""
    reasons: list[str] = []

    valid_ext = validate_extension(filename)
    if not valid_ext:
        reasons.append(f"{filename}: Invalid file extension. Only .pdf files are supported.")
        return PDFValidationResult(
            filename=filename,
            is_valid_extension=False,
            is_valid_pdf=False,
            is_encrypted=False,
            is_scanned=False,
            rejection_reasons=reasons,
        )

    is_valid_pdf, is_encrypted, page_count, integrity_err = validate_pdf_integrity(
        file_bytes, filename
    )
    if not is_valid_pdf:
        if integrity_err:
            reasons.append(integrity_err)
        return PDFValidationResult(
            filename=filename,
            is_valid_extension=True,
            is_valid_pdf=False,
            is_encrypted=is_encrypted,
            is_scanned=False,
            page_count=page_count,
            rejection_reasons=reasons,
        )

    scan_info = detect_scanned_pdf(
        file_bytes,
        min_chars_per_page=min_chars_per_page,
        min_text_page_ratio=min_text_page_ratio,
    )
    if scan_info["is_scanned"]:
        reasons.append(
            f"{filename}: Scanned or image-only PDF detected "
            f"({scan_info['text_pages']}/{scan_info['pages_checked']} pages have extractable text). "
            "Scanned PDFs are rejected in this version."
        )

    return PDFValidationResult(
        filename=filename,
        is_valid_extension=True,
        is_valid_pdf=True,
        is_encrypted=False,
        is_scanned=scan_info["is_scanned"],
        page_count=scan_info["page_count"],
        pages_checked=scan_info["pages_checked"],
        text_pages=scan_info["text_pages"],
        image_only_pages=scan_info["image_only_pages"],
        avg_chars_per_page=scan_info["avg_chars_per_page"],
        text_page_ratio=scan_info["text_page_ratio"],
        extracted_sample_text=scan_info["sample_text"],
        rejection_reasons=reasons,
    )


def validate_upload_batch(files: Iterable[tuple[str, bytes]]) -> dict:
    """
    Validate that exactly three PDF files are uploaded and each passes integrity and scan checks.

    Args:
        files: Iterable of (filename, file_bytes) tuples.

    Returns:
        Dictionary with batch_valid, count_valid, results, and errors.
    """
    file_list = list(files)
    errors: list[str] = []

    if len(file_list) != REQUIRED_FILE_COUNT:
        errors.append(
            f"Exactly {REQUIRED_FILE_COUNT} PDF annual reports are required, "
            f"but {len(file_list)} file(s) were provided."
        )

    results = [validate_single_pdf(name, data) for name, data in file_list]
    for res in results:
        errors.extend(res.rejection_reasons)

    batch_valid = len(file_list) == REQUIRED_FILE_COUNT and all(r.passed for r in results)
    return {
        "batch_valid": batch_valid,
        "file_count": len(file_list),
        "required_count": REQUIRED_FILE_COUNT,
        "results": results,
        "errors": errors,
    }
