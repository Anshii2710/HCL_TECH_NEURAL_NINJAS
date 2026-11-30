import logging
import re
import fitz

log = logging.getLogger(__name__)

def extract_pages(path, company_name, report_name, fiscal_year):
    """Extract one based PDF pages; failures and empty pages are logged."""
    pages = []
    try:
        with fitz.open(path) as pdf:
            for i, page in enumerate(pdf):
                try:
                    text = page.get_text("text", sort=True)
                    if not text.strip():
                        log.warning("Empty page %s:%s", path, i + 1)
                        continue
                    pages.append(dict(text=text, company_name=company_name,
                        report_name=report_name, fiscal_year=fiscal_year,
                        page_number=i + 1, section_name=""))
                except Exception:
                    log.exception("Cannot extract %s page %s", path, i + 1)
    except Exception:
        log.exception("Cannot open PDF %s", path)
        raise
    return pages

def clean_text(text):
    # Preserve paragraph breaks and financial punctuation and numbers.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)
    return re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text).strip()
