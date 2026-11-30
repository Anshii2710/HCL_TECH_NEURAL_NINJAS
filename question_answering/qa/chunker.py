import hashlib
import re

def chunk_pages(pages, size=700, overlap=120):
    """Whitespace-token approximation; paragraph boundaries preferred, never crosses pages."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Require size > 0 and 0 <= overlap < size")
    output = []
    for page in pages:
        words = []
        ends = set()
        for para in re.split(r"\n\s*\n", page["text"].strip()):
            words.extend(para.split())
            ends.add(len(words))
        start = 0
        while start < len(words):
            limit = min(start + size, len(words))
            choices = [x for x in ends if start + size // 2 <= x <= limit]
            end = max(choices) if choices else limit
            text = " ".join(words[start:end])
            identity = "|".join(str(page[k]) for k in ("company_name", "report_name", "fiscal_year", "page_number"))
            chunk_id = hashlib.sha256((identity + "|" + str(start) + "|" + text).encode()).hexdigest()
            output.append({**page, "text": text, "chunk_id": chunk_id})
            if end == len(words): break
            start = max(start + 1, end - overlap)
    return output
