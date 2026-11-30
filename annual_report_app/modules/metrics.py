"""Conservative extraction of a comparable metric from financial statements."""
import re
import fitz

TITLE = re.compile(r"consolidated\s+statement\s+of\s+profit\s+and\s+loss", re.I)
ROW = re.compile(r"^\s*revenue\s+from\s+operations\s*$", re.I)
NUMBER = re.compile(r"^\s*\(?\s*\d[\d,]*(?:\.\d+)?\s*\)?\s*$")


def extract_revenue_from_page(text, fiscal_end):
    """Return a candidate only for a clear two-year, crore-denominated statement."""
    if not TITLE.search(text) or not re.search(r"\bcrores?\b", text, re.I):
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    row_indices = [i for i, line in enumerate(lines) if ROW.fullmatch(line)]
    if len(row_indices) != 1:
        return None
    row = row_indices[0]
    years = re.findall(r"\b20\d{2}\b", " ".join(lines[max(0, row - 16):row]))
    years = [int(value) for value in years]
    # Multiple identical year mentions are common in running headers.
    sequence = [value for i, value in enumerate(years) if not i or value != years[i - 1]]
    if sequence[-2:] != [fiscal_end, fiscal_end - 1]:
        return None
    after = lines[row + 1:row + 8]
    numbers = []
    for line in after:
        if not NUMBER.fullmatch(line):
            if numbers:
                break
            continue
        raw = line.replace(",", "").strip()
        if raw.startswith("("):
            continue
        number = float(raw)
        # Small ungrouped values and decimals are usually note numbers. Do not
        # guess for small companies or ungrouped values.
        if "," in line and number >= 1000:
            numbers.append((number, line))
        elif numbers:
            break
    if len(numbers) != 2:
        return None
    return {"value": numbers[0][0], "previous_value": numbers[1][0],
            "source_row": "Revenue from operations | " + " | ".join(n[1] for n in numbers),
            "unit": "crore", "basis": "consolidated"}


def extract_revenue(file_bytes, fiscal_end):
    candidates = []
    with fitz.open(stream=file_bytes, filetype="pdf") as pdf:
        for page in pdf:
            candidate = extract_revenue_from_page(page.get_text("text"), fiscal_end)
            if candidate:
                candidates.append({**candidate, "page_number": page.number + 1})
    if len(candidates) != 1:
        return None, f"Expected one unambiguous consolidated statement, found {len(candidates)}."
    return candidates[0], None
