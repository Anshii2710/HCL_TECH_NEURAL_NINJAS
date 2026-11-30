import fitz
from modules.metrics import extract_revenue, extract_revenue_from_page


STATEMENT = """Consolidated Statement of Profit and Loss
(INR crore)
Year ended 31 March 2026
Year ended 31 March 2025
Revenue from operations
2.18
1,78,650
1,62,990
Other income
4,322
"""


def test_extract_statement_and_preserve_page():
    pdf = fitz.open()
    pdf.new_page()
    page = pdf.new_page()
    page.insert_text((40, 60), STATEMENT)
    data = pdf.tobytes()
    pdf.close()
    result, error = extract_revenue(data, 2026)
    assert error is None
    assert result["value"] == 178650
    assert result["page_number"] == 2


def test_rejects_wrong_year_and_standalone_statement():
    assert extract_revenue_from_page(STATEMENT, 2025) is None
    assert extract_revenue_from_page(STATEMENT.replace("Consolidated", "Standalone"), 2026) is None
    assert extract_revenue_from_page(STATEMENT.replace("INR crore", "USD million"), 2026) is None


def test_rejects_multiple_statement_candidates():
    pdf = fitz.open()
    for _ in range(2):
        page = pdf.new_page()
        page.insert_text((40, 60), STATEMENT)
    data = pdf.tobytes()
    pdf.close()
    result, error = extract_revenue(data, 2026)
    assert result is None
    assert "found 2" in error
