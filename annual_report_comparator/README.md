# Annual Report Comparison System

End-to-end Python and Streamlit application that validates, extracts, cleans, normalizes, stores, and compares financial metrics across **three corporate annual report PDFs** from the same financial year.

## Project Structure

```text
annual_report_comparator/
├── app.py                              # 8-section Streamlit Comparison Dashboard
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── modules/
│   ├── __init__.py
│   ├── pdf_validator.py                # 3-file batch, extension, integrity, and scanned-PDF checks
│   ├── year_validator.py               # Financial year extraction & cross-report matching
│   ├── document_classifier.py          # Keyword + Sentence Transformer annual report classifier
│   ├── text_extractor.py               # Page-wise text, company name, and section detection
│   ├── table_extractor.py              # Financial table & 13-metric extraction with page numbers
│   ├── data_cleaner.py                 # Label standardization, parentheses negatives, missing-value safety
│   ├── normalizer.py                   # Currency/unit detection & normalization to INR Crores
│   ├── comparison_engine.py            # Multi-company comparison tables (Revenue, Profit, EBITDA, etc.)
│   └── visualizations.py               # Interactive Plotly comparison charts
├── database/
│   ├── __init__.py
│   └── database.py                     # SQLite schema (Companies, Financial_Metrics, Extraction_Logs)
├── data/
│   └── annual_reports.db               # SQLite database (auto-created on run)
└── tests/
    ├── test_phase1_validation.py       # Phase 1 unit tests
    ├── test_phase2_3_4_pipeline.py     # Phases 2–4 unit tests
    └── test_phase5_6_7_8_e2e.py        # Phases 5–8 end-to-end tests
```

## Setup & Run

```bash
cd annual_report_comparator
pip install -r requirements.txt
streamlit run app.py
```

## Run All Tests

```bash
pytest tests/ -v
```
