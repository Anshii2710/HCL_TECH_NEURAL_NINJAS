# Annual Report Comparison System

End-to-end Python and Streamlit application for validating, extracting, normalizing, storing, and comparing financial information across three corporate annual reports from the same financial year.

## Project Structure

```
annual_report_comparator/
├── app.py
├── requirements.txt
├── README.md
├── modules/
│   ├── __init__.py
│   ├── pdf_validator.py
│   ├── year_validator.py
│   ├── document_classifier.py
│   ├── text_extractor.py
│   ├── table_extractor.py
│   ├── data_cleaner.py
│   ├── normalizer.py
│   ├── comparison_engine.py
│   └── visualizations.py
├── database/
│   ├── __init__.py
│   └── database.py
├── data/
│   └── annual_reports.db
└── tests/
    └── test_phase1_validation.py
```

## Setup & Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Run Tests

```bash
pytest tests/ -v
```
