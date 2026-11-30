"""Unified CLI entry point for Annual Report Comparison & Question Answering."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from unified_paths import QA_DIR, ROOT_DIR, configure_sys_path, load_subapp

configure_sys_path()


def _run_compare(pdf_paths: list[str]) -> int:
    from database.database import AnnualReportDatabase
    from modules.comparison_engine import generate_comparison_report
    from modules.data_cleaner import clean_and_identify_metrics
    from modules.normalizer import normalize_metric_records
    from modules.pdf_validator import validate_upload_batch
    from modules.table_extractor import extract_tables_from_pdf
    from modules.text_extractor import extract_text_from_pdf
    from modules.year_validator import extract_financial_year, validate_same_financial_year

    payloads = []
    for raw_path in pdf_paths:
        p = Path(raw_path)
        if not p.is_file():
            print(f"Error: file not found: {p}", file=sys.stderr)
            return 1
        payloads.append((p.name, p.read_bytes()))

    batch = validate_upload_batch(payloads)
    if not batch["batch_valid"]:
        print("Validation failed:")
        for res in batch["results"]:
            if not res.passed:
                print(f" - {res.filename}: {'; '.join(res.rejection_reasons)}")
        return 1

    year_results = [extract_financial_year(r.extracted_sample_text, r.filename) for r in batch["results"]]
    year_check = validate_same_financial_year(year_results)
    if not year_check["same_year"]:
        print(f"Financial year check failed: {year_check['rejection_reason']}")
        return 1

    common_year = year_check["common_year"]
    db = AnnualReportDatabase()
    companies: list[str] = []
    for name, data in payloads:
        tr = extract_text_from_pdf(data, name)
        candidate_pages = []
        for sec in ("Balance Sheet", "Profit and Loss Statement", "Cash Flow Statement"):
            candidate_pages.extend(tr.financial_sections.get(sec, []))
        tbl = extract_tables_from_pdf(data, filename=name, target_pages=sorted(set(candidate_pages)) or None)
        summary = clean_and_identify_metrics(tbl.rows, tr.filename)
        norm = normalize_metric_records(summary.records, document_text_hint=tr.full_text)
        cid = db.upsert_company(tr.company_name, tr.filename, common_year, tr.reporting_period, tr.total_pages)
        db.save_metrics(cid, tr.company_name, common_year, norm)
        companies.append(tr.company_name)

    metrics_df = db.get_metrics(financial_year=common_year, company_names=companies)
    report = generate_comparison_report(metrics_df, common_year, companies)
    print(f"Comparison complete for FY {common_year}: {', '.join(companies)}")
    print(report.master_table.to_string(index=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified Annual Report Comparison & QA CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ui", help="Launch the unified Streamlit dashboard")

    cmp_p = sub.add_parser("compare", help="Run financial comparison on 3 PDF files")
    cmp_p.add_argument("pdfs", nargs=3, help="Paths to 3 annual report PDFs")

    for qa_cmd in ("ingest", "search", "ask"):
        sub.add_parser(qa_cmd, help=f"Forward '{qa_cmd}' command to question_answering CLI")

    args, remainder = parser.parse_known_args(argv)

    if args.cmd == "ui":
        return subprocess.call([sys.executable, "-m", "streamlit", "run", str(ROOT_DIR / "app.py")])
    if args.cmd == "compare":
        return _run_compare(args.pdfs)

    qa_main = load_subapp("qa_cli_main", QA_DIR / "main.py")
    qa_main.main([args.cmd, *remainder])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
