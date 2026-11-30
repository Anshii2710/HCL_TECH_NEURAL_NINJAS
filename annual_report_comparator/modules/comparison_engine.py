"""Financial comparison engine across three companies."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from modules.table_extractor import TARGET_METRICS


COMPARISON_GROUPS: dict[str, list[str]] = {
    "revenue": ["Revenue", "Total Income"],
    "profit": ["Net Profit", "EBIT"],
    "ebitda": ["EBITDA"],
    "assets_liabilities": [
        "Total Assets",
        "Total Liabilities",
        "Shareholders' Equity",
        "Current Assets",
        "Current Liabilities",
    ],
    "cash_flow": [
        "Operating Cash Flow",
        "Investing Cash Flow",
        "Financing Cash Flow",
    ],
}


@dataclass
class ComparisonReport:
    """Structured comparison tables and metadata across the three companies."""

    financial_year: str
    companies: list[str]
    unit_label: str
    master_table: pd.DataFrame
    revenue_table: pd.DataFrame
    profit_table: pd.DataFrame
    ebitda_table: pd.DataFrame
    assets_liabilities_table: pd.DataFrame
    cash_flow_table: pd.DataFrame
    traceability_table: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def _build_pivot_table(
    metrics_df: pd.DataFrame,
    companies: list[str],
    metric_list: list[str],
    value_col: str = "normalized_value",
) -> pd.DataFrame:
    """
    Build a company-wise comparison DataFrame indexed by Metric with one column per company.

    Missing values are preserved as NaN (never zero-filled).
    """
    subset = metrics_df[metrics_df["metric_name"].isin(metric_list)].copy()
    rows: list[dict] = []
    for metric in metric_list:
        row: dict[str, object] = {"Metric": metric}
        metric_rows = subset[subset["metric_name"] == metric]
        for company in companies:
            comp_match = metric_rows[metric_rows["company_name"] == company]
            if comp_match.empty:
                row[company] = pd.NA
            else:
                val = comp_match.iloc[0][value_col]
                row[company] = float(val) if pd.notna(val) else pd.NA
        rows.append(row)

    df = pd.DataFrame(rows)
    for company in companies:
        df[company] = pd.to_numeric(df[company], errors="coerce")
    return df


def _build_traceability_table(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean traceability table showing original, normalized, unit, and page info."""
    if metrics_df.empty:
        return pd.DataFrame(
            columns=[
                "Company",
                "Metric",
                "Raw Label",
                "Original Value",
                "Original Unit",
                "Normalized Value",
                "Normalized Unit",
                "Source Page",
                "Status",
            ]
        )

    cols = {
        "company_name": "Company",
        "metric_name": "Metric",
        "raw_metric_label": "Raw Label",
        "original_value": "Original Value",
        "original_unit": "Original Unit",
        "normalized_value": "Normalized Value",
        "normalized_unit": "Normalized Unit",
        "source_page": "Source Page",
        "processing_status": "Status",
    }
    available = [c for c in cols if c in metrics_df.columns]
    return metrics_df[available].rename(columns=cols).reset_index(drop=True)


def generate_comparison_report(
    metrics_df: pd.DataFrame,
    financial_year: str,
    companies: list[str] | None = None,
) -> ComparisonReport:
    """
    Generate company-wise comparison tables across Revenue, Profit, EBITDA,
    Assets & Liabilities, and Cash Flow.
    """
    warnings: list[str] = []

    if metrics_df.empty:
        company_list = companies or []
        empty_df = pd.DataFrame(columns=["Metric"] + company_list)
        return ComparisonReport(
            financial_year=financial_year,
            companies=company_list,
            unit_label="INR Crores",
            master_table=empty_df,
            revenue_table=empty_df,
            profit_table=empty_df,
            ebitda_table=empty_df,
            assets_liabilities_table=empty_df,
            cash_flow_table=empty_df,
            traceability_table=_build_traceability_table(metrics_df),
            warnings=["No financial metrics available for comparison."],
        )

    company_list = companies or sorted(metrics_df["company_name"].dropna().unique().tolist())

    # Check if any company has unsupported foreign currency entries
    unsupported = metrics_df[metrics_df["processing_status"] == "unsupported_currency"]
    if not unsupported.empty:
        affected = sorted(unsupported["company_name"].unique().tolist())
        warnings.append(
            "Unsupported currency conversion skipped for: "
            + ", ".join(affected)
            + ". Normalized values are omitted where FX conversion is not supported."
        )

    # Check missing metrics per company
    for company in company_list:
        comp_df = metrics_df[
            (metrics_df["company_name"] == company) & (metrics_df["normalized_value"].notna())
        ]
        present = set(comp_df["metric_name"].tolist())
        missing_count = len(TARGET_METRICS) - len(present)
        if missing_count > 0:
            warnings.append(
                f"{company}: {len(present)}/{len(TARGET_METRICS)} normalized metrics available "
                f"({missing_count} missing or non-convertible)."
            )

    master_table = _build_pivot_table(metrics_df, company_list, TARGET_METRICS)
    revenue_table = _build_pivot_table(metrics_df, company_list, COMPARISON_GROUPS["revenue"])
    profit_table = _build_pivot_table(metrics_df, company_list, COMPARISON_GROUPS["profit"])
    ebitda_table = _build_pivot_table(metrics_df, company_list, COMPARISON_GROUPS["ebitda"])
    assets_liab_table = _build_pivot_table(
        metrics_df, company_list, COMPARISON_GROUPS["assets_liabilities"]
    )
    cash_flow_table = _build_pivot_table(metrics_df, company_list, COMPARISON_GROUPS["cash_flow"])
    traceability_table = _build_traceability_table(metrics_df)

    return ComparisonReport(
        financial_year=financial_year,
        companies=company_list,
        unit_label="INR Crores",
        master_table=master_table,
        revenue_table=revenue_table,
        profit_table=profit_table,
        ebitda_table=ebitda_table,
        assets_liabilities_table=assets_liab_table,
        cash_flow_table=cash_flow_table,
        traceability_table=traceability_table,
        warnings=warnings,
    )
