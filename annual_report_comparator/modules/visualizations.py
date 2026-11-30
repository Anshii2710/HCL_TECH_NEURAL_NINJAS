"""Interactive Plotly comparison charts for the Annual Report Comparison System."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from modules.comparison_engine import ComparisonReport


def _melt_for_plot(table_df: pd.DataFrame, companies: list[str]) -> pd.DataFrame:
    """Reshape wide comparison table (Metric x Companies) into tidy long format, dropping NaNs."""
    if table_df.empty or not companies:
        return pd.DataFrame(columns=["Metric", "Company", "Value"])

    valid_cols = [c for c in companies if c in table_df.columns]
    if not valid_cols:
        return pd.DataFrame(columns=["Metric", "Company", "Value"])

    melted = table_df.melt(
        id_vars=["Metric"],
        value_vars=valid_cols,
        var_name="Company",
        value_name="Value",
    )
    melted["Value"] = pd.to_numeric(melted["Value"], errors="coerce")
    return melted.dropna(subset=["Value"])


def _grouped_bar_chart(
    table_df: pd.DataFrame,
    companies: list[str],
    title: str,
    unit_label: str,
    financial_year: str,
) -> go.Figure:
    """Create a grouped bar chart with proper title, units, legend, and company names."""
    long_df = _melt_for_plot(table_df, companies)
    if long_df.empty:
        fig = go.Figure()
        fig.update_layout(
            title=f"{title} ({financial_year})",
            annotations=[
                {
                    "text": "No normalized numeric data available for this metric group.",
                    "xref": "paper",
                    "yref": "paper",
                    "showarrow": False,
                    "font": {"size": 14},
                }
            ],
        )
        return fig

    fig = px.bar(
        long_df,
        x="Metric",
        y="Value",
        color="Company",
        barmode="group",
        text_auto=".2f",
        title=f"{title} ({financial_year})",
        labels={"Value": f"Amount ({unit_label})", "Metric": "Financial Metric", "Company": "Company"},
    )
    fig.update_layout(
        legend_title_text="Company",
        xaxis_title="Financial Metric",
        yaxis_title=f"Amount ({unit_label})",
        hovermode="x unified",
        template="plotly_white",
    )
    return fig


def create_revenue_chart(report: ComparisonReport) -> go.Figure:
    """Generate Revenue & Total Income comparison bar chart."""
    return _grouped_bar_chart(
        report.revenue_table,
        report.companies,
        "Revenue & Total Income Comparison",
        report.unit_label,
        report.financial_year,
    )


def create_net_profit_chart(report: ComparisonReport) -> go.Figure:
    """Generate Net Profit & EBIT comparison bar chart."""
    return _grouped_bar_chart(
        report.profit_table,
        report.companies,
        "Net Profit & EBIT Comparison",
        report.unit_label,
        report.financial_year,
    )


def create_ebitda_chart(report: ComparisonReport) -> go.Figure:
    """Generate EBITDA comparison bar chart."""
    return _grouped_bar_chart(
        report.ebitda_table,
        report.companies,
        "EBITDA Comparison",
        report.unit_label,
        report.financial_year,
    )


def create_assets_liabilities_chart(report: ComparisonReport) -> go.Figure:
    """Generate Assets, Liabilities & Equity comparison bar chart."""
    return _grouped_bar_chart(
        report.assets_liabilities_table,
        report.companies,
        "Assets, Liabilities & Equity Comparison",
        report.unit_label,
        report.financial_year,
    )


def create_cash_flow_chart(report: ComparisonReport) -> go.Figure:
    """Generate Operating, Investing & Financing Cash Flow comparison bar chart."""
    return _grouped_bar_chart(
        report.cash_flow_table,
        report.companies,
        "Cash Flow Comparison",
        report.unit_label,
        report.financial_year,
    )


def generate_all_charts(report: ComparisonReport) -> dict[str, go.Figure]:
    """Build all five interactive Plotly comparison charts."""
    return {
        "revenue": create_revenue_chart(report),
        "net_profit": create_net_profit_chart(report),
        "ebitda": create_ebitda_chart(report),
        "assets_liabilities": create_assets_liabilities_chart(report),
        "cash_flow": create_cash_flow_chart(report),
    }
