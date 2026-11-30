"""SQLite database integration for companies, financial metrics, and extraction logs."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator

import pandas as pd

from modules.normalizer import NormalizedMetricRecord


DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "annual_reports.db"


class AnnualReportDatabase:
    """Manages structured SQLite storage for annual report comparisons."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        """Create Companies, Financial_Metrics, and Extraction_Logs tables if absent."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS Companies (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    company_name TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    financial_year TEXT NOT NULL,
                    reporting_period TEXT,
                    page_count INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(company_name, financial_year)
                );

                CREATE TABLE IF NOT EXISTS Financial_Metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    company_id INTEGER NOT NULL,
                    company_name TEXT NOT NULL,
                    financial_year TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    raw_metric_label TEXT,
                    original_value REAL,
                    original_value_text TEXT,
                    original_unit TEXT,
                    currency TEXT,
                    normalized_value REAL,
                    normalized_unit TEXT,
                    source_page INTEGER,
                    processing_status TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (company_id) REFERENCES Companies(id) ON DELETE CASCADE,
                    UNIQUE(company_id, metric_name)
                );

                CREATE TABLE IF NOT EXISTS Extraction_Logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    company_id INTEGER,
                    filename TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    status TEXT NOT NULL,
                    message TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (company_id) REFERENCES Companies(id) ON DELETE SET NULL
                );
                """
            )

    def upsert_company(
        self,
        company_name: str,
        filename: str,
        financial_year: str,
        reporting_period: str | None = None,
        page_count: int = 0,
    ) -> int:
        """Insert or update a company record and return its primary key id."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO Companies (company_name, filename, financial_year, reporting_period, page_count)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(company_name, financial_year) DO UPDATE SET
                    filename = excluded.filename,
                    reporting_period = excluded.reporting_period,
                    page_count = excluded.page_count
                """,
                (company_name, filename, financial_year, reporting_period, page_count),
            )
            row = conn.execute(
                "SELECT id FROM Companies WHERE company_name = ? AND financial_year = ?",
                (company_name, financial_year),
            ).fetchone()
            return int(row["id"])

    def save_metrics(
        self,
        company_id: int,
        company_name: str,
        financial_year: str,
        records: list[NormalizedMetricRecord],
    ) -> int:
        """Persist normalized metric records for a company, returning count saved."""
        with self._connect() as conn:
            for rec in records:
                conn.execute(
                    """
                    INSERT INTO Financial_Metrics (
                        company_id, company_name, financial_year, metric_name,
                        raw_metric_label, original_value, original_value_text,
                        original_unit, currency, normalized_value, normalized_unit,
                        source_page, processing_status
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(company_id, metric_name) DO UPDATE SET
                        raw_metric_label = excluded.raw_metric_label,
                        original_value = excluded.original_value,
                        original_value_text = excluded.original_value_text,
                        original_unit = excluded.original_unit,
                        currency = excluded.currency,
                        normalized_value = excluded.normalized_value,
                        normalized_unit = excluded.normalized_unit,
                        source_page = excluded.source_page,
                        processing_status = excluded.processing_status
                    """,
                    (
                        company_id,
                        company_name,
                        financial_year,
                        rec.metric_name,
                        rec.raw_label,
                        rec.original_value,
                        rec.original_value_text,
                        rec.original_unit,
                        rec.currency,
                        rec.normalized_value,
                        rec.normalized_unit,
                        rec.source_page,
                        rec.processing_status,
                    ),
                )
        return len(records)

    def log_stage(
        self,
        filename: str,
        stage: str,
        status: str,
        message: str = "",
        company_id: int | None = None,
    ) -> None:
        """Record an extraction or processing log entry."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO Extraction_Logs (company_id, filename, stage, status, message)
                VALUES (?, ?, ?, ?, ?)
                """,
                (company_id, filename, stage, status, message),
            )

    def get_companies(self, financial_year: str | None = None) -> pd.DataFrame:
        """Return stored companies as a DataFrame."""
        with self._connect() as conn:
            if financial_year:
                return pd.read_sql_query(
                    "SELECT * FROM Companies WHERE financial_year = ? ORDER BY id",
                    conn,
                    params=(financial_year,),
                )
            return pd.read_sql_query("SELECT * FROM Companies ORDER BY id", conn)

    def get_metrics(
        self,
        financial_year: str | None = None,
        company_names: list[str] | None = None,
    ) -> pd.DataFrame:
        """Return stored financial metrics as a DataFrame."""
        query = "SELECT * FROM Financial_Metrics WHERE 1=1"
        params: list[str] = []
        if financial_year:
            query += " AND financial_year = ?"
            params.append(financial_year)
        if company_names:
            placeholders = ",".join("?" for _ in company_names)
            query += f" AND company_name IN ({placeholders})"
            params.extend(company_names)
        query += " ORDER BY company_name, id"

        with self._connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    def get_logs(self, limit: int = 100) -> pd.DataFrame:
        """Return recent extraction logs."""
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM Extraction_Logs ORDER BY id DESC LIMIT ?",
                conn,
                params=(limit,),
            )
