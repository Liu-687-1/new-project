from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiment_utils import ExperimentConfig, audit_database, db_connect, mapped_daily_query


def run(config: ExperimentConfig):
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    audit = audit_database(config)
    selected = audit["selected_table"]
    mapping = audit["mapping"]

    audit["tables"].to_csv(out / "data_audit_tables.csv", index=False, encoding="utf-8-sig")

    conn = db_connect(config)
    coin = mapping["coin_name"]
    ts = mapping["timestamp"]
    symbol = mapping["symbol"]
    symbol_expr = f'COALESCE("{symbol}", "")' if symbol else "''"
    coverage_sql = f"""
    SELECT CAST("{coin}" AS TEXT) AS coin_name,
           {symbol_expr} AS symbol,
           COUNT(*) AS raw_rows,
           MIN(date("{ts}")) AS start_time,
           MAX(date("{ts}")) AS end_time
    FROM "{selected}"
    GROUP BY coin_name, symbol
    ORDER BY raw_rows DESC
    """
    raw_coverage = pd.read_sql_query(coverage_sql, conn)
    raw_coverage.to_csv(out / "coin_raw_coverage.csv", index=False, encoding="utf-8-sig")
    conn.close()

    required = ["timestamp", "coin_name", "symbol", "price", "market_cap", "volume"]
    field_lines = [f"- {key}: {mapping.get(key) or 'NOT FOUND'}" for key in required]
    report = f"""# Data Audit Report

## Database

- Path: `{config.database_path}`
- Selected modeling table: `{selected}`
- Selected table rows: {audit["total_rows"]:,}
- Unique coins in selected table: {audit["total_unique_coins"]:,}

## Table Detection

The modeling table was selected by scoring tables for time, coin, price, market cap, and volume fields, then preferring the largest high-scoring table.

## Field Mapping

{chr(10).join(field_lines)}

## Tables

See `data_audit_tables.csv` for table names, field lists, and row counts.

## Coin Raw Coverage

See `coin_raw_coverage.csv` for per-coin raw row counts and time coverage.
"""
    (out / "data_audit_report.md").write_text(report, encoding="utf-8")
    return audit


if __name__ == "__main__":
    run(ExperimentConfig())
