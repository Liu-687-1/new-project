from __future__ import annotations

import argparse
import json
import sqlite3
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd


def default_desktop_raw_dir() -> Path:
    user = "".join(chr(x) for x in [0x5218, 0x5609, 0x8C6A])
    folder = "".join(chr(x) for x in [0x52A0, 0x5BC6, 0x8D27, 0x5E01, 0x6570, 0x636E])
    return Path("D:/") / user / "Desktop" / folder


@dataclass
class RecleanConfig:
    coingecko_dir: str = str(default_desktop_raw_dir())
    cmc_dir: str = r"D:\codex_crypto_cleaning\zip"
    output_db: str = r"D:\codex_crypto_cleaning\crypto_tda_recleaned.sqlite"
    chunksize: int = 250_000
    min_model_days: int = 1095
    min_model_coverage: float = 0.95
    min_model_avg_market_cap: float = 10_000_000
    require_all_positive_close: bool = True


RAW_COLUMNS = [
    "name",
    "date",
    "price",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "market_cap",
    "source_type",
    "source_file",
]


def clean_name(value) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def normalize_coingecko(chunk: pd.DataFrame, source_file: str) -> pd.DataFrame:
    chunk = chunk[[c for c in chunk.columns if not str(c).startswith("Unnamed")]].copy()
    out = pd.DataFrame()
    out["name"] = chunk["name"].map(clean_name)
    out["date"] = pd.to_datetime(chunk["snapped_at"], errors="coerce", utc=True).dt.date.astype("string")
    out["price"] = numeric(chunk["price"])
    out["open"] = np.nan
    out["high"] = np.nan
    out["low"] = np.nan
    out["close"] = out["price"]
    out["volume"] = numeric(chunk["total_volume"])
    out["market_cap"] = numeric(chunk["market_cap"])
    out["source_type"] = "coingecko"
    out["source_file"] = source_file
    return out[RAW_COLUMNS].dropna(subset=["name", "date"])


def normalize_cmc(chunk: pd.DataFrame, source_file: str) -> pd.DataFrame:
    out = pd.DataFrame()
    out["name"] = chunk["name"].map(clean_name)
    out["date"] = pd.to_datetime(chunk["timestamp"], errors="coerce", utc=True).dt.date.astype("string")
    out["price"] = numeric(chunk["close"])
    out["open"] = numeric(chunk["open"])
    out["high"] = numeric(chunk["high"])
    out["low"] = numeric(chunk["low"])
    out["close"] = numeric(chunk["close"])
    out["volume"] = numeric(chunk["volume"])
    out["market_cap"] = numeric(chunk["marketCap"])
    out["source_type"] = "coinmarketcap"
    out["source_file"] = source_file
    return out[RAW_COLUMNS].dropna(subset=["name", "date"])


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        DROP TABLE IF EXISTS raw_normalized;
        DROP TABLE IF EXISTS source_summary;
        DROP TABLE IF EXISTS source_daily;
        DROP TABLE IF EXISTS daily_panel;
        DROP TABLE IF EXISTS coin_quality;
        DROP TABLE IF EXISTS cleaning_audit;

        CREATE TABLE raw_normalized (
            name TEXT,
            date TEXT,
            price REAL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume REAL,
            market_cap REAL,
            source_type TEXT,
            source_file TEXT
        );

        CREATE TABLE source_summary (
            source_type TEXT,
            source_file TEXT,
            raw_rows INTEGER,
            normalized_rows INTEGER,
            positive_price_rows INTEGER,
            zero_market_cap_rows INTEGER,
            positive_market_cap_rows INTEGER,
            min_date TEXT,
            max_date TEXT,
            note TEXT
        );
        """
    )
    conn.commit()


def append_frame(conn: sqlite3.Connection, table: str, frame: pd.DataFrame) -> None:
    frame.to_sql(table, conn, if_exists="append", index=False, chunksize=500, method="multi")


def ingest_files(conn: sqlite3.Connection, config: RecleanConfig) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    sources = []
    sources.extend(("coingecko", p) for p in sorted(Path(config.coingecko_dir).glob("crypto*.csv")))
    sources.extend(("coinmarketcap", p) for p in sorted(Path(config.cmc_dir).glob("result*.csv")))

    for source_type, path in sources:
        raw_rows = normalized_rows = positive_price_rows = zero_mcap = positive_mcap = 0
        min_date = None
        max_date = None
        for chunk in pd.read_csv(path, chunksize=config.chunksize):
            raw_rows += len(chunk)
            if source_type == "coingecko":
                norm = normalize_coingecko(chunk, path.name)
            else:
                norm = normalize_cmc(chunk, path.name)
            normalized_rows += len(norm)
            positive_price_rows += int((norm["close"] > 0).sum())
            zero_mcap += int((norm["market_cap"] == 0).sum())
            positive_mcap += int((norm["market_cap"] > 0).sum())
            if not norm.empty:
                cur_min = norm["date"].min()
                cur_max = norm["date"].max()
                min_date = cur_min if min_date is None or cur_min < min_date else min_date
                max_date = cur_max if max_date is None or cur_max > max_date else max_date
                append_frame(conn, "raw_normalized", norm)
        summaries.append(
            {
                "source_type": source_type,
                "source_file": path.name,
                "raw_rows": raw_rows,
                "normalized_rows": normalized_rows,
                "positive_price_rows": positive_price_rows,
                "zero_market_cap_rows": zero_mcap,
                "positive_market_cap_rows": positive_mcap,
                "min_date": min_date,
                "max_date": max_date,
                "note": "ingested_without_market_cap_threshold",
            }
        )
    append_frame(conn, "source_summary", pd.DataFrame(summaries))
    conn.commit()
    return summaries


def build_modeling_tables(conn: sqlite3.Connection, config: RecleanConfig) -> None:
    conn.executescript(
        """
        CREATE INDEX IF NOT EXISTS idx_raw_key ON raw_normalized(name, date, source_type);
        CREATE INDEX IF NOT EXISTS idx_raw_source ON raw_normalized(source_type, source_file);

        CREATE TABLE source_daily AS
        SELECT
            name,
            date,
            source_type,
            COUNT(*) AS raw_rows,
            GROUP_CONCAT(DISTINCT source_file) AS source_files,
            AVG(price) AS price,
            AVG(open) AS open,
            AVG(high) AS high,
            AVG(low) AS low,
            AVG(close) AS close,
            AVG(volume) AS volume,
            AVG(market_cap) AS market_cap,
            SUM(CASE WHEN close > 0 THEN 1 ELSE 0 END) AS positive_price_rows,
            SUM(CASE WHEN close IS NULL OR close <= 0 THEN 1 ELSE 0 END) AS invalid_price_rows,
            SUM(CASE WHEN volume IS NULL OR volume < 0 THEN 1 ELSE 0 END) AS invalid_volume_rows,
            SUM(CASE WHEN market_cap IS NULL OR market_cap < 0 THEN 1 ELSE 0 END) AS invalid_market_cap_rows,
            SUM(CASE WHEN market_cap > 0 THEN 1 ELSE 0 END) AS positive_market_cap_rows,
            SUM(CASE WHEN volume > 0 THEN 1 ELSE 0 END) AS positive_volume_rows,
            SUM(CASE WHEN open IS NOT NULL AND high IS NOT NULL AND low IS NOT NULL THEN 1 ELSE 0 END) AS ohlc_rows
        FROM raw_normalized
        WHERE name IS NOT NULL
          AND date IS NOT NULL
        GROUP BY name, date, source_type;

        CREATE INDEX IF NOT EXISTS idx_source_daily_key ON source_daily(name, date);

        CREATE TABLE daily_panel AS
        WITH scored AS (
            SELECT
                sd.*,
                (
                    CASE source_type WHEN 'coinmarketcap' THEN 100 ELSE 0 END
                    + CASE WHEN open IS NOT NULL AND high IS NOT NULL AND low IS NOT NULL THEN 20 ELSE 0 END
                    + CASE WHEN close > 0 THEN 10 ELSE 0 END
                    + CASE WHEN market_cap IS NOT NULL AND market_cap >= 0 THEN 5 ELSE 0 END
                    + CASE WHEN volume IS NOT NULL AND volume >= 0 THEN 5 ELSE 0 END
                    - CASE WHEN raw_rows > 1 THEN 1 ELSE 0 END
                ) AS source_score
            FROM source_daily sd
        ),
        ranked AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY name, date
                    ORDER BY source_score DESC, source_type ASC
                ) AS rn
            FROM scored
        )
        SELECT
            name,
            date,
            price,
            open,
            high,
            low,
            close,
            volume,
            market_cap,
            source_type AS selected_source,
            source_files,
            raw_rows AS selected_source_rows,
            source_score,
            invalid_price_rows,
            invalid_volume_rows,
            invalid_market_cap_rows,
            positive_price_rows,
            positive_market_cap_rows,
            positive_volume_rows
        FROM ranked
        WHERE rn = 1
        ORDER BY name, date;

        CREATE INDEX IF NOT EXISTS idx_daily_panel_key ON daily_panel(name, date);

        CREATE TABLE coin_quality AS
        SELECT
            name,
            COUNT(*) AS n_days,
            MIN(date) AS start_date,
            MAX(date) AS end_date,
            CAST(julianday(MAX(date)) - julianday(MIN(date)) + 1 AS INTEGER) AS calendar_days,
            COUNT(*) * 1.0 / (julianday(MAX(date)) - julianday(MIN(date)) + 1) AS coverage,
            AVG(market_cap) AS avg_market_cap,
            MAX(market_cap) AS max_market_cap,
            AVG(volume) AS avg_volume,
            SUM(CASE WHEN selected_source = 'coinmarketcap' THEN 1 ELSE 0 END) AS cmc_days,
            SUM(CASE WHEN selected_source = 'coingecko' THEN 1 ELSE 0 END) AS coingecko_days,
            SUM(CASE WHEN open IS NULL OR high IS NULL OR low IS NULL THEN 1 ELSE 0 END) AS missing_ohlc_days,
            SUM(CASE WHEN close IS NULL OR close <= 0 THEN 1 ELSE 0 END) AS invalid_close_days,
            SUM(CASE WHEN volume IS NULL OR volume < 0 THEN 1 ELSE 0 END) AS invalid_volume_days,
            SUM(CASE WHEN market_cap IS NULL OR market_cap < 0 THEN 1 ELSE 0 END) AS invalid_market_cap_days,
            SUM(CASE WHEN market_cap = 0 THEN 1 ELSE 0 END) AS zero_market_cap_days,
            SUM(CASE WHEN volume = 0 THEN 1 ELSE 0 END) AS zero_volume_days,
            CASE
                WHEN COUNT(*) >= %d
                 AND COUNT(*) * 1.0 / (julianday(MAX(date)) - julianday(MIN(date)) + 1) >= %.12f
                 AND AVG(market_cap) >= %.12f
                 AND SUM(CASE WHEN close IS NULL OR close <= 0 THEN 1 ELSE 0 END) = 0
                 AND SUM(CASE WHEN volume IS NULL OR volume < 0 THEN 1 ELSE 0 END) = 0
                 AND SUM(CASE WHEN market_cap IS NULL OR market_cap < 0 THEN 1 ELSE 0 END) = 0
                THEN 1 ELSE 0
            END AS eligible_mve
        FROM daily_panel
        GROUP BY name;

        CREATE TABLE modeling_daily_panel AS
        SELECT dp.*
        FROM daily_panel dp
        JOIN coin_quality cq USING(name)
        WHERE cq.eligible_mve = 1
        ORDER BY dp.name, dp.date;
        """
        % (config.min_model_days, config.min_model_coverage, config.min_model_avg_market_cap)
    )
    audit_rows = pd.DataFrame(
        [
            {
                "item": "cleaning_principle",
                "value": "No price, volume or market-cap threshold is used to remove individual dates from a coin series.",
            },
            {
                "item": "selected_price_source",
                "value": "CoinMarketCap preferred because it provides OHLC; CoinGecko used when it wins source score or CMC is absent.",
            },
            {
                "item": "market_cap_strategy",
                "value": "Zero market-cap dates are retained and counted. They are not removed day-by-day and are not filled from another source after source selection.",
            },
            {
                "item": "coin_level_filtering",
                "value": "Modeling eligibility is applied at the coin level. If a coin fails validity/history/liquidity rules, the whole coin is excluded from modeling_daily_panel.",
            },
            {
                "item": "modeling_filter",
                "value": f"eligible_mve means n_days >= {config.min_model_days}, coverage >= {config.min_model_coverage}, avg_market_cap >= {config.min_model_avg_market_cap}.",
            },
        ]
    )
    append_frame(conn, "cleaning_audit", audit_rows)
    conn.commit()


def write_audit_report(conn: sqlite3.Connection, output_db: Path) -> None:
    report = output_db.with_suffix(".audit.md")
    overview = pd.read_sql_query(
        """
        SELECT
            (SELECT COUNT(*) FROM raw_normalized) AS raw_normalized_rows,
            (SELECT COUNT(*) FROM source_daily) AS source_daily_rows,
            (SELECT COUNT(*) FROM daily_panel) AS daily_panel_rows,
            (SELECT COUNT(DISTINCT name) FROM daily_panel) AS daily_panel_coins,
            (SELECT COUNT(*) FROM modeling_daily_panel) AS modeling_rows,
            (SELECT COUNT(DISTINCT name) FROM modeling_daily_panel) AS modeling_coins,
            (SELECT MIN(date) FROM daily_panel) AS min_date,
            (SELECT MAX(date) FROM daily_panel) AS max_date,
            (SELECT SUM(eligible_mve) FROM coin_quality) AS eligible_mve_coins
        """,
        conn,
    )
    sources = pd.read_sql_query("SELECT * FROM source_summary ORDER BY source_type, source_file", conn)
    source_choice = pd.read_sql_query(
        """
        SELECT selected_source, COUNT(*) AS rows, COUNT(DISTINCT name) AS coins,
               SUM(CASE WHEN close IS NULL OR close <= 0 THEN 1 ELSE 0 END) AS invalid_close_rows,
               SUM(CASE WHEN market_cap = 0 THEN 1 ELSE 0 END) AS zero_market_cap_rows,
               SUM(CASE WHEN volume = 0 THEN 1 ELSE 0 END) AS zero_volume_rows
        FROM daily_panel
        GROUP BY selected_source
        ORDER BY rows DESC
        """,
        conn,
    )
    bins = pd.read_sql_query(
        """
        SELECT
            CASE
                WHEN n_days < 365 THEN '<1y'
                WHEN n_days < 730 THEN '1-2y'
                WHEN n_days < 1095 THEN '2-3y'
                WHEN n_days < 1825 THEN '3-5y'
                ELSE '5y+'
            END AS history_bin,
            COUNT(*) AS coins,
            MIN(n_days) AS min_days,
            MAX(n_days) AS max_days
        FROM coin_quality
        GROUP BY history_bin
        ORDER BY min_days
        """,
        conn,
    )
    eligible = pd.read_sql_query(
        """
        SELECT name, n_days, start_date, end_date, ROUND(coverage, 4) AS coverage,
               ROUND(avg_market_cap, 0) AS avg_market_cap, selected.cmc_share
        FROM coin_quality cq
        LEFT JOIN (
            SELECT name, SUM(CASE WHEN selected_source='coinmarketcap' THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS cmc_share
            FROM daily_panel GROUP BY name
        ) selected USING(name)
        WHERE eligible_mve = 1
        ORDER BY avg_market_cap DESC
        LIMIT 30
        """,
        conn,
    )
    lines = [
        "# Recleaned Crypto Data Audit",
        "",
        f"Database: `{output_db}`",
        "",
        "## Overview",
        "",
        overview.to_markdown(index=False),
        "",
        "## Source Summary",
        "",
        sources.to_markdown(index=False),
        "",
        "## Selected Source In Daily Panel",
        "",
        source_choice.to_markdown(index=False),
        "",
        "## Coin History Bins",
        "",
        bins.to_markdown(index=False),
        "",
        "## Top Eligible Coins",
        "",
        eligible.to_markdown(index=False),
        "",
        "## Modeling Note",
        "",
        "Use `modeling_daily_panel` for experiments that require coin-level eligibility. Use `daily_panel` plus `coin_quality` for audit and sensitivity analysis.",
        "",
        "No individual date is removed because that day's price, volume or market cap is undesirable. Eligibility is applied at the whole-coin level to preserve time-series continuity.",
        "",
    ]
    report.write_text("\n".join(lines), encoding="utf-8")


def run(config: RecleanConfig) -> dict[str, object]:
    output_db = Path(config.output_db)
    output_db.parent.mkdir(parents=True, exist_ok=True)
    output_db.unlink(missing_ok=True)
    temp_dir = output_db.parent / "tmp"
    temp_dir.mkdir(exist_ok=True)
    tempfile.tempdir = str(temp_dir)
    conn = sqlite3.connect(output_db)
    try:
        init_db(conn)
        summaries = ingest_files(conn, config)
        build_modeling_tables(conn, config)
        write_audit_report(conn, output_db)
        info = {
            "config": asdict(config),
            "sources_ingested": summaries,
            "output_db": str(output_db),
            "audit_report": str(output_db.with_suffix(".audit.md")),
        }
        output_db.with_suffix(".run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        return info
    finally:
        conn.close()


def parse_args() -> RecleanConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coingecko_dir", default=str(default_desktop_raw_dir()))
    parser.add_argument("--cmc_dir", default=r"D:\codex_crypto_cleaning\zip")
    parser.add_argument("--output_db", default=r"D:\codex_crypto_cleaning\crypto_tda_recleaned.sqlite")
    parser.add_argument("--chunksize", type=int, default=250_000)
    parser.add_argument("--min_model_days", type=int, default=1095)
    parser.add_argument("--min_model_coverage", type=float, default=0.95)
    parser.add_argument("--min_model_avg_market_cap", type=float, default=10_000_000)
    args = parser.parse_args()
    return RecleanConfig(
        coingecko_dir=args.coingecko_dir,
        cmc_dir=args.cmc_dir,
        output_db=args.output_db,
        chunksize=args.chunksize,
        min_model_days=args.min_model_days,
        min_model_coverage=args.min_model_coverage,
        min_model_avg_market_cap=args.min_model_avg_market_cap,
    )


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), ensure_ascii=False, indent=2))
