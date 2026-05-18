from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import RobustScaler, StandardScaler
from tqdm.auto import tqdm

ASCII_TMP = Path(r"D:\crypto_tda_workspace\tmp")
ASCII_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMP", str(ASCII_TMP))
os.environ.setdefault("TEMP", str(ASCII_TMP))
os.environ.setdefault("JOBLIB_TEMP_FOLDER", str(ASCII_TMP))

DEFAULT_DB = Path(r"D:\codex_crypto_cleaning\crypto_cleaning.sqlite")
DEFAULT_OUTPUTS = Path("outputs")
STABLECOIN_NAMES = {
    "USDT", "USDC", "BUSD", "DAI", "TUSD", "USDP", "FRAX", "UST",
    "TerraUSD", "Tether", "USD Coin", "Binance USD", "Pax Dollar",
}


@dataclass
class ExperimentConfig:
    database_path: str = str(DEFAULT_DB)
    output_dir: str = "outputs"
    selected_table: str | None = None
    max_coins: int | None = None
    include_stablecoins: bool = True
    min_market_cap: float = 1_000_000
    min_windows_per_coin: int = 50
    window_size: int = 45
    stride: int = 5
    takens_dimension: int = 3
    time_delay: int = 1
    homology_dimensions: tuple[int, int] = (0, 1)
    landscape_layers: int = 5
    landscape_bins: int = 50
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    embargo_gap: int | None = None
    scaler_type: str = "robust"
    run_xgboost: bool = True
    run_lstm: bool = True
    run_transformer: bool = True
    run_random_controls: bool = True
    run_homology_ablation: bool = True
    run_robustness_grid: bool = True
    n_jobs: int = max(1, (os.cpu_count() or 4) - 1)
    random_seed: int = 42
    epochs: int = 20
    batch_size: int = 256
    early_stopping_patience: int = 4

    @property
    def embargo(self) -> int:
        return self.window_size if self.embargo_gap is None else self.embargo_gap


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def parse_max_coins(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"", "none", "null", "all"}:
        return None
    return int(text)


def safe_name(value: Any) -> str:
    text = str(value) if value is not None else "unknown"
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")
    return text[:90] or "unknown"


def db_connect(config: ExperimentConfig) -> sqlite3.Connection:
    return sqlite3.connect(config.database_path)


def list_sqlite_tables(conn: sqlite3.Connection) -> list[str]:
    return [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    ]


def table_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in conn.execute(f'PRAGMA table_info("{table}")').fetchall()]


def table_count(conn: sqlite3.Connection, table: str) -> int:
    return int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])


def normalize_columns(cols: list[str]) -> dict[str, str | None]:
    lowered = {c.lower(): c for c in cols}

    def pick(*names: str) -> str | None:
        for name in names:
            if name.lower() in lowered:
                return lowered[name.lower()]
        return None

    return {
        "timestamp": pick("timestamp", "date", "time", "datetime", "snapped_at"),
        "coin_name": pick("coin_name", "name", "coin", "asset", "asset_name"),
        "symbol": pick("symbol", "ticker", "coin_symbol"),
        "price": pick("price", "close", "adj_close", "last"),
        "market_cap": pick("market_cap", "marketCap", "marketcap", "mcap"),
        "volume": pick("volume", "total_volume", "vol"),
    }


def choose_model_table(conn: sqlite3.Connection) -> tuple[str, dict[str, str | None], pd.DataFrame]:
    rows = []
    for table in list_sqlite_tables(conn):
        cols = table_columns(conn, table)
        mapping = normalize_columns(cols)
        score = sum(mapping[k] is not None for k in ["timestamp", "coin_name", "price"])
        score += sum(mapping[k] is not None for k in ["market_cap", "volume"])
        name_lower = table.lower()
        if "clean" in name_lower or name_lower == "filtered":
            score += 2
        if "raw" in name_lower or "zero" in name_lower or "source" in name_lower:
            score -= 1
        count = table_count(conn, table)
        rows.append({"table": table, "row_count": count, "score": score, **mapping, "columns": "|".join(cols)})
    audit = pd.DataFrame(rows).sort_values(["score", "row_count"], ascending=[False, False])
    selected = audit.iloc[0]["table"]
    mapping = {k: audit.iloc[0][k] if pd.notna(audit.iloc[0][k]) else None for k in normalize_columns([])}
    return selected, mapping, audit


def audit_database(config: ExperimentConfig) -> dict[str, Any]:
    conn = db_connect(config)
    selected, mapping, audit = choose_model_table(conn)
    if config.selected_table:
        selected = config.selected_table
        mapping = normalize_columns(table_columns(conn, selected))
    tables = []
    for table in list_sqlite_tables(conn):
        tables.append(
            {
                "table": table,
                "row_count": table_count(conn, table),
                "columns": "|".join(table_columns(conn, table)),
            }
        )
    total_rows = table_count(conn, selected)
    coin_col = mapping["coin_name"]
    total_unique = int(conn.execute(f'SELECT COUNT(DISTINCT "{coin_col}") FROM "{selected}"').fetchone()[0])
    conn.close()
    return {
        "selected_table": selected,
        "mapping": mapping,
        "tables": pd.DataFrame(tables),
        "table_scores": audit,
        "total_rows": total_rows,
        "total_unique_coins": total_unique,
    }


def mapped_daily_query(table: str, mapping: dict[str, str | None], where_extra: str = "") -> str:
    timestamp = mapping["timestamp"]
    coin = mapping["coin_name"]
    symbol = mapping["symbol"]
    price = mapping["price"]
    market_cap = mapping["market_cap"]
    volume = mapping["volume"]
    symbol_expr = f'CAST("{symbol}" AS TEXT)' if symbol else "NULL"
    market_expr = f'AVG(CAST("{market_cap}" AS REAL))' if market_cap else "NULL"
    volume_expr = f'AVG(CAST("{volume}" AS REAL))' if volume else "NULL"
    extra = f" AND {where_extra}" if where_extra else ""
    return f"""
    SELECT
      CAST("{coin}" AS TEXT) AS coin_name,
      {symbol_expr} AS symbol,
      date("{timestamp}") AS timestamp,
      AVG(CAST("{price}" AS REAL)) AS price,
      {market_expr} AS market_cap,
      {volume_expr} AS volume,
      COUNT(*) AS raw_rows
    FROM "{table}"
    WHERE "{coin}" IS NOT NULL
      AND "{timestamp}" IS NOT NULL
      AND "{price}" IS NOT NULL
      {extra}
    GROUP BY coin_name, symbol, timestamp
    ORDER BY coin_name, timestamp
    """


def load_daily_data(config: ExperimentConfig, table: str, mapping: dict[str, str | None]) -> pd.DataFrame:
    conn = db_connect(config)
    query = mapped_daily_query(table, mapping)
    df = pd.read_sql_query(query, conn, parse_dates=["timestamp"])
    conn.close()
    df["symbol"] = df["symbol"].fillna("")
    for col in ["price", "market_cap", "volume"]:
        if col not in df:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def is_stablecoin(coin_name: str, symbol: str) -> bool:
    return coin_name in STABLECOIN_NAMES or symbol in STABLECOIN_NAMES


def possible_windows(n_valid_rows: int, window_size: int, stride: int) -> int:
    usable = n_valid_rows - window_size - 1
    if usable <= 0:
        return 0
    return (usable - 1) // stride + 1


def build_coin_coverage(daily: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    rows = []
    for (coin, symbol), g in daily.groupby(["coin_name", "symbol"], dropna=False, sort=False):
        raw_rows = int(g["raw_rows"].sum()) if "raw_rows" in g else len(g)
        valid = g.copy()
        valid = valid[pd.to_datetime(valid["timestamp"], errors="coerce").notna()]
        valid = valid[valid["price"].notna() & (valid["price"] > 0)]
        if "market_cap" in valid and valid["market_cap"].notna().any():
            valid = valid[valid["market_cap"] > config.min_market_cap]
        valid_rows = len(valid)
        n_windows = possible_windows(valid_rows, config.window_size, config.stride)
        reasons = []
        if not config.include_stablecoins and is_stablecoin(str(coin), str(symbol)):
            reasons.append("stablecoin_excluded_by_config")
        if valid_rows == 0:
            reasons.append("no_valid_price_marketcap_timestamp_rows")
        if n_windows < config.min_windows_per_coin:
            reasons.append(f"insufficient_possible_windows<{config.min_windows_per_coin}")
        included = not reasons
        rows.append(
            {
                "coin_name": coin,
                "symbol": symbol,
                "raw_rows": raw_rows,
                "valid_rows": valid_rows,
                "start_time": valid["timestamp"].min() if valid_rows else pd.NaT,
                "end_time": valid["timestamp"].max() if valid_rows else pd.NaT,
                "market_cap_min": valid["market_cap"].min() if valid_rows else np.nan,
                "market_cap_max": valid["market_cap"].max() if valid_rows else np.nan,
                "price_min": valid["price"].min() if valid_rows else np.nan,
                "price_max": valid["price"].max() if valid_rows else np.nan,
                "n_possible_windows": n_windows,
                "included": included,
                "excluded_reason": ";".join(reasons),
            }
        )
    return pd.DataFrame(rows).sort_values(["included", "valid_rows"], ascending=[False, False])


def valid_coin_frame(g: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    out = g.copy()
    out = out[pd.to_datetime(out["timestamp"], errors="coerce").notna()]
    out = out[out["price"].notna() & (out["price"] > 0)]
    if "market_cap" in out and out["market_cap"].notna().any():
        out = out[out["market_cap"] > config.min_market_cap]
    out = out.sort_values("timestamp").drop_duplicates("timestamp")
    return out.reset_index(drop=True)


def compute_original_features(r: np.ndarray, volume: np.ndarray, market_cap: np.ndarray) -> np.ndarray:
    finite_r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
    centered = finite_r - finite_r.mean()
    std = float(finite_r.std())
    skew = float(np.mean((centered / (std + 1e-12)) ** 3))
    kurt = float(np.mean((centered / (std + 1e-12)) ** 4) - 3.0)
    extras = [
        finite_r.mean(),
        std,
        finite_r.min(),
        finite_r.max(),
        np.median(finite_r),
        skew,
        kurt,
        math.sqrt(np.sum(finite_r**2)),
        np.sum(finite_r),
        np.nanmean(volume) if len(volume) else np.nan,
        np.nanstd(volume) if len(volume) else np.nan,
        np.nanmean(market_cap) if len(market_cap) else np.nan,
    ]
    return np.nan_to_num(np.concatenate([finite_r, np.asarray(extras, dtype=float)]), nan=0.0).astype(np.float32)


def make_windows_for_coin(coin: str, symbol: str, g: pd.DataFrame, config: ExperimentConfig):
    g = valid_coin_frame(g, config)
    if possible_windows(len(g), config.window_size, config.stride) < config.min_windows_per_coin:
        return None
    price = g["price"].astype(float).to_numpy()
    returns = np.diff(np.log(price), prepend=np.nan)
    volume = np.log1p(g["volume"].astype(float).to_numpy()) if "volume" in g else np.full(len(g), np.nan)
    market_cap = np.log1p(g["market_cap"].astype(float).to_numpy()) if "market_cap" in g else np.full(len(g), np.nan)
    original, ret_windows, labels, meta = [], [], [], []
    gid_prefix = hashlib.md5(f"{coin}|{symbol}".encode("utf-8")).hexdigest()[:10]
    local_id = 0
    for start in range(1, len(g) - config.window_size - 1, config.stride):
        end = start + config.window_size
        target = end
        r = returns[start:end]
        if not np.isfinite(r).all() or not np.isfinite(returns[target]):
            continue
        original.append(compute_original_features(r, volume[start:end], market_cap[start:end]))
        ret_windows.append(r.astype(np.float32))
        y = int(returns[target] > 0)
        labels.append(y)
        meta.append(
            {
                "global_window_id": f"{gid_prefix}_{local_id:07d}",
                "coin_name": coin,
                "symbol": symbol,
                "window_start_time": g.loc[start, "timestamp"],
                "window_end_time": g.loc[end - 1, "timestamp"],
                "target_time": g.loc[target, "timestamp"],
                "y": y,
                "window_size": config.window_size,
                "stride": config.stride,
                "takens_dimension": config.takens_dimension,
                "time_delay": config.time_delay,
                "landscape_layers": config.landscape_layers,
                "landscape_bins": config.landscape_bins,
                "return_min": float(np.min(r)),
                "return_max": float(np.max(r)),
                "return_std": float(np.std(r)),
            }
        )
        local_id += 1
    if len(labels) < config.min_windows_per_coin:
        return None
    return np.vstack(original), np.vstack(ret_windows), np.asarray(labels, dtype=np.int64), pd.DataFrame(meta)


def tda_cache_path(config: ExperimentConfig, coin: str, symbol: str, homology: str = "h0h1") -> Path:
    cache = Path(config.output_dir) / "cache" / "tda_features"
    cache.mkdir(parents=True, exist_ok=True)
    fname = (
        f"{safe_name(coin)}__{safe_name(symbol)}__ws{config.window_size}__st{config.stride}"
        f"__td{config.takens_dimension}__delay{config.time_delay}"
        f"__layers{config.landscape_layers}__bins{config.landscape_bins}__{homology}.npz"
    )
    digest = hashlib.md5(f"{coin}|{symbol}".encode("utf-8")).hexdigest()[:8]
    return cache / f"{digest}__{fname}"


def compute_tda_from_windows(ret_windows: np.ndarray, config: ExperimentConfig, homology_dimensions=(0, 1)):
    from gtda.diagrams import PersistenceLandscape
    from gtda.homology import VietorisRipsPersistence
    from gtda.time_series import TakensEmbedding

    takens = TakensEmbedding(
        time_delay=config.time_delay,
        dimension=config.takens_dimension,
        stride=1,
        flatten=False,
        ensure_last_value=True,
    )
    clouds = takens.fit_transform(ret_windows)
    vr = VietorisRipsPersistence(homology_dimensions=homology_dimensions, n_jobs=1)
    diagrams = vr.fit_transform(clouds)
    landscape = PersistenceLandscape(n_layers=config.landscape_layers, n_bins=config.landscape_bins, n_jobs=1)
    vectors = landscape.fit_transform(diagrams)
    return vectors.reshape(vectors.shape[0], -1).astype(np.float32)


def load_or_compute_coin_features(args):
    coin, symbol, g, config_dict = args
    config = ExperimentConfig(**config_dict)
    try:
        made = make_windows_for_coin(coin, symbol, g, config)
        if made is None:
            return {"coin": coin, "symbol": symbol, "status": "excluded_after_windowing"}
        original, ret_windows, labels, meta = made
        cache_h0 = tda_cache_path(config, coin, symbol, "H0")
        cache_h1 = tda_cache_path(config, coin, symbol, "H1")
        if cache_h0.exists() and cache_h1.exists():
            h0 = np.load(cache_h0)["features"]
            h1 = np.load(cache_h1)["features"]
        else:
            h0 = compute_tda_from_windows(ret_windows, config, (0,))
            h1 = compute_tda_from_windows(ret_windows, config, (1,))
            np.savez_compressed(cache_h0, features=h0, params=json.dumps(config_dict, sort_keys=True))
            np.savez_compressed(cache_h1, features=h1, params=json.dumps(config_dict, sort_keys=True))
        return {
            "coin": coin,
            "symbol": symbol,
            "status": "ok",
            "original": original,
            "h0": h0,
            "h1": h1,
            "labels": labels,
            "meta": meta,
        }
    except Exception as exc:
        return {"coin": coin, "symbol": symbol, "status": "failed", "error": repr(exc)}


def build_full_features(daily: pd.DataFrame, coverage: pd.DataFrame, config: ExperimentConfig):
    included = coverage[coverage["included"]].copy()
    if config.max_coins is not None:
        included = included.head(config.max_coins)
    groups = []
    for row in included[["coin_name", "symbol"]].itertuples(index=False):
        coin, symbol = row
        g = daily[(daily["coin_name"] == coin) & (daily["symbol"].fillna("") == (symbol or ""))]
        groups.append((coin, symbol or "", g, asdict(config)))
    results = Parallel(n_jobs=config.n_jobs, prefer="processes")(
        delayed(load_or_compute_coin_features)(arg) for arg in tqdm(groups, desc="TDA by coin")
    )
    ok = [r for r in results if r.get("status") == "ok"]
    failed = [r for r in results if r.get("status") != "ok"]
    if not ok:
        raise RuntimeError("No coin produced valid TDA features.")
    original = np.vstack([r["original"] for r in ok]).astype(np.float32)
    h0 = np.vstack([r["h0"] for r in ok]).astype(np.float32)
    h1 = np.vstack([r["h1"] for r in ok]).astype(np.float32)
    tda = np.hstack([h0, h1]).astype(np.float32)
    labels = np.concatenate([r["labels"] for r in ok]).astype(np.int64)
    meta = pd.concat([r["meta"] for r in ok], ignore_index=True)
    meta["row_id"] = np.arange(len(meta))
    return original, h0, h1, tda, labels, meta, pd.DataFrame(failed)


def purged_split(meta: pd.DataFrame, config: ExperimentConfig):
    split_rows, train_idx, val_idx, test_idx = [], [], [], []
    meta = meta.copy()
    meta["symbol"] = meta["symbol"].fillna("")
    for (coin, symbol), g in meta.groupby(["coin_name", "symbol"], sort=False, dropna=False):
        idx = g.index.to_numpy()
        n = len(idx)
        tr_end = int(n * config.train_ratio)
        val_boundary = int(n * (config.train_ratio + config.val_ratio))
        val_start = min(n, tr_end + config.embargo)
        val_end = max(val_start, min(n, val_boundary))
        test_start = min(n, val_end + config.embargo)
        tr = idx[:tr_end]
        va = idx[val_start:val_end]
        te = idx[test_start:]
        train_idx.extend(tr.tolist())
        val_idx.extend(va.tolist())
        test_idx.extend(te.tolist())
        split_rows.append(
            {
                "coin_name": coin,
                "symbol": symbol,
                "n_windows": n,
                "n_train": len(tr),
                "n_val": len(va),
                "n_test": len(te),
                "embargo_gap": config.embargo,
                "train_start": g.loc[tr, "window_start_time"].min() if len(tr) else pd.NaT,
                "train_end": g.loc[tr, "target_time"].max() if len(tr) else pd.NaT,
                "val_start": g.loc[va, "window_start_time"].min() if len(va) else pd.NaT,
                "val_end": g.loc[va, "target_time"].max() if len(va) else pd.NaT,
                "test_start": g.loc[te, "window_start_time"].min() if len(te) else pd.NaT,
                "test_end": g.loc[te, "target_time"].max() if len(te) else pd.NaT,
            }
        )
    return (
        np.asarray(train_idx, dtype=np.int64),
        np.asarray(val_idx, dtype=np.int64),
        np.asarray(test_idx, dtype=np.int64),
        pd.DataFrame(split_rows),
    )


def get_scalers(scaler_type: str):
    if scaler_type == "standard":
        return StandardScaler(), StandardScaler()
    if scaler_type == "robust":
        return RobustScaler(), RobustScaler()
    raise ValueError(f"Unknown scaler_type={scaler_type}")


def scale_feature_sets(original, tda, train_idx, val_idx, test_idx, scaler_type="robust"):
    scaler_o, scaler_t = get_scalers(scaler_type)
    o_train = scaler_o.fit_transform(original[train_idx]).astype(np.float32)
    o_val = scaler_o.transform(original[val_idx]).astype(np.float32)
    o_test = scaler_o.transform(original[test_idx]).astype(np.float32)
    t_train = scaler_t.fit_transform(tda[train_idx]).astype(np.float32)
    t_val = scaler_t.transform(tda[val_idx]).astype(np.float32)
    t_test = scaler_t.transform(tda[test_idx]).astype(np.float32)
    return {
        "Original": (o_train, o_val, o_test),
        "TDA": (t_train, t_val, t_test),
        "Original+TDA": (
            np.hstack([o_train, t_train]).astype(np.float32),
            np.hstack([o_val, t_val]).astype(np.float32),
            np.hstack([o_test, t_test]).astype(np.float32),
        ),
    }


def classification_metrics(y_true, prob) -> dict[str, float]:
    prob = np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)
    pred = (prob >= 0.5).astype(int)
    out = {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, pred) if len(np.unique(y_true)) > 1 else 0.0,
        "balanced_accuracy": balanced_accuracy_score(y_true, pred) if len(np.unique(y_true)) > 1 else np.nan,
        "log_loss": log_loss(y_true, prob, labels=[0, 1]) if len(y_true) else np.nan,
    }
    out["roc_auc"] = roc_auc_score(y_true, prob) if len(np.unique(y_true)) > 1 else np.nan
    out["pr_auc"] = average_precision_score(y_true, prob) if len(np.unique(y_true)) > 1 else np.nan
    return out


def confusion_row(y_true, prob, model, feature_set):
    pred = (np.asarray(prob) >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"model": model, "feature_set": feature_set, "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def class_distribution(meta: pd.DataFrame, y: np.ndarray, train_idx, val_idx, test_idx) -> pd.DataFrame:
    rows = []
    train_idx = np.asarray(train_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    test_idx = np.asarray(test_idx, dtype=np.int64)
    splits = {"train": train_idx, "val": val_idx, "test": test_idx, "all": np.arange(len(y), dtype=np.int64)}
    for split, idx in splits.items():
        yy = y[idx]
        rows.append(_dist_row("overall", "", "", split, yy))
        split_meta = meta.iloc[idx].copy()
        split_meta["symbol"] = split_meta["symbol"].fillna("")
        for (coin, symbol), part in split_meta.groupby(["coin_name", "symbol"], sort=False, dropna=False):
            rows.append(_dist_row("coin", coin, symbol, split, y[part.index.to_numpy()]))
    return pd.DataFrame(rows)


def _dist_row(scope, coin, symbol, split, yy):
    y0 = int((yy == 0).sum())
    y1 = int((yy == 1).sum())
    n = max(1, y0 + y1)
    return {
        "scope": scope,
        "coin_name": coin,
        "symbol": symbol,
        "split": split,
        "y0_count": y0,
        "y1_count": y1,
        "y0_ratio": y0 / n,
        "y1_ratio": y1 / n,
    }


def update_run_info(path: Path, **kwargs):
    info = {}
    if path.exists():
        info = json.loads(path.read_text(encoding="utf-8"))
    info.update(kwargs)
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def now() -> float:
    return time.perf_counter()
