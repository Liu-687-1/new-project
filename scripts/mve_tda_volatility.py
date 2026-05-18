from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from persim import PersLandscapeApprox
    from ripser import ripser
except ImportError:  # pragma: no cover
    PersLandscapeApprox = None
    ripser = None

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover
    XGBRegressor = None


DEFAULT_DB = Path(r"D:\codex_crypto_cleaning\crypto_cleaning.sqlite")


@dataclass
class MVEConfig:
    database_path: str = r"D:\codex_crypto_cleaning\crypto_tda_recleaned.sqlite"
    output_dir: str = "outputs/mve_quick"
    panel_table: str = "auto"
    min_days: int = 1095
    min_coverage: float = 0.95
    min_avg_market_cap: float = 10_000_000
    max_coins: int | None = 50
    lookback: int = 90
    horizon: int = 7
    stride: int = 5
    takens_dimension: int = 3
    time_delay: int = 1
    tda_mode: str = "h0_mst"
    landscape_layers: int = 3
    landscape_bins: int = 25
    landscape_stop: float = 1.0
    model: str = "hist_gradient_boosting"
    train_ratio: float = 0.60
    val_ratio: float = 0.20
    test_ratio: float = 0.20
    random_seed: int = 42


def parse_max_coins(value: str) -> int | None:
    text = str(value).strip().lower()
    if text in {"none", "all", "null", ""}:
        return None
    return int(text)


def connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA temp_store=MEMORY")
    return conn


def build_source_priority_panel(conn: sqlite3.Connection) -> pd.DataFrame:
    query = """
    WITH ranked AS (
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
        source_type,
        source_file,
        ROW_NUMBER() OVER (
          PARTITION BY name, date
          ORDER BY
            CASE source_type WHEN 'CoinMarketCap ZIP CSV' THEN 1 ELSE 2 END,
            source_file
        ) AS rn
      FROM filtered
      WHERE price > 0
        AND close > 0
        AND volume >= 0
        AND market_cap >= 0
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
      source_type,
      source_file
    FROM ranked
    WHERE rn = 1
    ORDER BY name, date
    """
    df = pd.read_sql_query(query, conn, parse_dates=["date"])
    numeric_cols = ["price", "open", "high", "low", "close", "volume", "market_cap"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def sqlite_tables(conn: sqlite3.Connection) -> set[str]:
    return {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
    }


def load_panel(conn: sqlite3.Connection, config: MVEConfig) -> pd.DataFrame:
    tables = sqlite_tables(conn)
    table = config.panel_table
    if table == "auto":
        if "modeling_daily_panel" in tables:
            table = "modeling_daily_panel"
        elif "daily_panel" in tables:
            table = "daily_panel"
        else:
            return build_source_priority_panel(conn)
    if table in {"modeling_daily_panel", "daily_panel"}:
        query = f"""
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
            selected_source AS source_type,
            source_files AS source_file
        FROM {table}
        ORDER BY name, date
        """
        df = pd.read_sql_query(query, conn, parse_dates=["date"])
        numeric_cols = ["price", "open", "high", "low", "close", "volume", "market_cap"]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df
    if table == "filtered":
        return build_source_priority_panel(conn)
    raise ValueError(f"Unsupported or missing panel table: {table}")


def coin_coverage(panel: pd.DataFrame, config: MVEConfig) -> pd.DataFrame:
    rows = []
    for coin, g in panel.groupby("name", sort=False):
        g = g.sort_values("date")
        calendar_days = (g["date"].max() - g["date"].min()).days + 1
        coverage = len(g) / calendar_days if calendar_days > 0 else 0.0
        rows.append(
            {
                "name": coin,
                "n_days": int(len(g)),
                "start_date": g["date"].min().date().isoformat(),
                "end_date": g["date"].max().date().isoformat(),
                "calendar_days": int(calendar_days),
                "coverage": float(coverage),
                "avg_market_cap": float(g["market_cap"].mean()),
                "max_market_cap": float(g["market_cap"].max()),
                "null_ohlc_rows": int(g["open"].isna().sum()),
                "included": bool(len(g) >= config.min_days and coverage >= config.min_coverage and g["market_cap"].mean() >= config.min_avg_market_cap),
            }
        )
    coverage_df = pd.DataFrame(rows).sort_values("avg_market_cap", ascending=False)
    if config.max_coins is not None:
        included = coverage_df[coverage_df["included"]].head(config.max_coins)["name"]
        coverage_df["included"] = coverage_df["name"].isin(set(included))
    return coverage_df


def takens_embedding(series: np.ndarray, dimension: int, delay: int) -> np.ndarray:
    n_points = len(series) - (dimension - 1) * delay
    if n_points <= 1:
        return np.empty((0, dimension), dtype=float)
    return np.column_stack([series[i * delay : i * delay + n_points] for i in range(dimension)])


def h0_persistence_features(series: np.ndarray, dimension: int, delay: int) -> dict[str, float]:
    cloud = takens_embedding(series, dimension, delay)
    if len(cloud) < 3:
        return {f"tda_h0_{name}": np.nan for name in ["sum", "mean", "std", "max", "q25", "q50", "q75", "entropy"]}
    distances = squareform(pdist(cloud, metric="euclidean"))
    mst = minimum_spanning_tree(distances).toarray()
    deaths = mst[mst > 0]
    if len(deaths) == 0:
        deaths = np.array([0.0])
    total = float(deaths.sum())
    probs = deaths / total if total > 0 else np.ones_like(deaths) / len(deaths)
    entropy = float(-(probs * np.log(probs + 1e-12)).sum())
    return {
        "tda_h0_sum": total,
        "tda_h0_mean": float(deaths.mean()),
        "tda_h0_std": float(deaths.std()),
        "tda_h0_max": float(deaths.max()),
        "tda_h0_q25": float(np.quantile(deaths, 0.25)),
        "tda_h0_q50": float(np.quantile(deaths, 0.50)),
        "tda_h0_q75": float(np.quantile(deaths, 0.75)),
        "tda_h0_entropy": entropy,
    }


def ripser_landscape_features(
    series: np.ndarray,
    dimension: int,
    delay: int,
    n_layers: int,
    n_bins: int,
    stop: float,
) -> dict[str, float]:
    if ripser is None or PersLandscapeApprox is None:
        raise RuntimeError("ripser and persim are required for tda_mode='ripser_landscape'.")
    base = h0_persistence_features(series, dimension, delay)
    names = [f"tda_h1_landscape_l{layer + 1}_b{bin_idx + 1}" for layer in range(n_layers) for bin_idx in range(n_bins)]
    cloud = takens_embedding(series, dimension, delay)
    if len(cloud) < 4:
        base.update({name: np.nan for name in names})
        return base
    diagrams = ripser(cloud, maxdim=1)["dgms"]
    h0 = diagrams[0][np.isfinite(diagrams[0]).all(axis=1)]
    h1 = diagrams[1][np.isfinite(diagrams[1]).all(axis=1)]
    if len(h1) == 0:
        base.update({name: 0.0 for name in names})
        base["tda_h1_count"] = 0.0
        base["tda_h1_total_persistence"] = 0.0
        base["tda_h1_max_persistence"] = 0.0
        return base
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            landscape = PersLandscapeApprox(
                start=0.0,
                stop=stop,
                num_steps=n_bins,
                dgms=[h0, h1],
                hom_deg=1,
            )
        values = np.asarray(landscape.values, dtype=float)
    except (ValueError, TypeError):
        values = np.zeros((0, n_bins), dtype=float)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    out = np.zeros((n_layers, n_bins), dtype=float)
    usable_layers = min(n_layers, values.shape[0])
    usable_bins = min(n_bins, values.shape[1])
    out[:usable_layers, :usable_bins] = values[:usable_layers, :usable_bins]
    persistence = h1[:, 1] - h1[:, 0]
    base.update(dict(zip(names, out.ravel())))
    base["tda_h1_count"] = float(len(h1))
    base["tda_h1_total_persistence"] = float(np.sum(persistence))
    base["tda_h1_max_persistence"] = float(np.max(persistence))
    return base


def compute_tda_features(series: np.ndarray, config: MVEConfig) -> dict[str, float]:
    if config.tda_mode == "h0_mst":
        return h0_persistence_features(series, config.takens_dimension, config.time_delay)
    if config.tda_mode == "ripser_landscape":
        return ripser_landscape_features(
            series,
            config.takens_dimension,
            config.time_delay,
            config.landscape_layers,
            config.landscape_bins,
            config.landscape_stop,
        )
    raise ValueError(f"Unsupported tda_mode: {config.tda_mode}")


def rolling_stat_features(r: np.ndarray, volume: np.ndarray, market_cap: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for lag in [1, 2, 3, 5, 7, 14]:
        out[f"ret_lag_{lag}"] = float(r[-lag]) if len(r) >= lag else np.nan
    for w in [7, 14, 30, 60, 90]:
        x = r[-w:] if len(r) >= w else r
        out[f"ret_mean_{w}"] = float(np.mean(x))
        out[f"ret_std_{w}"] = float(np.std(x))
        out[f"absret_mean_{w}"] = float(np.mean(np.abs(x)))
        out[f"ret_min_{w}"] = float(np.min(x))
        out[f"ret_max_{w}"] = float(np.max(x))
    wealth = np.exp(np.cumsum(r))
    running_max = np.maximum.accumulate(wealth)
    drawdown = wealth / np.maximum(running_max, 1e-12) - 1.0
    out["drawdown_min"] = float(drawdown.min())
    out["drawdown_last"] = float(drawdown[-1])
    lv = np.log1p(np.maximum(volume, 0))
    lm = np.log1p(np.maximum(market_cap, 0))
    out["log_volume_last"] = float(lv[-1])
    out["log_volume_mean_30"] = float(lv[-30:].mean())
    out["log_market_cap_last"] = float(lm[-1])
    out["log_market_cap_mean_30"] = float(lm[-30:].mean())
    return out


def make_feature_rows(panel: pd.DataFrame, coverage: pd.DataFrame, config: MVEConfig) -> tuple[pd.DataFrame, list[str], list[str]]:
    included = set(coverage.loc[coverage["included"], "name"])
    rows = []
    stat_cols: set[str] = set()
    tda_cols: set[str] = set()
    for coin, g in panel[panel["name"].isin(included)].groupby("name", sort=False):
        g = g.sort_values("date").drop_duplicates("date").reset_index(drop=True)
        close = g["close"].to_numpy(dtype=float)
        returns = np.diff(np.log(close), prepend=np.nan)
        volume = g["volume"].to_numpy(dtype=float)
        market_cap = g["market_cap"].to_numpy(dtype=float)
        max_start = len(g) - config.lookback - config.horizon
        if max_start <= 0:
            continue
        for start in range(1, max_start + 1, config.stride):
            end = start + config.lookback
            target_slice = returns[end : end + config.horizon]
            window_r = returns[start:end]
            if not np.isfinite(window_r).all() or not np.isfinite(target_slice).all():
                continue
            target_rv = math.sqrt(float(np.sum(target_slice**2)))
            stat = rolling_stat_features(window_r, volume[start:end], market_cap[start:end])
            tda = compute_tda_features(window_r, config)
            stat_cols.update(stat)
            tda_cols.update(tda)
            rows.append(
                {
                    "name": coin,
                    "window_start": g.loc[start, "date"],
                    "window_end": g.loc[end - 1, "date"],
                    "target_start": g.loc[end, "date"],
                    "target_end": g.loc[end + config.horizon - 1, "date"],
                    "target_rv": target_rv,
                    **stat,
                    **tda,
                }
            )
    features = pd.DataFrame(rows)
    stat_list = sorted(stat_cols)
    tda_list = sorted(tda_cols)
    return features, stat_list, tda_list


def split_by_coin_time(features: pd.DataFrame, config: MVEConfig) -> pd.DataFrame:
    parts = []
    for coin, g in features.sort_values(["name", "target_start"]).groupby("name", sort=False):
        n = len(g)
        train_end = int(n * config.train_ratio)
        val_end = int(n * (config.train_ratio + config.val_ratio))
        labels = np.array(["test"] * n, dtype=object)
        labels[:train_end] = "train"
        labels[train_end:val_end] = "val"
        out = g.copy()
        out["split"] = labels
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    corr = np.corrcoef(y_true, y_pred)[0, 1] if len(y_true) > 1 else np.nan
    return {"rmse": float(rmse), "mae": float(mae), "r2": float(r2), "pearson": float(corr)}


def fit_predict(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, cols: list[str], config: MVEConfig) -> np.ndarray:
    fit_df = pd.concat([train, val], ignore_index=True)
    if config.model == "hist_gradient_boosting":
        model = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=31,
            l2_regularization=0.01,
            early_stopping=True,
            validation_fraction=None,
            random_state=config.random_seed,
        )
    elif config.model == "xgboost":
        if XGBRegressor is None:
            raise RuntimeError("xgboost is required for model='xgboost'.")
        model = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=400,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=config.random_seed,
            n_jobs=4,
            tree_method="hist",
        )
    else:
        raise ValueError(f"Unsupported model: {config.model}")
    model.fit(fit_df[cols], fit_df["target_rv"])
    return model.predict(test[cols])


def run_models(features: pd.DataFrame, stat_cols: list[str], tda_cols: list[str], config: MVEConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = features[features["split"] == "train"].copy()
    val = features[features["split"] == "val"].copy()
    test = features[features["split"] == "test"].copy()

    rows = []
    pred_frames = []

    naive_by_coin = train.groupby("name")["target_rv"].median().to_dict()
    global_naive = float(train["target_rv"].median())
    naive_pred = test["name"].map(naive_by_coin).fillna(global_naive).to_numpy()
    rows.append({"model": "coin_median_train_rv", "feature_set": "naive", **regression_metrics(test["target_rv"].to_numpy(), naive_pred)})
    pred_frames.append(test[["name", "target_start", "target_rv"]].assign(model="coin_median_train_rv", pred=naive_pred))

    for feature_set, cols in [
        ("stat", stat_cols),
        ("tda", tda_cols),
        ("stat_plus_tda", stat_cols + tda_cols),
    ]:
        pred = fit_predict(train, val, test, cols, config)
        rows.append({"model": config.model, "feature_set": feature_set, **regression_metrics(test["target_rv"].to_numpy(), pred)})
        pred_frames.append(test[["name", "target_start", "target_rv"]].assign(model=config.model, feature_set=feature_set, pred=pred))

    metrics = pd.DataFrame(rows)
    predictions = pd.concat(pred_frames, ignore_index=True)
    return metrics, predictions


def write_coin_diagnostics(out: Path, predictions: pd.DataFrame) -> dict[str, object]:
    pred = predictions.copy()
    pred["feature_set"] = pred["feature_set"].fillna("naive")
    rows = []
    for (model, feature_set, coin), g in pred.groupby(["model", "feature_set", "name"], sort=False):
        err = g["pred"].to_numpy() - g["target_rv"].to_numpy()
        rows.append(
            {
                "model": model,
                "feature_set": feature_set,
                "name": coin,
                "n_test": int(len(g)),
                "rmse": float(np.sqrt(np.mean(err**2))),
                "mae": float(np.mean(np.abs(err))),
            }
        )
    coin_metrics = pd.DataFrame(rows)
    coin_metrics.to_csv(out / "coin_metrics_mve.csv", index=False, encoding="utf-8-sig")

    modeled = coin_metrics[coin_metrics["model"] != "coin_median_train_rv"]
    stat = modeled[modeled["feature_set"] == "stat"][["name", "n_test", "rmse", "mae"]].rename(
        columns={"rmse": "rmse_stat", "mae": "mae_stat"}
    )
    combo = modeled[modeled["feature_set"] == "stat_plus_tda"][["name", "rmse", "mae"]].rename(
        columns={"rmse": "rmse_stat_plus_tda", "mae": "mae_stat_plus_tda"}
    )
    delta = stat.merge(combo, on="name")
    delta["rmse_delta"] = delta["rmse_stat_plus_tda"] - delta["rmse_stat"]
    delta["rmse_pct_delta"] = delta["rmse_delta"] / delta["rmse_stat"] * 100
    delta["tda_improved_rmse"] = delta["rmse_delta"] < 0
    delta = delta.sort_values("rmse_delta")
    delta.to_csv(out / "coin_tda_delta_mve.csv", index=False, encoding="utf-8-sig")

    summary = {
        "coins_compared": int(len(delta)),
        "coins_tda_improved_rmse": int(delta["tda_improved_rmse"].sum()) if len(delta) else 0,
        "share_improved": float(delta["tda_improved_rmse"].mean()) if len(delta) else np.nan,
        "median_rmse_delta": float(delta["rmse_delta"].median()) if len(delta) else np.nan,
        "mean_rmse_delta": float(delta["rmse_delta"].mean()) if len(delta) else np.nan,
        "median_pct_delta": float(delta["rmse_pct_delta"].median()) if len(delta) else np.nan,
        "mean_pct_delta": float(delta["rmse_pct_delta"].mean()) if len(delta) else np.nan,
    }
    (out / "coin_tda_delta_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def write_notes(
    out: Path,
    config: MVEConfig,
    metrics: pd.DataFrame,
    coverage: pd.DataFrame,
    features: pd.DataFrame,
    coin_summary: dict[str, object],
) -> None:
    stat = metrics[metrics["feature_set"] == "stat"]
    combo = metrics[metrics["feature_set"] == "stat_plus_tda"]
    delta = None
    if not stat.empty and not combo.empty:
        delta = float(combo.iloc[0]["rmse"] - stat.iloc[0]["rmse"])
    lines = [
        "# MVE Run Notes",
        "",
        "This run is a minimum viable experiment, not final paper evidence.",
        "",
        "## Scope",
        "",
        f"- Output directory: `{out}`",
        f"- Max coins: `{config.max_coins}`",
        f"- Included coins: {int(coverage['included'].sum())}",
        f"- Feature rows/windows: {len(features)}",
        f"- Lookback: {config.lookback} days",
        f"- Horizon: {config.horizon} days",
        f"- Window stride: {config.stride}",
        "",
        "## TDA and model mode",
        "",
        f"- TDA mode: `{config.tda_mode}`",
        f"- Model: `{config.model}`",
        "",
        "`h0_mst` uses exact H0 persistent-homology summaries from the Takens point cloud via minimum-spanning-tree deaths.",
        "`ripser_landscape` adds H1 persistence landscape features computed with `ripser` and `persim`.",
        "",
        "## Main ablation",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Coin-level TDA delta",
        "",
        f"- Coins compared: {coin_summary.get('coins_compared')}",
        f"- Coins with lower RMSE after adding TDA: {coin_summary.get('coins_tda_improved_rmse')}",
        f"- Share improved: {coin_summary.get('share_improved'):.3f}",
        f"- Median RMSE delta: {coin_summary.get('median_rmse_delta'):.6f}",
        f"- Mean RMSE delta: {coin_summary.get('mean_rmse_delta'):.6f}",
        f"- Median percent delta: {coin_summary.get('median_pct_delta'):.3f}%",
        "",
    ]
    if delta is not None:
        direction = "lower" if delta < 0 else "higher"
        lines.extend(
            [
                "## Preliminary interpretation",
                "",
                f"`stat_plus_tda` RMSE is {abs(delta):.6f} {direction} than `stat` in this run.",
                "Treat this as a smoke-test signal only. It is not enough to claim that TDA works.",
                "",
            ]
        )
    lines.extend(
        [
            "## What must happen before paper-level claims",
            "",
            "- Run the full eligible coin set, not only the quick subset.",
            "- Add H1 persistence landscapes or images using a dedicated TDA library.",
            "- Use rolling-origin folds, not just one chronological split.",
            "- Report coin-level and fold-level uncertainty.",
            "- Keep negative or mixed TDA effects in the interpretation.",
            "",
        ]
    )
    (out / "mve_run_notes.md").write_text("\n".join(lines), encoding="utf-8")


def run(config: MVEConfig) -> dict[str, object]:
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    conn = connect(config.database_path)
    panel = load_panel(conn, config)
    conn.close()
    coverage = coin_coverage(panel, config)
    eligible_names = set(coverage.loc[coverage["included"], "name"])
    panel = panel[panel["name"].isin(eligible_names)].copy()
    features, stat_cols, tda_cols = make_feature_rows(panel, coverage, config)
    features = split_by_coin_time(features, config)
    metrics, predictions = run_models(features, stat_cols, tda_cols, config)

    coverage.to_csv(out / "coin_coverage_mve.csv", index=False, encoding="utf-8-sig")
    panel.to_csv(out / "source_priority_panel_mve.csv", index=False, encoding="utf-8-sig")
    features.to_csv(out / "features_mve.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(out / "metrics_mve.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(out / "predictions_mve.csv", index=False, encoding="utf-8-sig")
    coin_summary = write_coin_diagnostics(out, predictions)
    write_notes(out, config, metrics, coverage, features, coin_summary)
    info = {
        "config": asdict(config),
        "n_panel_rows": int(len(panel)),
        "n_included_coins": int(coverage["included"].sum()),
        "n_feature_rows": int(len(features)),
        "stat_feature_count": len(stat_cols),
        "tda_feature_count": len(tda_cols),
        "outputs": sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()),
        "coin_tda_delta_summary": coin_summary,
    }
    (out / "run_info_mve.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def parse_args() -> MVEConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database_path", default=r"D:\codex_crypto_cleaning\crypto_tda_recleaned.sqlite")
    parser.add_argument("--output_dir", default="outputs/mve_quick")
    parser.add_argument("--panel_table", default="auto")
    parser.add_argument("--min_days", type=int, default=1095)
    parser.add_argument("--min_coverage", type=float, default=0.95)
    parser.add_argument("--min_avg_market_cap", type=float, default=10_000_000)
    parser.add_argument("--max_coins", default="50")
    parser.add_argument("--lookback", type=int, default=90)
    parser.add_argument("--horizon", type=int, default=7)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--takens_dimension", type=int, default=3)
    parser.add_argument("--time_delay", type=int, default=1)
    parser.add_argument("--tda_mode", choices=["h0_mst", "ripser_landscape"], default="h0_mst")
    parser.add_argument("--landscape_layers", type=int, default=3)
    parser.add_argument("--landscape_bins", type=int, default=25)
    parser.add_argument("--landscape_stop", type=float, default=1.0)
    parser.add_argument("--model", choices=["hist_gradient_boosting", "xgboost"], default="hist_gradient_boosting")
    args = parser.parse_args()
    return MVEConfig(
        database_path=args.database_path,
        output_dir=args.output_dir,
        panel_table=args.panel_table,
        min_days=args.min_days,
        min_coverage=args.min_coverage,
        min_avg_market_cap=args.min_avg_market_cap,
        max_coins=parse_max_coins(args.max_coins),
        lookback=args.lookback,
        horizon=args.horizon,
        stride=args.stride,
        takens_dimension=args.takens_dimension,
        time_delay=args.time_delay,
        tda_mode=args.tda_mode,
        landscape_layers=args.landscape_layers,
        landscape_bins=args.landscape_bins,
        landscape_stop=args.landscape_stop,
        model=args.model,
    )


if __name__ == "__main__":
    result = run(parse_args())
    print(json.dumps(result, ensure_ascii=False, indent=2))
