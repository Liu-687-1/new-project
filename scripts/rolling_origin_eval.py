from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover
    XGBRegressor = None


@dataclass
class RollingConfig:
    input_features: str = "outputs/mve_full_eligible_xgb_h0/features_mve.csv"
    output_dir: str = "outputs/rolling_h0_xgb"
    model: str = "xgboost"
    fold_starts: tuple[float, ...] = (0.50, 0.60, 0.70)
    val_fraction: float = 0.10
    test_fraction: float = 0.10
    min_train_rows_per_coin: int = 30
    min_val_rows_per_coin: int = 10
    min_test_rows_per_coin: int = 10
    random_seed: int = 42


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson": float(np.corrcoef(y_true, y_pred)[0, 1]) if len(y_true) > 1 else np.nan,
    }


def infer_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    metadata = {
        "name",
        "window_start",
        "window_end",
        "target_start",
        "target_end",
        "target_rv",
        "split",
        "coin_n",
        "coin_pos",
        "coin_frac",
        "fold_split",
    }
    tda_cols = [c for c in df.columns if c.startswith("tda_")]
    stat_cols = [c for c in df.columns if c not in metadata and not c.startswith("tda_")]
    return sorted(stat_cols), sorted(tda_cols)


def add_coin_order(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["name", "target_start"]).copy()
    out["coin_n"] = out.groupby("name")["target_start"].transform("size")
    out["coin_pos"] = out.groupby("name").cumcount()
    out["coin_frac"] = (out["coin_pos"] + 1) / out["coin_n"]
    return out


def assign_fold(df: pd.DataFrame, start: float, config: RollingConfig) -> pd.DataFrame:
    val_start = start
    val_end = start + config.val_fraction
    test_start = val_end
    test_end = val_end + config.test_fraction
    out = df.copy()
    out["fold_split"] = "unused"
    out.loc[out["coin_frac"] <= val_start, "fold_split"] = "train"
    out.loc[(out["coin_frac"] > val_start) & (out["coin_frac"] <= val_end), "fold_split"] = "val"
    out.loc[(out["coin_frac"] > test_start) & (out["coin_frac"] <= test_end), "fold_split"] = "test"

    counts = out.groupby(["name", "fold_split"]).size().unstack(fill_value=0)
    for col in ["train", "val", "test"]:
        if col not in counts:
            counts[col] = 0
    eligible = counts[
        (counts["train"] >= config.min_train_rows_per_coin)
        & (counts["val"] >= config.min_val_rows_per_coin)
        & (counts["test"] >= config.min_test_rows_per_coin)
    ].index
    out = out[out["name"].isin(eligible) & out["fold_split"].isin(["train", "val", "test"])].copy()
    return out


def make_model(config: RollingConfig):
    if config.model == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=31,
            l2_regularization=0.01,
            early_stopping=True,
            validation_fraction=None,
            random_state=config.random_seed,
        )
    if config.model == "xgboost":
        if XGBRegressor is None:
            raise RuntimeError("xgboost is required for model='xgboost'.")
        return XGBRegressor(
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
    raise ValueError(f"Unsupported model: {config.model}")


def evaluate_fold(fold_df: pd.DataFrame, fold_id: int, feature_sets: dict[str, list[str]], config: RollingConfig):
    train = fold_df[fold_df["fold_split"].isin(["train", "val"])].copy()
    test = fold_df[fold_df["fold_split"] == "test"].copy()
    y_test = test["target_rv"].to_numpy()
    rows = []
    pred_frames = []

    coin_median = train.groupby("name")["target_rv"].median().to_dict()
    global_median = float(train["target_rv"].median())
    naive_pred = test["name"].map(coin_median).fillna(global_median).to_numpy()
    rows.append(
        {
            "fold": fold_id,
            "model": "coin_median_train_rv",
            "feature_set": "naive",
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "n_coins": int(test["name"].nunique()),
            **regression_metrics(y_test, naive_pred),
        }
    )
    pred_frames.append(test[["name", "target_start", "target_rv"]].assign(fold=fold_id, model="coin_median_train_rv", feature_set="naive", pred=naive_pred))

    for feature_set, cols in feature_sets.items():
        model = make_model(config)
        model.fit(train[cols], train["target_rv"])
        pred = model.predict(test[cols])
        rows.append(
            {
                "fold": fold_id,
                "model": config.model,
                "feature_set": feature_set,
                "n_train": int(len(train)),
                "n_test": int(len(test)),
                "n_coins": int(test["name"].nunique()),
                **regression_metrics(y_test, pred),
            }
        )
        pred_frames.append(test[["name", "target_start", "target_rv"]].assign(fold=fold_id, model=config.model, feature_set=feature_set, pred=pred))

    return pd.DataFrame(rows), pd.concat(pred_frames, ignore_index=True)


def summarize_coin_deltas(predictions: pd.DataFrame, model_name: str) -> pd.DataFrame:
    rows = []
    for (fold, model, feature_set, coin), g in predictions.groupby(["fold", "model", "feature_set", "name"], sort=False):
        err = g["pred"].to_numpy() - g["target_rv"].to_numpy()
        rows.append(
            {
                "fold": fold,
                "model": model,
                "feature_set": feature_set,
                "name": coin,
                "n_test": int(len(g)),
                "rmse": float(np.sqrt(np.mean(err**2))),
                "mae": float(np.mean(np.abs(err))),
            }
        )
    coin = pd.DataFrame(rows)
    stat = coin[(coin["model"] == model_name) & (coin["feature_set"] == "stat")][["fold", "name", "n_test", "rmse"]].rename(columns={"rmse": "rmse_stat"})
    combo = coin[(coin["model"] == model_name) & (coin["feature_set"] == "stat_plus_tda")][["fold", "name", "rmse"]].rename(columns={"rmse": "rmse_stat_plus_tda"})
    delta = stat.merge(combo, on=["fold", "name"])
    delta["rmse_delta"] = delta["rmse_stat_plus_tda"] - delta["rmse_stat"]
    delta["rmse_pct_delta"] = delta["rmse_delta"] / delta["rmse_stat"] * 100
    delta["tda_improved_rmse"] = delta["rmse_delta"] < 0
    return delta.sort_values(["fold", "rmse_delta"])


def write_notes(out: Path, config: RollingConfig, metrics: pd.DataFrame, coin_delta: pd.DataFrame) -> None:
    metric_pivot = metrics[metrics["model"] == config.model].pivot(index="fold", columns="feature_set", values="rmse")
    metric_pivot["stat_plus_tda_minus_stat"] = metric_pivot.get("stat_plus_tda") - metric_pivot.get("stat")
    delta_summary = coin_delta.groupby("fold").agg(
        coins=("name", "nunique"),
        share_improved=("tda_improved_rmse", "mean"),
        median_rmse_delta=("rmse_delta", "median"),
        mean_rmse_delta=("rmse_delta", "mean"),
    )
    lines = [
        "# Rolling-Origin Evaluation Notes",
        "",
        "This run evaluates temporal robustness across expanding chronological folds.",
        "",
        "## Configuration",
        "",
        f"- Input features: `{config.input_features}`",
        f"- Model: `{config.model}`",
        f"- Fold starts: `{config.fold_starts}`",
        f"- Validation fraction per coin: `{config.val_fraction}`",
        f"- Test fraction per coin: `{config.test_fraction}`",
        "",
        "## Fold Metrics",
        "",
        metrics.to_markdown(index=False),
        "",
        "## RMSE Delta",
        "",
        metric_pivot.reset_index().to_markdown(index=False),
        "",
        "## Coin-Level Delta Summary",
        "",
        delta_summary.reset_index().to_markdown(index=False),
        "",
        "## Interpretation Guardrails",
        "",
        "- Treat TDA as useful only if improvements persist across folds and are not limited to a few coins.",
        "- Negative or mixed fold results should be reported directly.",
        "- This script evaluates existing features; it does not retune TDA parameters inside each fold.",
        "",
    ]
    (out / "rolling_origin_notes.md").write_text("\n".join(lines), encoding="utf-8")


def run(config: RollingConfig) -> dict[str, object]:
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(config.input_features, parse_dates=["window_start", "window_end", "target_start", "target_end"])
    df = add_coin_order(df)
    stat_cols, tda_cols = infer_feature_columns(df)
    feature_sets = {
        "stat": stat_cols,
        "tda": tda_cols,
        "stat_plus_tda": stat_cols + tda_cols,
    }

    metric_frames = []
    pred_frames = []
    fold_reports = []
    for i, start in enumerate(config.fold_starts, 1):
        fold_df = assign_fold(df, start, config)
        fold_reports.append(
            {
                "fold": i,
                "start_fraction": start,
                "n_rows": int(len(fold_df)),
                "n_coins": int(fold_df["name"].nunique()),
                "n_train": int((fold_df["fold_split"] == "train").sum()),
                "n_val": int((fold_df["fold_split"] == "val").sum()),
                "n_test": int((fold_df["fold_split"] == "test").sum()),
            }
        )
        metrics, preds = evaluate_fold(fold_df, i, feature_sets, config)
        metric_frames.append(metrics)
        pred_frames.append(preds)

    metrics = pd.concat(metric_frames, ignore_index=True)
    predictions = pd.concat(pred_frames, ignore_index=True)
    coin_delta = summarize_coin_deltas(predictions, config.model)
    fold_report = pd.DataFrame(fold_reports)

    metrics.to_csv(out / "rolling_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(out / "rolling_predictions.csv", index=False, encoding="utf-8-sig")
    coin_delta.to_csv(out / "rolling_coin_tda_delta.csv", index=False, encoding="utf-8-sig")
    fold_report.to_csv(out / "rolling_fold_report.csv", index=False, encoding="utf-8-sig")
    write_notes(out, config, metrics, coin_delta)
    info = {
        "config": asdict(config),
        "stat_feature_count": len(stat_cols),
        "tda_feature_count": len(tda_cols),
        "folds": fold_reports,
        "outputs": sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()),
    }
    (out / "rolling_run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def parse_args() -> RollingConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_features", default="outputs/mve_full_eligible_xgb_h0/features_mve.csv")
    parser.add_argument("--output_dir", default="outputs/rolling_h0_xgb")
    parser.add_argument("--model", choices=["hist_gradient_boosting", "xgboost"], default="xgboost")
    parser.add_argument("--fold_starts", default="0.50,0.60,0.70")
    parser.add_argument("--val_fraction", type=float, default=0.10)
    parser.add_argument("--test_fraction", type=float, default=0.10)
    args = parser.parse_args()
    return RollingConfig(
        input_features=args.input_features,
        output_dir=args.output_dir,
        model=args.model,
        fold_starts=tuple(float(x.strip()) for x in args.fold_starts.split(",") if x.strip()),
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
    )


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), ensure_ascii=False, indent=2))
