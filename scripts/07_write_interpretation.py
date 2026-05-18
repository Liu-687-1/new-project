from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from experiment_utils import ExperimentConfig


def run(config: ExperimentConfig):
    out = Path(config.output_dir)
    metrics = pd.read_csv(out / "metrics_full.csv") if (out / "metrics_full.csv").exists() else pd.DataFrame()
    coverage = pd.read_csv(out / "coin_coverage_full.csv") if (out / "coin_coverage_full.csv").exists() else pd.DataFrame()
    class_dist = pd.read_csv(out / "class_distribution_full.csv") if (out / "class_distribution_full.csv").exists() else pd.DataFrame()
    controls = pd.read_csv(out / "random_control_metrics_full.csv") if (out / "random_control_metrics_full.csv").exists() else pd.DataFrame()
    homology = pd.read_csv(out / "homology_ablation_metrics_full.csv") if (out / "homology_ablation_metrics_full.csv").exists() else pd.DataFrame()
    run_info = json.loads((out / "run_info_full.json").read_text(encoding="utf-8")) if (out / "run_info_full.json").exists() else {}

    best = metrics.sort_values(["f1", "roc_auc"], ascending=False).head(1)
    best_text = "No completed metric rows." if best.empty else best.to_dict("records")[0]
    total_coins = coverage["coin_name"].nunique() if not coverage.empty else "unknown"
    included = int(coverage["included"].sum()) if "included" in coverage else "unknown"
    excluded = int((~coverage["included"]).sum()) if "included" in coverage else "unknown"
    overall = class_dist[(class_dist["scope"] == "overall") & (class_dist["split"] == "all")].head(1)
    imbalance = "unknown"
    if not overall.empty:
        y0 = float(overall.iloc[0]["y0_ratio"])
        y1 = float(overall.iloc[0]["y1_ratio"])
        imbalance = f"y0={y0:.3f}, y1={y1:.3f}"

    report = f"""# Full Experiment Interpretation

## 1. Experiment Purpose

This experiment evaluates whether persistence-landscape TDA features add predictive signal for cryptocurrency next-period return direction. The target is defined per coin as `y=1` when the next log return is positive and `y=0` otherwise.

## 2. Data Coverage

- Raw unique coins identified in coverage table: {total_coins}
- Coins included in the full experiment: {included}
- Coins excluded: {excluded}
- Total windows: {run_info.get("total_windows", "unknown")}

Every excluded coin is listed in `coin_coverage_full.csv` with an explicit `excluded_reason`.

## 3. Why the Previous Run Used 8 Coins

The earlier script used a default `max_coins=8` demo setting and selected the top coins by market capitalization. This has been corrected: the new configuration uses `MAX_COINS = None` / `max_coins=None` by default, so all coins passing the validity, market-cap, window-count, and split requirements are used.

## 4. Label Distribution

Overall class balance: {imbalance}. Severe imbalance should be interpreted through PR-AUC, balanced accuracy, MCC, and per-coin metrics rather than F1 alone.

## 5. Main Results

Best pooled row by F1 then ROC-AUC:

```json
{json.dumps(best_text, ensure_ascii=False, indent=2, default=str)}
```

The results should be read cautiously. A pooled improvement from TDA is not enough by itself; it must also be visible in macro/weighted per-coin results and survive random/noise controls.

## 6. Original vs TDA vs Original+TDA

The `metrics_full.csv`, `metrics_by_coin_full.csv`, and `metrics_macro_weighted_full.csv` files compare Original, TDA, and Original+TDA across XGBoost, LSTM, and Transformer. These files are the primary source for claims about whether TDA improves prediction.

## 7. Random Controls

`random_control_metrics_full.csv` compares Original, Original+RandomNoise, Original+ShuffledTDA, and Original+TDA for XGBoost and LSTM. RandomNoise checks whether gains are merely caused by adding dimensions. ShuffledTDA checks whether alignment between topology and labels matters.

## 8. H0/H1 Contribution

`homology_ablation_metrics_full.csv` compares H0 only, H1 only, and H0+H1. This helps identify whether connected-component structure or loop-like structure contributes more to performance.

## 9. Per-Coin Stability

Per-coin results are in `metrics_by_coin_full.csv`. If performance is concentrated in only a few assets, the conclusion should be framed as coin-dependent rather than market-wide.

## 10. ROC-AUC Near 0.5

If ROC-AUC is close to 0.5 for many model/feature pairs, the model is close to random ranking. In that case, do not claim economically meaningful predictability without additional validation.

## 11. Leakage Controls

The split is chronological within each coin. An embargo gap equal to `window_size` separates train/validation/test segments to reduce leakage caused by overlapping sliding windows. Scalers are fit only on the training split and then applied to validation/test.

## 12. Outliers

`tda_outlier_report_full.csv` lists the top 30 PCA-extreme TDA windows, including return range, return volatility, and TDA norm. These should be inspected before interpreting PCA clusters as market regimes.

## 13. Paper-Ready Claim

Results may support a cautious statement such as: “TDA features show incremental predictive value in some models and assets, but the stability of this gain depends on window parameters, market regime, and model structure. Random-feature and ShuffledTDA controls are used to test whether gains reflect real topological information rather than increased dimensionality.”

## 14. What Not To Overstate

Do not claim that TDA is universally effective, that it predicts all cryptocurrencies, or that pooled F1 alone proves market predictability. Avoid economic trading claims unless transaction costs, walk-forward validation, and calibration are added.

## 15. Next Steps

Recommended next steps are walk-forward retraining, transaction-cost-aware backtesting, calibration analysis, market-regime stratification, and sensitivity checks for persistence landscape resolution and Takens parameters.
"""
    (out / "experiment_interpretation_full.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    run(ExperimentConfig())
