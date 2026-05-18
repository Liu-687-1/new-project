from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_utils import (
    ExperimentConfig,
    audit_database,
    build_coin_coverage,
    build_full_features,
    classification_metrics,
    load_daily_data,
    purged_split,
    scale_feature_sets,
)
from scripts_compat import import_train_module


def run(config: ExperimentConfig):
    train_mod = import_train_module()
    out = Path(config.output_dir)
    audit = audit_database(config)
    table = config.selected_table or audit["selected_table"]
    daily = load_daily_data(config, table, audit["mapping"])
    rows = []
    grid = product([30, 45, 60], [5], [2, 3, 4], [1, 2], [3, 5], [30, 50])
    for ws, stride, dim, delay, layers, bins in grid:
        cfg = replace(
            config,
            window_size=ws,
            stride=stride,
            takens_dimension=dim,
            time_delay=delay,
            landscape_layers=layers,
            landscape_bins=bins,
            run_lstm=False,
            run_transformer=False,
            run_random_controls=False,
            run_homology_ablation=False,
        )
        coverage = build_coin_coverage(daily, cfg)
        try:
            original, _, _, tda, y, meta, _failed = build_full_features(daily, coverage, cfg)
            train_idx, val_idx, test_idx, _split = purged_split(meta, cfg)
            if len(test_idx) == 0 or len(val_idx) == 0:
                continue
            sets = scale_feature_sets(original, tda, train_idx, val_idx, test_idx, cfg.scaler_type)
            y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
            for feature_set in ["Original", "TDA", "Original+TDA"]:
                X_train, X_val, X_test = sets[feature_set]
                prob = train_mod.run_xgb(X_train, y_train, X_val, y_val, X_test, cfg)
                rows.append(
                    {
                        "window_size": ws,
                        "stride": stride,
                        "takens_dimension": dim,
                        "time_delay": delay,
                        "landscape_layers": layers,
                        "landscape_bins": bins,
                        "model": "XGBoost",
                        "feature_set": feature_set,
                        **classification_metrics(y_test, prob),
                        "n_coins": meta["coin_name"].nunique(),
                        "n_windows": len(meta),
                    }
                )
            pd.DataFrame(rows).to_csv(out / "robustness_grid_metrics_full.csv", index=False, encoding="utf-8-sig")
        except Exception as exc:
            rows.append(
                {
                    "window_size": ws,
                    "stride": stride,
                    "takens_dimension": dim,
                    "time_delay": delay,
                    "landscape_layers": layers,
                    "landscape_bins": bins,
                    "model": "XGBoost",
                    "feature_set": "FAILED",
                    "error": repr(exc),
                    "n_coins": 0,
                    "n_windows": 0,
                }
            )
            pd.DataFrame(rows).to_csv(out / "robustness_grid_metrics_full.csv", index=False, encoding="utf-8-sig")
    df = pd.DataFrame(rows)
    df.to_csv(out / "robustness_grid_metrics_full.csv", index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    run(ExperimentConfig())
