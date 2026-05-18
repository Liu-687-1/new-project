from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiment_utils import (
    ExperimentConfig,
    audit_database,
    build_coin_coverage,
    build_full_features,
    class_distribution,
    load_daily_data,
    purged_split,
)


def run(config: ExperimentConfig):
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cache" / "tda_features").mkdir(parents=True, exist_ok=True)

    audit = audit_database(config)
    table = config.selected_table or audit["selected_table"]
    mapping = audit["mapping"]
    daily = load_daily_data(config, table, mapping)

    coverage = build_coin_coverage(daily, config)
    coverage.to_csv(out / "coin_coverage_full.csv", index=False, encoding="utf-8-sig")

    original, h0, h1, tda, y, meta, failed = build_full_features(daily, coverage, config)
    full = np.hstack([original, tda]).astype(np.float32)

    np.save(out / "features_original_full.npy", original)
    np.save(out / "features_tda_full.npy", tda)
    np.save(out / "features_tda_h0_full.npy", h0)
    np.save(out / "features_tda_h1_full.npy", h1)
    np.save(out / "features_original_tda_full.npy", full)
    np.save(out / "labels_full.npy", y)
    meta.to_csv(out / "window_metadata_full.csv", index=False, encoding="utf-8-sig")
    failed.to_csv(out / "tda_failed_coins.csv", index=False, encoding="utf-8-sig")

    train_idx, val_idx, test_idx, split_report = purged_split(meta, config)
    insufficient = split_report[
        (split_report["n_train"] <= 0) | (split_report["n_val"] <= 0) | (split_report["n_test"] <= 0)
    ]
    if not insufficient.empty:
        bad = set(zip(insufficient["coin_name"], insufficient["symbol"].fillna("")))
        coverage.loc[
            coverage.apply(lambda r: (r["coin_name"], r["symbol"] if pd.notna(r["symbol"]) else "") in bad, axis=1),
            ["included", "excluded_reason"],
        ] = [False, "insufficient_samples_after_purged_split"]
        coverage.to_csv(out / "coin_coverage_full.csv", index=False, encoding="utf-8-sig")
    np.save(out / "train_idx_full.npy", train_idx)
    np.save(out / "val_idx_full.npy", val_idx)
    np.save(out / "test_idx_full.npy", test_idx)
    split_report.to_csv(out / "split_report_full.csv", index=False, encoding="utf-8-sig")

    class_dist = class_distribution(meta, y, train_idx, val_idx, test_idx)
    class_dist.to_csv(out / "class_distribution_full.csv", index=False, encoding="utf-8-sig")

    # Mark coins that failed during feature/TDA computation explicitly in coverage.
    if not failed.empty:
        failed_keys = set(zip(failed["coin"], failed["symbol"]))
        mask = coverage.apply(lambda r: (r["coin_name"], r["symbol"] or "") in failed_keys, axis=1)
        coverage.loc[mask, "included"] = False
        coverage.loc[mask, "excluded_reason"] = "tda_or_window_feature_failed"
        coverage.to_csv(out / "coin_coverage_full.csv", index=False, encoding="utf-8-sig")

    return {
        "audit": audit,
        "coverage": coverage,
        "meta": meta,
        "failed": failed,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
    }


if __name__ == "__main__":
    run(ExperimentConfig())
