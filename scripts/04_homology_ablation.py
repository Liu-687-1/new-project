from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiment_utils import ExperimentConfig, classification_metrics, scale_feature_sets
from scripts_compat import import_train_module


def run(config: ExperimentConfig):
    train_mod = import_train_module()
    out = Path(config.output_dir)
    original = np.load(out / "features_original_full.npy")
    h0 = np.load(out / "features_tda_h0_full.npy")
    h1 = np.load(out / "features_tda_h1_full.npy")
    y = np.load(out / "labels_full.npy")
    train_idx = np.load(out / "train_idx_full.npy")
    val_idx = np.load(out / "val_idx_full.npy")
    test_idx = np.load(out / "test_idx_full.npy")
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
    variants = {"H0 only": h0, "H1 only": h1, "H0+H1": np.hstack([h0, h1]).astype(np.float32)}
    rows = []
    for name, tda in variants.items():
        scaled = scale_feature_sets(original, tda, train_idx, val_idx, test_idx, config.scaler_type)
        X_train, X_val, X_test = scaled["TDA"]
        if config.run_xgboost:
            prob = train_mod.run_xgb(X_train, y_train, X_val, y_val, X_test, config)
            rows.append({"model": "XGBoost", "feature_set": name, **classification_metrics(y_test, prob)})
        if config.run_lstm:
            prob = train_mod.train_torch_model(
                train_mod.LSTMClassifier(input_dim=X_train.shape[1]),
                train_mod.as_sequence(X_train),
                y_train,
                train_mod.as_sequence(X_val),
                y_val,
                train_mod.as_sequence(X_test),
                config,
                out / "models" / f"homology_lstm_{name.replace(' ', '_')}.pt",
            )
            rows.append({"model": "LSTM", "feature_set": name, **classification_metrics(y_test, prob)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "homology_ablation_metrics_full.csv", index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    run(ExperimentConfig())
