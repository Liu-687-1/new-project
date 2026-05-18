from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from xgboost import XGBClassifier

from experiment_utils import (
    ExperimentConfig,
    classification_metrics,
    confusion_row,
    scale_feature_sets,
)


class FeatureDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def as_sequence(X):
    return X[:, None, :].astype(np.float32)


class LSTMClassifier(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=64):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=4096):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerClassifier(nn.Module):
    def __init__(self, input_dim=1, d_model=64, nhead=4, layers=2):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=128,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x):
        z = self.pos(self.proj(x))
        z = self.encoder(z)
        return self.head(z.mean(1)).squeeze(-1)


def train_torch_model(model, X_train, y_train, X_val, y_val, X_test, config, model_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    train_loader = DataLoader(FeatureDataset(X_train, y_train), batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(FeatureDataset(X_val, y_val), batch_size=config.batch_size, shuffle=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    best_loss = float("inf")
    patience = 0
    for _ in range(config.epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                losses.append(float(crit(model(xb), yb).detach().cpu()))
        val_loss = float(np.mean(losses)) if losses else float("inf")
        if val_loss < best_loss:
            best_loss = val_loss
            patience = 0
            torch.save(model.state_dict(), model_path)
        else:
            patience += 1
            if patience >= config.early_stopping_patience:
                break
    if model_path.exists():
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    out = []
    test_loader = DataLoader(FeatureDataset(X_test, np.zeros(len(X_test))), batch_size=config.batch_size)
    with torch.no_grad():
        for xb, _ in test_loader:
            out.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
    return np.concatenate(out)


def run_xgb(X_train, y_train, X_val, y_val, X_test, config):
    clf = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=config.random_seed,
        n_jobs=max(1, min(8, config.n_jobs)),
    )
    clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return clf.predict_proba(X_test)[:, 1]


def metrics_by_coin(meta, test_idx, y_test, prob, model, feature_set):
    pred_df = meta.iloc[test_idx].copy()
    pred_df["symbol"] = pred_df["symbol"].fillna("")
    pred_df["y"] = y_test
    pred_df["prob"] = prob
    rows = []
    for (coin, symbol), g in pred_df.groupby(["coin_name", "symbol"], sort=False, dropna=False):
        rows.append(
            {
                "coin_name": coin,
                "symbol": symbol,
                "model": model,
                "feature_set": feature_set,
                "n_test": len(g),
                "y0_count": int((g["y"] == 0).sum()),
                "y1_count": int((g["y"] == 1).sum()),
                **classification_metrics(g["y"].to_numpy(), g["prob"].to_numpy()),
            }
        )
    return pd.DataFrame(rows)


def macro_weighted(metrics_coin, pooled_rows):
    rows = []
    for (model, feature), g in metrics_coin.groupby(["model", "feature_set"], sort=False):
        weights = g["n_test"].to_numpy()
        for avg_name, w in [("macro", np.ones(len(g))), ("weighted", weights)]:
            row = {"average": avg_name, "model": model, "feature_set": feature}
            for col in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "mcc", "balanced_accuracy", "log_loss"]:
                vals = g[col].to_numpy(dtype=float)
                mask = np.isfinite(vals)
                row[col] = np.average(vals[mask], weights=w[mask]) if mask.any() else np.nan
            rows.append(row)
    pooled = pooled_rows.copy()
    pooled.insert(0, "average", "pooled")
    return pd.concat([pd.DataFrame(rows), pooled], ignore_index=True)


def run(config: ExperimentConfig):
    out = Path(config.output_dir)
    model_dir = out / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    original = np.load(out / "features_original_full.npy")
    tda = np.load(out / "features_tda_full.npy")
    y = np.load(out / "labels_full.npy")
    train_idx = np.load(out / "train_idx_full.npy")
    val_idx = np.load(out / "val_idx_full.npy")
    test_idx = np.load(out / "test_idx_full.npy")
    meta = pd.read_csv(out / "window_metadata_full.csv")
    feature_sets = scale_feature_sets(original, tda, train_idx, val_idx, test_idx, config.scaler_type)
    rows, cm_rows, coin_rows, prediction_rows = [], [], [], []
    active_models = []
    if config.run_xgboost:
        active_models.append("XGBoost")
    if config.run_lstm:
        active_models.append("LSTM")
    if config.run_transformer:
        active_models.append("Transformer")
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    for feature_set, (X_train, X_val, X_test) in tqdm(feature_sets.items(), desc="Feature sets"):
        for model_name in active_models:
            if model_name == "XGBoost":
                prob = run_xgb(X_train, y_train, X_val, y_val, X_test, config)
            elif model_name == "LSTM":
                prob = train_torch_model(
                    LSTMClassifier(input_dim=X_train.shape[1]),
                    as_sequence(X_train),
                    y_train,
                    as_sequence(X_val),
                    y_val,
                    as_sequence(X_test),
                    config,
                    model_dir / f"lstm_{feature_set}.pt",
                )
            else:
                prob = train_torch_model(
                    TransformerClassifier(input_dim=X_train.shape[1]),
                    as_sequence(X_train),
                    y_train,
                    as_sequence(X_val),
                    y_val,
                    as_sequence(X_test),
                    config,
                    model_dir / f"transformer_{feature_set}.pt",
                )
            row = {
                "model": model_name,
                "feature_set": feature_set,
                **classification_metrics(y_test, prob),
                "n_train": len(train_idx),
                "n_val": len(val_idx),
                "n_test": len(test_idx),
                "n_coins": meta["coin_name"].nunique(),
                "n_windows": len(meta),
                "scaler_type": config.scaler_type,
                "include_stablecoins": config.include_stablecoins,
                "window_size": config.window_size,
                "stride": config.stride,
                "takens_dimension": config.takens_dimension,
                "time_delay": config.time_delay,
                "landscape_layers": config.landscape_layers,
                "landscape_bins": config.landscape_bins,
            }
            rows.append(row)
            cm_rows.append(confusion_row(y_test, prob, model_name, feature_set))
            coin_rows.append(metrics_by_coin(meta, test_idx, y_test, prob, model_name, feature_set))
            pred = meta.iloc[test_idx][["global_window_id", "coin_name", "symbol", "target_time", "y"]].copy()
            pred["model"] = model_name
            pred["feature_set"] = feature_set
            pred["prob_up"] = prob
            prediction_rows.append(pred)

    metrics = pd.DataFrame(rows)
    def merge_existing(path, new_df):
        if path.exists():
            old = pd.read_csv(path)
            if {"model", "feature_set"}.issubset(old.columns) and not new_df.empty:
                keys = set(zip(new_df["model"], new_df["feature_set"]))
                old = old[~old.apply(lambda r: (r["model"], r["feature_set"]) in keys, axis=1)]
            return pd.concat([old, new_df], ignore_index=True)
        return new_df

    metrics = merge_existing(out / "metrics_full.csv", metrics)
    metrics.to_csv(out / "metrics_full.csv", index=False, encoding="utf-8-sig")
    cm_df = merge_existing(out / "confusion_matrices_full.csv", pd.DataFrame(cm_rows))
    cm_df.to_csv(out / "confusion_matrices_full.csv", index=False, encoding="utf-8-sig")
    by_coin = pd.concat(coin_rows, ignore_index=True)
    by_coin = merge_existing(out / "metrics_by_coin_full.csv", by_coin)
    by_coin.to_csv(out / "metrics_by_coin_full.csv", index=False, encoding="utf-8-sig")
    macro = macro_weighted(by_coin, metrics)
    macro.to_csv(out / "metrics_macro_weighted_full.csv", index=False, encoding="utf-8-sig")
    preds = merge_existing(out / "predictions_full.csv", pd.concat(prediction_rows, ignore_index=True))
    preds.to_csv(out / "predictions_full.csv", index=False, encoding="utf-8-sig")
    return metrics


if __name__ == "__main__":
    run(ExperimentConfig())
