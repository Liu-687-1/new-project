from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mve_tda_volatility import (  # noqa: E402
    MVEConfig,
    coin_coverage,
    compute_tda_features,
    connect,
    load_panel,
    rolling_stat_features,
)


@dataclass
class FormalConfig:
    database_path: str = r"D:\codex_crypto_cleaning\crypto_tda_recleaned.sqlite"
    panel_table: str = "modeling_daily_panel"
    output_dir: str = "outputs/formal_top100_landscape"
    max_coins: int | None = 100
    min_days: int = 1095
    min_coverage: float = 0.95
    min_avg_market_cap: float = 10_000_000
    lookback: int = 90
    horizon: int = 7
    stride: int = 10
    takens_dimension: int = 3
    time_delay: int = 1
    landscape_layers: int = 3
    landscape_bins: int = 20
    landscape_stop: float = 1.0
    train_ratio: float = 0.60
    val_ratio: float = 0.20
    test_ratio: float = 0.20
    epochs: int = 12
    batch_size: int = 256
    learning_rate: float = 1e-3
    random_seed: int = 42


def parse_max_coins(value: str) -> int | None:
    text = str(value).strip().lower()
    if text in {"none", "all", "null", ""}:
        return None
    return int(text)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson": float(np.corrcoef(y_true, y_pred)[0, 1]) if len(y_true) > 1 else np.nan,
    }


def build_dataset(config: FormalConfig) -> tuple[pd.DataFrame, np.ndarray, list[str], list[str], pd.DataFrame]:
    conn = connect(config.database_path)
    panel = load_panel(conn, MVEConfig(database_path=config.database_path, panel_table=config.panel_table))
    conn.close()
    mve_cfg = MVEConfig(
        database_path=config.database_path,
        panel_table=config.panel_table,
        min_days=config.min_days,
        min_coverage=config.min_coverage,
        min_avg_market_cap=config.min_avg_market_cap,
        max_coins=config.max_coins,
        lookback=config.lookback,
        horizon=config.horizon,
        stride=config.stride,
        takens_dimension=config.takens_dimension,
        time_delay=config.time_delay,
        tda_mode="ripser_landscape",
        landscape_layers=config.landscape_layers,
        landscape_bins=config.landscape_bins,
        landscape_stop=config.landscape_stop,
        model="xgboost",
    )
    coverage = coin_coverage(panel, mve_cfg)
    included = set(coverage.loc[coverage["included"], "name"])
    rows = []
    seqs = []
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
            window_r = returns[start:end]
            target_slice = returns[end : end + config.horizon]
            if not np.isfinite(window_r).all() or not np.isfinite(target_slice).all():
                continue
            stat = rolling_stat_features(window_r, volume[start:end], market_cap[start:end])
            tda = compute_tda_features(window_r, mve_cfg)
            target_rv = math.sqrt(float(np.sum(target_slice**2)))
            stat_cols.update(stat)
            tda_cols.update(tda)
            seqs.append(window_r.astype(np.float32))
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
    seq = np.vstack(seqs).astype(np.float32)
    return features, seq, sorted(stat_cols), sorted(tda_cols), coverage


def split_by_coin_time(features: pd.DataFrame, config: FormalConfig) -> pd.DataFrame:
    parts = []
    for _, g in features.sort_values(["name", "target_start"]).groupby("name", sort=False):
        n = len(g)
        train_end = int(n * config.train_ratio)
        val_end = int(n * (config.train_ratio + config.val_ratio))
        split = np.array(["test"] * n, dtype=object)
        split[:train_end] = "train"
        split[train_end:val_end] = "val"
        out = g.copy()
        out["split"] = split
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def scale_arrays(
    features: pd.DataFrame,
    seq: np.ndarray,
    stat_cols: list[str],
    tda_cols: list[str],
) -> dict[str, np.ndarray]:
    train_idx = features.index[features["split"] == "train"].to_numpy()
    seq_scaler = StandardScaler()
    seq_train_flat = seq[train_idx].reshape(-1, 1)
    seq_scaler.fit(seq_train_flat)
    seq_scaled = seq_scaler.transform(seq.reshape(-1, 1)).reshape(seq.shape).astype(np.float32)

    stat_scaler = StandardScaler()
    stat = features[stat_cols].to_numpy(dtype=np.float32)
    stat_scaled = stat_scaler.fit(stat[train_idx]).transform(stat).astype(np.float32)

    tda_scaler = StandardScaler()
    tda = features[tda_cols].to_numpy(dtype=np.float32)
    tda_scaled = tda_scaler.fit(tda[train_idx]).transform(tda).astype(np.float32)
    return {"seq": seq_scaled, "stat": stat_scaled, "tda": tda_scaled, "stat_tda": np.hstack([stat_scaled, tda_scaled]).astype(np.float32)}


def train_xgb(X_train, y_train, X_val, y_val, X_test, seed: int) -> np.ndarray:
    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=500,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=4,
        tree_method="hist",
    )
    X_fit = np.vstack([X_train, X_val])
    y_fit = np.concatenate([y_train, y_val])
    model.fit(X_fit, y_fit)
    return model.predict(X_test)


class LSTMRegressor(nn.Module):
    def __init__(self, tda_dim: int = 0, hidden: int = 48):
        super().__init__()
        self.encoder = nn.LSTM(input_size=1, hidden_size=hidden, num_layers=1, batch_first=True)
        self.tda_dim = tda_dim
        self.head = nn.Sequential(
            nn.LayerNorm(hidden + tda_dim),
            nn.Linear(hidden + tda_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, seq, tda=None):
        _, (h, _) = self.encoder(seq)
        z = h[-1]
        if self.tda_dim:
            z = torch.cat([z, tda], dim=1)
        return self.head(z).squeeze(1)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerRegressor(nn.Module):
    def __init__(self, tda_dim: int = 0, d_model: int = 48, nhead: int = 4):
        super().__init__()
        self.proj = nn.Linear(1, d_model)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=96,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.tda_dim = tda_dim
        self.head = nn.Sequential(
            nn.LayerNorm(d_model + tda_dim),
            nn.Linear(d_model + tda_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, seq, tda=None):
        z = self.encoder(self.pos(self.proj(seq))).mean(dim=1)
        if self.tda_dim:
            z = torch.cat([z, tda], dim=1)
        return self.head(z).squeeze(1)


def train_torch_model(model, seq, tda, y, train_idx, val_idx, test_idx, config: FormalConfig) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    has_tda = tda is not None
    y_mean = float(y[train_idx].mean())
    y_std = float(y[train_idx].std() + 1e-8)
    y_scaled = ((y - y_mean) / y_std).astype(np.float32)

    def make_dataset(idx):
        seq_tensor = torch.tensor(seq[idx, :, None], dtype=torch.float32)
        y_tensor = torch.tensor(y_scaled[idx], dtype=torch.float32)
        if has_tda:
            tda_tensor = torch.tensor(tda[idx], dtype=torch.float32)
            return TensorDataset(seq_tensor, tda_tensor, y_tensor)
        dummy = torch.zeros((len(idx), 1), dtype=torch.float32)
        return TensorDataset(seq_tensor, dummy, y_tensor)

    train_loader = DataLoader(make_dataset(train_idx), batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(make_dataset(val_idx), batch_size=config.batch_size, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best_state = None
    best_val = float("inf")
    patience = 0
    for _ in range(config.epochs):
        model.train()
        for batch in train_loader:
            xb, tb, yb = [x.to(device) for x in batch]
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb, tb if has_tda else None)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
        model.eval()
        losses = []
        with torch.no_grad():
            for batch in val_loader:
                xb, tb, yb = [x.to(device) for x in batch]
                losses.append(float(loss_fn(model(xb, tb if has_tda else None), yb).cpu()))
        val_loss = float(np.mean(losses)) if losses else float("inf")
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 3:
                break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    test_loader = DataLoader(make_dataset(test_idx), batch_size=config.batch_size, shuffle=False)
    preds = []
    with torch.no_grad():
        for batch in test_loader:
            xb, tb, _ = [x.to(device) for x in batch]
            preds.append(model(xb, tb if has_tda else None).cpu().numpy())
    return np.concatenate(preds) * y_std + y_mean


def run(config: FormalConfig) -> dict[str, object]:
    set_seed(config.random_seed)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    features, seq, stat_cols, tda_cols, coverage = build_dataset(config)
    features = split_by_coin_time(features, config)
    arrays = scale_arrays(features, seq, stat_cols, tda_cols)
    y = features["target_rv"].to_numpy(dtype=np.float32)
    train_idx = features.index[features["split"] == "train"].to_numpy()
    val_idx = features.index[features["split"] == "val"].to_numpy()
    test_idx = features.index[features["split"] == "test"].to_numpy()
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    rows = []
    pred_rows = []

    experiments = [
        ("XGBoost", "stat", lambda: train_xgb(arrays["stat"][train_idx], y_train, arrays["stat"][val_idx], y_val, arrays["stat"][test_idx], config.random_seed)),
        ("XGBoost", "tda_landscape", lambda: train_xgb(arrays["tda"][train_idx], y_train, arrays["tda"][val_idx], y_val, arrays["tda"][test_idx], config.random_seed)),
        ("XGBoost", "stat_plus_tda_landscape", lambda: train_xgb(arrays["stat_tda"][train_idx], y_train, arrays["stat_tda"][val_idx], y_val, arrays["stat_tda"][test_idx], config.random_seed)),
        ("LSTM", "sequence", lambda: train_torch_model(LSTMRegressor(0), arrays["seq"], None, y, train_idx, val_idx, test_idx, config)),
        ("LSTM", "sequence_plus_tda_landscape", lambda: train_torch_model(LSTMRegressor(arrays["tda"].shape[1]), arrays["seq"], arrays["tda"], y, train_idx, val_idx, test_idx, config)),
        ("Transformer", "sequence", lambda: train_torch_model(TransformerRegressor(0), arrays["seq"], None, y, train_idx, val_idx, test_idx, config)),
        ("Transformer", "sequence_plus_tda_landscape", lambda: train_torch_model(TransformerRegressor(arrays["tda"].shape[1]), arrays["seq"], arrays["tda"], y, train_idx, val_idx, test_idx, config)),
    ]

    test_meta = features.iloc[test_idx][["name", "target_start", "target_rv"]].reset_index(drop=True)
    for model_name, feature_set, fn in experiments:
        pred = fn()
        rows.append(
            {
                "model": model_name,
                "feature_set": feature_set,
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
                "n_test": int(len(test_idx)),
                "n_coins": int(features["name"].nunique()),
                **regression_metrics(y_test, pred),
            }
        )
        pred_rows.append(test_meta.assign(model=model_name, feature_set=feature_set, pred=pred))

    metrics = pd.DataFrame(rows)
    predictions = pd.concat(pred_rows, ignore_index=True)
    features.to_csv(out / "formal_features_metadata.csv", index=False, encoding="utf-8-sig")
    np.save(out / "formal_sequences.npy", seq)
    coverage.to_csv(out / "formal_coin_coverage.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(out / "formal_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(out / "formal_predictions.csv", index=False, encoding="utf-8-sig")
    notes = [
        "# Formal TDA + ML Pilot",
        "",
        "This run matches the intended study design: persistence landscape features are compared against non-TDA ML baselines.",
        "",
        "## Configuration",
        "",
        f"- Coins: {features['name'].nunique()}",
        f"- Windows: {len(features)}",
        f"- Lookback: {config.lookback}",
        f"- Horizon: {config.horizon}",
        f"- Stride: {config.stride}",
        f"- TDA: H0 summaries plus H1 persistence landscape",
        "",
        "## Metrics",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Interpretation Rule",
        "",
        "Treat this as a formal pilot. Paper-level claims still require rolling-origin validation and subgroup analysis.",
        "",
    ]
    (out / "formal_notes.md").write_text("\n".join(notes), encoding="utf-8")
    info = {
        "config": asdict(config),
        "n_windows": int(len(features)),
        "n_coins": int(features["name"].nunique()),
        "stat_feature_count": len(stat_cols),
        "tda_feature_count": len(tda_cols),
        "outputs": sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()),
    }
    (out / "formal_run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def parse_args() -> FormalConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--database_path", default=r"D:\codex_crypto_cleaning\crypto_tda_recleaned.sqlite")
    p.add_argument("--panel_table", default="modeling_daily_panel")
    p.add_argument("--output_dir", default="outputs/formal_top100_landscape")
    p.add_argument("--max_coins", default="100")
    p.add_argument("--lookback", type=int, default=90)
    p.add_argument("--horizon", type=int, default=7)
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--landscape_layers", type=int, default=3)
    p.add_argument("--landscape_bins", type=int, default=20)
    p.add_argument("--epochs", type=int, default=12)
    args = p.parse_args()
    return FormalConfig(
        database_path=args.database_path,
        panel_table=args.panel_table,
        output_dir=args.output_dir,
        max_coins=parse_max_coins(args.max_coins),
        lookback=args.lookback,
        horizon=args.horizon,
        stride=args.stride,
        landscape_layers=args.landscape_layers,
        landscape_bins=args.landscape_bins,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), ensure_ascii=False, indent=2))
