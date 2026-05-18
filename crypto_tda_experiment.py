import argparse
import json
import math
import os
import random
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from gtda.diagrams import PersistenceLandscape
from gtda.homology import VietorisRipsPersistence
from gtda.time_series import TakensEmbedding
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from xgboost import XGBClassifier


RANDOM_SEED = 42
ASCII_TMP = Path(r"D:\crypto_tda_workspace\tmp")
ASCII_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMP", str(ASCII_TMP))
os.environ.setdefault("TEMP", str(ASCII_TMP))
os.environ.setdefault("JOBLIB_TEMP_FOLDER", str(ASCII_TMP))


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_coins(conn: sqlite3.Connection, max_coins: int, min_days: int) -> list[str]:
    query = """
    WITH daily AS (
        SELECT name, date, AVG(price) AS price, AVG(volume) AS volume, AVG(market_cap) AS market_cap
        FROM filtered
        WHERE price > 0 AND market_cap >= 1000000
        GROUP BY name, date
    )
    SELECT name, COUNT(*) AS n_days, AVG(market_cap) AS avg_market_cap
    FROM daily
    GROUP BY name
    HAVING n_days >= ?
    ORDER BY avg_market_cap DESC
    LIMIT ?
    """
    rows = conn.execute(query, (min_days, max_coins)).fetchall()
    return [row[0] for row in rows]


def load_daily_from_sqlite(db_path: Path, max_coins: int, min_days: int) -> tuple[pd.DataFrame, list[str]]:
    conn = sqlite3.connect(db_path)
    coins = select_coins(conn, max_coins=max_coins, min_days=min_days)
    if not coins:
        raise ValueError(f"No coins found with at least {min_days} daily observations.")

    placeholders = ",".join("?" for _ in coins)
    query = f"""
    SELECT name, date, AVG(price) AS price, AVG(volume) AS volume, AVG(market_cap) AS market_cap
    FROM filtered
    WHERE name IN ({placeholders}) AND price > 0 AND market_cap >= 1000000
    GROUP BY name, date
    ORDER BY name, date
    """
    df = pd.read_sql_query(query, conn, params=coins, parse_dates=["date"])
    conn.close()
    return df, coins


def load_daily_from_excel(xlsx_path: Path, max_coins: int, min_days: int) -> tuple[pd.DataFrame, list[str]]:
    frames = []
    for sheet in pd.ExcelFile(xlsx_path).sheet_names:
        if not sheet.startswith("Cleaned_Data_"):
            continue
        part = pd.read_excel(
            xlsx_path,
            sheet_name=sheet,
            usecols=["name", "date", "price", "volume", "market_cap"],
        )
        frames.append(part)
    raw = pd.concat(frames, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw[(raw["price"] > 0) & (raw["market_cap"] >= 1_000_000)]
    daily = (
        raw.groupby(["name", "date"], as_index=False)
        .agg(price=("price", "mean"), volume=("volume", "mean"), market_cap=("market_cap", "mean"))
        .sort_values(["name", "date"])
    )
    coin_stats = (
        daily.groupby("name")
        .agg(n_days=("date", "size"), avg_market_cap=("market_cap", "mean"))
        .query("n_days >= @min_days")
        .sort_values("avg_market_cap", ascending=False)
        .head(max_coins)
    )
    coins = coin_stats.index.tolist()
    return daily[daily["name"].isin(coins)].copy(), coins


def complete_daily_series(df_coin: pd.DataFrame) -> pd.DataFrame:
    df_coin = df_coin.sort_values("date").drop_duplicates("date").set_index("date")
    idx = pd.date_range(df_coin.index.min(), df_coin.index.max(), freq="D")
    out = df_coin.reindex(idx)
    out["name"] = out["name"].ffill().bfill()
    for col in ["price", "volume", "market_cap"]:
        out[col] = out[col].interpolate(method="time").ffill().bfill()
    out.index.name = "date"
    return out.reset_index()


def make_windows(
    daily: pd.DataFrame,
    window_size: int,
    stride: int,
    max_windows_per_coin: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    original_rows = []
    seq_rows = []
    labels = []
    meta_rows = []

    for coin, group in daily.groupby("name", sort=False):
        g = complete_daily_series(group)
        price = g["price"].astype(float).to_numpy()
        volume = np.log1p(g["volume"].astype(float).to_numpy())
        market_cap = np.log1p(g["market_cap"].astype(float).to_numpy())
        returns = np.diff(np.log(price), prepend=np.log(price[0]))
        returns = np.nan_to_num(returns, nan=0.0, posinf=0.0, neginf=0.0)

        starts = list(range(1, len(g) - window_size - 1, stride))
        if len(starts) > max_windows_per_coin:
            starts = starts[-max_windows_per_coin:]

        for start in starts:
            end = start + window_size
            r = returns[start:end]
            v = volume[start:end]
            mc = market_cap[start:end]
            if not np.isfinite(r).all():
                continue

            seq_rows.append(r.reshape(-1, 1))
            original_rows.append(
                np.concatenate(
                    [
                        r,
                        [
                            r.mean(),
                            r.std(),
                            r.min(),
                            r.max(),
                            r[-1],
                            r[-5:].mean() if len(r) >= 5 else r.mean(),
                            v[-1],
                            v.mean(),
                            mc[-1],
                            mc.mean(),
                        ],
                    ]
                )
            )
            labels.append(int(returns[end] > 0))
            meta_rows.append(
                {
                    "coin": coin,
                    "window_start": g.loc[start, "date"],
                    "window_end": g.loc[end - 1, "date"],
                    "target_date": g.loc[end, "date"],
                    "target_return": returns[end],
                }
            )

    return (
        np.asarray(original_rows, dtype=np.float32),
        np.asarray(seq_rows, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        pd.DataFrame(meta_rows),
    )


def compute_tda_features(
    seq_windows: np.ndarray,
    takens_dimension: int,
    time_delay: int,
    n_layers: int,
    n_bins: int,
) -> np.ndarray:
    flat_series = seq_windows.squeeze(-1)
    takens = TakensEmbedding(
        dimension=takens_dimension,
        time_delay=time_delay,
        stride=1,
        flatten=False,
        ensure_last_value=True,
    )
    point_clouds = takens.fit_transform(flat_series)
    vr = VietorisRipsPersistence(homology_dimensions=[0, 1], n_jobs=-1)
    diagrams = vr.fit_transform(point_clouds)
    landscape = PersistenceLandscape(n_layers=n_layers, n_bins=n_bins, n_jobs=-1)
    tda = landscape.fit_transform(diagrams)
    return tda.reshape(tda.shape[0], -1).astype(np.float32)


def split_by_coin_time(meta: pd.DataFrame, test_size: float) -> tuple[np.ndarray, np.ndarray]:
    train_parts = []
    test_parts = []
    for _, idx in meta.groupby("coin", sort=False).groups.items():
        idx = np.asarray(list(idx))
        cut = max(1, int(len(idx) * (1 - test_size)))
        train_parts.append(idx[:cut])
        test_parts.append(idx[cut:])
    return np.concatenate(train_parts), np.concatenate(test_parts)


def scale_tabular(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    return scaler.fit_transform(X_train).astype(np.float32), scaler.transform(X_test).astype(np.float32)


class TabularDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


class LSTMClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 48):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


class TransformerClassifier(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 48, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=96,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        z = self.proj(x)
        z = self.encoder(z)
        return self.fc(z.mean(dim=1)).squeeze(-1)


def tabular_to_sequence(X: np.ndarray) -> np.ndarray:
    return X[:, None, :]


def train_torch_model(model: nn.Module, X_train, y_train, X_test, epochs: int, batch_size: int) -> np.ndarray:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    train_loader = DataLoader(TabularDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    preds = []
    loader = DataLoader(TabularDataset(X_test, np.zeros(len(X_test))), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for xb, _ in loader:
            logits = model(xb.to(device))
            preds.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(preds)


def evaluate_predictions(y_true: np.ndarray, prob: np.ndarray) -> dict:
    pred = (prob >= 0.5).astype(int)
    out = {
        "accuracy": accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
        "rmse_prob": math.sqrt(mean_squared_error(y_true, prob)),
    }
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, prob)
    else:
        out["roc_auc"] = np.nan
    return out


def run_models(feature_sets: dict[str, np.ndarray], seq_windows: np.ndarray, y: np.ndarray, meta: pd.DataFrame, args):
    train_idx, test_idx = split_by_coin_time(meta, args.test_size)
    rows = []
    predictions = []

    for feature_name, X in feature_sets.items():
        X_train, X_test = scale_tabular(X[train_idx], X[test_idx])
        y_train, y_test = y[train_idx], y[test_idx]

        xgb = XGBClassifier(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_SEED,
            n_jobs=2,
        )
        xgb.fit(X_train, y_train)
        prob = xgb.predict_proba(X_test)[:, 1]
        rows.append({"model": "XGBoost", "feature_set": feature_name, **evaluate_predictions(y_test, prob)})
        predictions.append(
            pd.DataFrame(
                {
                    "model": "XGBoost",
                    "feature_set": feature_name,
                    "prob_up": prob,
                    "pred": (prob >= 0.5).astype(int),
                    "true": y_test,
                    "row_index": test_idx,
                }
            )
        )

        lstm_prob = train_torch_model(
            LSTMClassifier(input_dim=X_train.shape[1]),
            tabular_to_sequence(X_train),
            y_train,
            tabular_to_sequence(X_test),
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        rows.append({"model": "LSTM", "feature_set": feature_name, **evaluate_predictions(y_test, lstm_prob)})

        transformer_prob = train_torch_model(
            TransformerClassifier(input_dim=X_train.shape[1]),
            tabular_to_sequence(X_train),
            y_train,
            tabular_to_sequence(X_test),
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        rows.append(
            {"model": "Transformer", "feature_set": feature_name, **evaluate_predictions(y_test, transformer_prob)}
        )

    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True), train_idx, test_idx


def write_plots(results: pd.DataFrame, tda: np.ndarray, y: np.ndarray, predictions: pd.DataFrame, output_dir: Path) -> None:
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(11, 6))
    sns.barplot(data=results, x="feature_set", y="f1", hue="model")
    plt.title("Ablation Study: F1 by Feature Set")
    plt.tight_layout()
    plt.savefig(output_dir / "ablation_f1.png", dpi=180)
    plt.close()

    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    tda_2d = pca.fit_transform(StandardScaler().fit_transform(tda))
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(tda_2d[:, 0], tda_2d[:, 1], c=y, cmap="coolwarm", alpha=0.65, s=18)
    plt.legend(*scatter.legend_elements(), title="Next return up")
    plt.title("Persistence Landscape PCA Projection")
    plt.tight_layout()
    plt.savefig(output_dir / "tda_pca.png", dpi=180)
    plt.close()

    best = results.sort_values(["f1", "accuracy"], ascending=False).iloc[0]
    pred_plot = predictions[
        (predictions["model"] == "XGBoost") & (predictions["feature_set"] == best["feature_set"])
    ].head(220)
    if not pred_plot.empty:
        plt.figure(figsize=(12, 5))
        plt.plot(pred_plot["true"].to_numpy(), label="True", linewidth=1.6)
        plt.plot(pred_plot["prob_up"].to_numpy(), label="Predicted probability", linewidth=1.3)
        plt.title(f"Prediction Trace: XGBoost / {best['feature_set']}")
        plt.ylim(-0.05, 1.05)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "prediction_trace.png", dpi=180)
        plt.close()


def save_excel_summary(results: pd.DataFrame, coin_summary: pd.DataFrame, output_dir: Path) -> None:
    with pd.ExcelWriter(output_dir / "tda_experiment_summary.xlsx", engine="openpyxl") as writer:
        results.sort_values(["feature_set", "model"]).to_excel(writer, sheet_name="Metrics", index=False)
        coin_summary.to_excel(writer, sheet_name="Coins", index=False)


def parse_args():
    parser = argparse.ArgumentParser(description="Crypto time-series prediction with TDA features.")
    parser.add_argument("--db", default=r"D:\codex_crypto_cleaning\crypto_cleaning.sqlite")
    parser.add_argument("--xlsx", default=r"D:\crypto_tda_workspace\crypto_data.xlsx")
    parser.add_argument("--output-dir", default=r"D:\crypto_tda_workspace\outputs")
    parser.add_argument("--max-coins", type=int, default=8)
    parser.add_argument("--min-days", type=int, default=900)
    parser.add_argument("--window-size", type=int, default=45)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--max-windows-per-coin", type=int, default=180)
    parser.add_argument("--takens-dimension", type=int, default=3)
    parser.add_argument("--time-delay", type=int, default=1)
    parser.add_argument("--landscape-layers", type=int, default=5)
    parser.add_argument("--landscape-bins", type=int, default=50)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    set_seed()
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    db_path = Path(args.db)
    if db_path.exists():
        daily, coins = load_daily_from_sqlite(db_path, args.max_coins, args.min_days)
        data_source = str(db_path)
    else:
        daily, coins = load_daily_from_excel(Path(args.xlsx), args.max_coins, args.min_days)
        data_source = str(args.xlsx)

    original, seq_windows, y, meta = make_windows(
        daily,
        window_size=args.window_size,
        stride=args.stride,
        max_windows_per_coin=args.max_windows_per_coin,
    )
    if len(y) < 100:
        raise ValueError("Too few windows for model training; lower min_days or window_size.")

    tda = compute_tda_features(
        seq_windows,
        takens_dimension=args.takens_dimension,
        time_delay=args.time_delay,
        n_layers=args.landscape_layers,
        n_bins=args.landscape_bins,
    )
    full = np.hstack([original, tda])
    feature_sets = {"Original": original, "TDA": tda, "Original+TDA": full}

    results, predictions, train_idx, test_idx = run_models(feature_sets, seq_windows, y, meta, args)
    predictions = predictions.merge(meta.reset_index().rename(columns={"index": "row_index"}), on="row_index", how="left")

    coin_summary = (
        meta.groupby("coin")
        .agg(
            windows=("coin", "size"),
            start=("window_start", "min"),
            end=("window_end", "max"),
            positive_rate=("target_return", lambda s: float((s > 0).mean())),
        )
        .reset_index()
    )

    results.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(output_dir / "xgboost_predictions.csv", index=False, encoding="utf-8-sig")
    meta.to_csv(output_dir / "window_metadata.csv", index=False, encoding="utf-8-sig")
    write_plots(results, tda, y, predictions, output_dir)
    save_excel_summary(results, coin_summary, output_dir)

    run_info = {
        "data_source": data_source,
        "coins": coins,
        "n_windows": int(len(y)),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "window_size": args.window_size,
        "stride": args.stride,
        "takens_dimension": args.takens_dimension,
        "time_delay": args.time_delay,
        "landscape_layers": args.landscape_layers,
        "landscape_bins": args.landscape_bins,
        "outputs": [p.name for p in sorted(output_dir.iterdir())],
    }
    (output_dir / "run_info.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(run_info, ensure_ascii=False, indent=2))
    print(results.sort_values(["f1", "accuracy"], ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
