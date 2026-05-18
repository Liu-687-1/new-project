from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler, StandardScaler

from experiment_utils import ExperimentConfig


def save_bar(df, x, y, hue, path, title):
    plt.figure(figsize=(11, 6))
    sns.barplot(data=df, x=x, y=y, hue=hue)
    plt.title(title)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def run(config: ExperimentConfig):
    out = Path(config.output_dir)
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    metrics = pd.read_csv(out / "metrics_full.csv")
    by_coin = pd.read_csv(out / "metrics_by_coin_full.csv")
    y = np.load(out / "labels_full.npy")
    tda = np.load(out / "features_tda_full.npy")
    meta = pd.read_csv(out / "window_metadata_full.csv")

    save_bar(metrics, "feature_set", "f1", "model", fig / "ablation_f1_full.png", "Ablation Study: Test F1")

    long_auc = metrics.melt(
        id_vars=["model", "feature_set"], value_vars=["roc_auc", "mcc"], var_name="metric", value_name="value"
    )
    g = sns.catplot(data=long_auc, x="feature_set", y="value", hue="model", col="metric", kind="bar", height=5, aspect=1.2)
    g.set_xticklabels(rotation=20, ha="right")
    g.fig.suptitle("Ablation Study: ROC-AUC and MCC", y=1.03)
    g.savefig(fig / "ablation_auc_mcc_full.png", dpi=180)
    plt.close("all")

    top_coin = by_coin.groupby("coin_name")["n_test"].max().sort_values(ascending=False).head(30).index
    top_df = by_coin[by_coin["coin_name"].isin(top_coin)]
    plt.figure(figsize=(14, 8))
    sns.barplot(data=top_df, y="coin_name", x="f1", hue="feature_set")
    plt.title("Per-Coin Test F1: Top 30 by Test Samples")
    plt.tight_layout()
    plt.savefig(fig / "metrics_by_coin_f1_full.png", dpi=180)
    plt.close()

    plt.figure(figsize=(14, 8))
    sns.barplot(data=top_df, y="coin_name", x="roc_auc", hue="feature_set")
    plt.title("Per-Coin Test ROC-AUC: Top 30 by Test Samples")
    plt.tight_layout()
    plt.savefig(fig / "metrics_by_coin_auc_full.png", dpi=180)
    plt.close()

    for fname, target, title in [
        ("random_control_metrics_full.csv", "random_control_comparison_full.png", "Random and Shuffled TDA Controls"),
        ("homology_ablation_metrics_full.csv", "homology_ablation_full.png", "Homology-Dimension Ablation"),
    ]:
        p = out / fname
        if p.exists():
            df = pd.read_csv(p)
            save_bar(df, "feature_set", "f1", "model", fig / target, title)

    scaled = StandardScaler().fit_transform(tda)
    pca = PCA(n_components=2, random_state=config.random_seed)
    coords = pca.fit_transform(scaled)
    pca_df = meta[["coin_name", "symbol", "window_start_time", "window_end_time", "target_time", "y", "return_min", "return_max", "return_std"]].copy()
    pca_df["pc1"] = coords[:, 0]
    pca_df["pc2"] = coords[:, 1]
    pca_df["tda_norm"] = np.linalg.norm(scaled, axis=1)
    dist = np.linalg.norm(coords, axis=1)
    pca_df["pca_distance"] = dist
    pca_df.sort_values("pca_distance", ascending=False).head(30).to_csv(
        out / "tda_outlier_report_full.csv", index=False, encoding="utf-8-sig"
    )

    plt.figure(figsize=(9, 7))
    sns.scatterplot(data=pca_df, x="pc1", y="pc2", hue="y", palette="coolwarm", s=14, alpha=0.65)
    plt.title("Persistence Landscape PCA Projection")
    plt.tight_layout()
    plt.savefig(fig / "tda_pca_full.png", dpi=180)
    plt.close()

    top10 = meta["coin_name"].value_counts().head(10).index
    plt.figure(figsize=(10, 8))
    sns.scatterplot(data=pca_df[pca_df["coin_name"].isin(top10)], x="pc1", y="pc2", hue="coin_name", s=16, alpha=0.72)
    plt.title("Persistence Landscape PCA: Top 10 Coins by Samples")
    plt.tight_layout()
    plt.savefig(fig / "tda_pca_by_coin_top_full.png", dpi=180)
    plt.close()

    robust_coords = PCA(n_components=2, random_state=config.random_seed).fit_transform(RobustScaler().fit_transform(tda))
    plt.figure(figsize=(9, 7))
    plt.scatter(robust_coords[:, 0], robust_coords[:, 1], c=y, cmap="coolwarm", s=12, alpha=0.65)
    plt.title("Robust-Scaled Persistence Landscape PCA")
    plt.tight_layout()
    plt.savefig(fig / "tda_pca_cleaned_full.png", dpi=180)
    plt.close()

    pred_path = out / "predictions_full.csv"
    if pred_path.exists():
        pred = pd.read_csv(pred_path)
        best = metrics.sort_values(["f1", "roc_auc"], ascending=False).iloc[0]
        pdf = pred[(pred["model"] == best["model"]) & (pred["feature_set"] == best["feature_set"])]
        candidates = ["Bitcoin", "Ethereum"]
        others = [c for c in pdf["coin_name"].unique() if c not in candidates]
        if others:
            candidates.append(others[len(others) // 2])
        plt.figure(figsize=(13, 8))
        for i, coin in enumerate(candidates[:3], 1):
            ax = plt.subplot(3, 1, i)
            g = pdf[pdf["coin_name"] == coin].head(180)
            ax.plot(g["y"].to_numpy(), label="True", linewidth=1)
            ax.plot(g["prob_up"].to_numpy(), label="Predicted probability", linewidth=1)
            ax.set_title(f"{coin}: {best['model']} / {best['feature_set']}")
            ax.set_ylim(-0.05, 1.05)
            ax.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(fig / "prediction_trace_examples_full.png", dpi=180)
        plt.close()

        pdf = pdf.sort_values("target_time")
        rolling = (pdf["y"].eq((pdf["prob_up"] >= 0.5).astype(int))).rolling(100, min_periods=20).mean()
        plt.figure(figsize=(12, 5))
        plt.plot(rolling.to_numpy())
        plt.title("Rolling Test Accuracy")
        plt.ylabel("Rolling accuracy")
        plt.xlabel("Ordered test windows")
        plt.tight_layout()
        plt.savefig(fig / "rolling_prediction_performance_full.png", dpi=180)
        plt.close()


if __name__ == "__main__":
    run(ExperimentConfig())
