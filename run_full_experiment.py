from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))

from experiment_utils import ExperimentConfig, audit_database, now, parse_bool, parse_max_coins, update_run_info

MAX_COINS = None


def load_script(name: str):
    path = Path(__file__).resolve().parent / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def write_limited_coin_debug_report(output_dir: Path):
    keywords = [
        "[:8]", "head(8)", "limit 8", "LIMIT 8", "selected_coins", "coin_list", "coins = [",
        "sample", "max_coins", "n_coins", "demo", "quick", "debug", "test_mode", "subset",
    ]
    rows = []
    for path in Path(".").rglob("*"):
        if not path.is_file():
            continue
        if any(part in {".git", ".venv", "__pycache__", "outputs"} for part in path.parts):
            continue
        if path.suffix.lower() not in {".py", ".md", ".txt", ".tex"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:
            continue
        for i, line in enumerate(text, 1):
            for kw in keywords:
                if kw in line:
                    rows.append({"file": str(path), "line": i, "keyword": kw, "text": line.strip()})
    df = pd.DataFrame(rows)
    md = ["# Limited Coin Debug Report", ""]
    md.append("The previous demo restriction was caused by a default `max_coins=8` setting in `crypto_tda_experiment.py`.")
    md.append("The full pipeline now defines `MAX_COINS = None` and `ExperimentConfig.max_coins=None` by default.")
    md.append("Any coin limit is only available as an explicit command-line option.")
    md.append("")
    if df.empty:
        md.append("No matching limit keywords found.")
    else:
        md.append(df.to_markdown(index=False))
    (output_dir / "limited_coin_debug_report.md").write_text("\n".join(md), encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--database_path", default=str(ExperimentConfig.database_path))
    p.add_argument("--output_dir", default="outputs")
    p.add_argument("--include_stablecoins", default="true")
    p.add_argument("--max_coins", default="none")
    p.add_argument("--run_xgboost", default="true")
    p.add_argument("--run_lstm", default="true")
    p.add_argument("--run_transformer", default="true")
    p.add_argument("--run_random_controls", default="true")
    p.add_argument("--run_homology_ablation", default="true")
    p.add_argument("--run_robustness_grid", default="true")
    p.add_argument("--n_jobs", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=256)
    return p.parse_args()


def main():
    args = parse_args()
    config = ExperimentConfig(
        database_path=args.database_path,
        output_dir=args.output_dir,
        max_coins=parse_max_coins(args.max_coins),
        include_stablecoins=parse_bool(args.include_stablecoins),
        run_xgboost=parse_bool(args.run_xgboost),
        run_lstm=parse_bool(args.run_lstm),
        run_transformer=parse_bool(args.run_transformer),
        run_random_controls=parse_bool(args.run_random_controls),
        run_homology_ablation=parse_bool(args.run_homology_ablation),
        run_robustness_grid=parse_bool(args.run_robustness_grid),
        n_jobs=args.n_jobs,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    start = now()
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    (out / "cache" / "tda_features").mkdir(parents=True, exist_ok=True)

    audit = load_script("00_audit_database.py").run(config)
    write_limited_coin_debug_report(out)
    features_info = load_script("01_build_full_features.py").run(config)
    load_script("02_train_full_models.py").run(config)
    if config.run_random_controls:
        load_script("03_random_controls.py").run(config)
    if config.run_homology_ablation:
        load_script("04_homology_ablation.py").run(config)
    if config.run_robustness_grid:
        load_script("05_robustness_grid.py").run(config)
    load_script("06_make_figures.py").run(config)

    coverage = pd.read_csv(out / "coin_coverage_full.csv")
    labels = np.load(out / "labels_full.npy")
    train_idx = np.load(out / "train_idx_full.npy")
    val_idx = np.load(out / "val_idx_full.npy")
    test_idx = np.load(out / "test_idx_full.npy")
    failed = pd.read_csv(out / "tda_failed_coins.csv") if (out / "tda_failed_coins.csv").exists() else pd.DataFrame()
    created = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
    run_info = {
        "database_path": config.database_path,
        "selected_table": audit["selected_table"],
        "total_raw_rows": audit["total_rows"],
        "total_valid_rows": int(coverage["valid_rows"].sum()),
        "total_unique_coins_raw": audit["total_unique_coins"],
        "total_unique_coins_after_filter": int(coverage["included"].sum()),
        "total_excluded_coins": int((~coverage["included"]).sum()),
        "include_stablecoins": config.include_stablecoins,
        "min_market_cap": config.min_market_cap,
        "min_windows_per_coin": config.min_windows_per_coin,
        "total_windows": int(len(labels)),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "train_ratio": config.train_ratio,
        "val_ratio": config.val_ratio,
        "test_ratio": config.test_ratio,
        "embargo_gap": config.embargo,
        "window_size": config.window_size,
        "stride": config.stride,
        "takens_dimension": config.takens_dimension,
        "time_delay": config.time_delay,
        "homology_dimensions": list(config.homology_dimensions),
        "landscape_layers": config.landscape_layers,
        "landscape_bins": config.landscape_bins,
        "scaler_type": config.scaler_type,
        "run_xgboost": config.run_xgboost,
        "run_lstm": config.run_lstm,
        "run_transformer": config.run_transformer,
        "random_seed": config.random_seed,
        "created_outputs": created,
        "failed_coins": int(len(failed)),
        "runtime_seconds": float(now() - start),
    }
    (out / "run_info_full.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    load_script("07_write_interpretation.py").run(config)
    print(json.dumps(run_info, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
