# MVE Implementation Status

## What was implemented

Implemented a reproducible minimum viable experiment script:

`scripts/mve_tda_volatility.py`

The script performs:

1. Source-priority daily panel construction from `filtered`.
2. Invalid-value filtering.
3. `name-date` deduplication with CoinMarketCap preferred over CoinGecko.
4. Coin eligibility filtering by history length, date coverage and average market cap.
5. Per-coin log-return construction.
6. Sliding-window feature generation without crossing coin boundaries.
7. Conventional rolling statistical features.
8. Dependency-free H0 persistent-homology summaries from Takens point clouds.
9. Chronological per-coin train, validation and test split.
10. Volatility forecasting ablation using sklearn `HistGradientBoostingRegressor`.
11. Coin-level TDA delta diagnostics.

## Why H0-only in this MVE

The current Python environment has:

- `pandas`: available
- `numpy`: available
- `scipy`: available
- `sklearn`: available
- `matplotlib`: available

Missing:

- `xgboost`
- `lightgbm`
- `ripser`
- `gudhi`
- `persim`
- `giotto-tda`
- `torch`

Update:

`xgboost`, `lightgbm`, `ripser`, `persim`, `gudhi` and `seaborn` have now been installed and import-tested successfully.

The script now supports:

- `tda_mode=h0_mst`: exact H0 persistence summaries computed from the minimum-spanning tree of each Takens point cloud.
- `tda_mode=ripser_landscape`: H0 summaries plus H1 persistence landscape features computed by `ripser` and `persim`.
- `model=hist_gradient_boosting`: sklearn histogram gradient boosting.
- `model=xgboost`: XGBoost regressor.

The H0 feature family is real persistent homology for connected-component death times, but it is still not a complete substitute for the full H0+H1 persistence landscape plan.

The full experiment should add H1 persistence landscapes or persistence images after a TDA backend is installed.

## Full eligible MVE run

Command:

```powershell
python scripts\mve_tda_volatility.py --output_dir outputs\mve_full_eligible --max_coins none --stride 5 --lookback 90 --horizon 7
```

Scope:

| Item | Value |
|---|---:|
| Included coins | 465 |
| Panel rows | 790,336 |
| Sliding-window feature rows | 149,232 |
| Conventional feature count | 37 |
| H0-TDA feature count | 8 |
| Lookback | 90 days |
| Forecast horizon | 7 days |
| Window stride | 5 |

Output folder:

`outputs/mve_full_eligible`

Key files:

- `metrics_mve.csv`
- `coin_metrics_mve.csv`
- `coin_tda_delta_mve.csv`
- `coin_tda_delta_summary.json`
- `mve_run_notes.md`
- `features_mve.csv`
- `predictions_mve.csv`
- `coin_coverage_mve.csv`

## Main MVE result

Primary target:

Next-7-day realized volatility, defined as the square root of the sum of squared future log returns.

| Model | Feature set | RMSE | MAE | R2 | Pearson |
|---|---|---:|---:|---:|---:|
| Coin median train RV | naive | 0.192935 | 0.092478 | 0.012022 | 0.156882 |
| HistGradientBoostingRegressor | stat | 0.169009 | 0.083389 | 0.241862 | 0.522740 |
| HistGradientBoostingRegressor | tda_h0 | 0.187472 | 0.091682 | 0.067173 | 0.403506 |
| HistGradientBoostingRegressor | stat + tda_h0 | 0.167690 | 0.082857 | 0.253656 | 0.528876 |

Interpretation:

- Conventional statistical features clearly improve over the naive baseline in the full eligible sample.
- H0-TDA alone is weaker than conventional statistical features.
- Adding H0-TDA to conventional features gives a small improvement over conventional features alone.
- The improvement is modest, so this should be framed as preliminary incremental signal, not proof that TDA strongly improves crypto forecasting.

## XGBoost H0 run

Command:

```powershell
python scripts\mve_tda_volatility.py --output_dir outputs\mve_full_eligible_xgb_h0 --max_coins none --stride 5 --lookback 90 --horizon 7 --tda_mode h0_mst --model xgboost
```

Scope:

| Item | Value |
|---|---:|
| Included coins | 465 |
| Panel rows | 790,336 |
| Sliding-window feature rows | 149,232 |
| Conventional feature count | 37 |
| H0-TDA feature count | 8 |

Result:

| Model | Feature set | RMSE | MAE | R2 | Pearson |
|---|---|---:|---:|---:|---:|
| Coin median train RV | naive | 0.192935 | 0.092478 | 0.012022 | 0.156882 |
| XGBoost | stat | 0.164114 | 0.082244 | 0.285148 | 0.546551 |
| XGBoost | tda_h0 | 0.182775 | 0.089896 | 0.113330 | 0.420199 |
| XGBoost | stat + tda_h0 | 0.166725 | 0.082437 | 0.262219 | 0.537413 |

Interpretation:

- XGBoost is stronger than the sklearn histogram-gradient baseline on conventional features.
- H0-TDA alone remains weaker than conventional statistical features.
- Adding H0-TDA to XGBoost conventional features worsens aggregate RMSE slightly.
- Coin-level diagnostics are mixed: 275 of 465 coins improve after adding H0-TDA, but the aggregate average effect is not positive.
- This strengthens the need for subgroup analysis and rolling-origin validation before making any TDA claim.

## Ripser + XGBoost smoke test

A small `ripser_landscape` + `xgboost` smoke test was run successfully:

```powershell
python scripts\mve_tda_volatility.py --output_dir outputs\mve_smoke_ripser_xgb --max_coins 3 --stride 60 --lookback 60 --horizon 7 --tda_mode ripser_landscape --landscape_layers 2 --landscape_bins 12 --model xgboost
```

This confirms that H1 landscape generation and XGBoost training can run in the current environment. It is only a technical smoke test, not scientific evidence.

## Coin-level diagnostic

Across 465 compared coins:

| Diagnostic | Value |
|---|---:|
| Coins with lower RMSE after adding H0-TDA | 286 |
| Share improved | 61.5% |
| Median RMSE delta | -0.000437 |
| Mean RMSE delta | -0.001070 |
| Median percent delta | -0.491% |
| Mean percent delta | -0.628% |

Interpretation:

The TDA effect is broad but small. It is not only one coin, but it is also not strong enough for a final claim without rolling-origin folds, H1 features and robustness checks.

## Quick run

A 50-coin quick run was also executed:

`outputs/mve_quick`

It was used only as a pipeline smoke test. It should not be cited as paper evidence.

## Methodological cautions

Do not claim:

- TDA proves crypto predictability.
- H0-TDA is sufficient as the full topological feature set.
- The current single chronological split is final evidence.
- The current sklearn model is equivalent to XGBoost.

Can claim for now:

- The cleaned database can support a large multi-asset daily volatility-forecasting MVE.
- A source-priority panel is necessary before modeling.
- The first all-eligible MVE shows a small incremental H0-TDA signal over conventional features.
- The result justifies a fuller experiment with H1, rolling-origin validation and stronger baselines.

## Recommended next step

Run a formal rolling-origin version of the MVE:

1. Keep the same 465-coin eligible sample.
2. Use 3 to 5 chronological folds.
3. Add fold-level confidence intervals.
4. Install or implement H1 persistence landscape/image features.
5. Compare sklearn gradient boosting with XGBoost or LightGBM if available.
