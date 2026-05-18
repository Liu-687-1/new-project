# Recleaning Status

## Why the cleaning was redone

The earlier cleaning pipeline mixed two different steps:

1. Data cleaning.
2. Modeling sample filtering.

It applied a market-cap threshold at the row level before modeling. That is not appropriate for a time-series project because deleting individual dates can break return construction, sliding windows and Takens embeddings.

New rule:

> Do not remove individual dates because one day's price, volume or market cap is undesirable. Either keep the whole coin series for modeling or exclude the whole coin from modeling.

## New cleaning script

Implemented:

`scripts/reclean_crypto_for_tda.py`

Output database:

`D:\codex_crypto_cleaning\crypto_tda_recleaned.sqlite`

Audit report:

`D:\codex_crypto_cleaning\crypto_tda_recleaned.audit.md`

## New database tables

| Table | Purpose |
|---|---|
| `raw_normalized` | All normalized raw rows from CoinGecko and CoinMarketCap, without market-cap thresholding |
| `source_summary` | Source-file level audit |
| `source_daily` | One row per `name-date-source_type`, still before cross-source source selection |
| `daily_panel` | One selected row per `name-date`, preserving the selected source's full date-level record |
| `coin_quality` | Whole-coin diagnostics and eligibility flags |
| `modeling_daily_panel` | All dates for whole coins that pass modeling eligibility |
| `cleaning_audit` | Cleaning principles and decisions |

## Key cleaning principles

- No row-level market-cap threshold during cleaning.
- No deletion of individual dates based on that day's price, volume or market cap.
- No filling selected rows with market cap or volume from another source after source selection.
- Source selection is done at `name-date` level, but modeling eligibility is done at whole-coin level.
- If a coin fails validity, history, coverage or liquidity rules, the whole coin is excluded from `modeling_daily_panel`.
- The old `filtered` table should not be used for new experiments.

## Recleaned data audit

| Metric | Value |
|---|---:|
| Raw normalized rows | 7,038,735 |
| Source-daily rows | 5,896,871 |
| Daily panel rows | 4,986,944 |
| Daily panel coins | 7,196 |
| Modeling rows | 1,018,352 |
| Modeling coins | 602 |
| Date range | 2014-01-01 to 2022-12-31 |

Eligible modeling coins satisfy:

- at least 1,095 observed days;
- coverage at least 0.95;
- average market cap at least 10,000,000;
- no invalid selected close values;
- no invalid selected volume values;
- no invalid selected market-cap values.

## Recleaned full H0 + XGBoost MVE

Command:

```powershell
python scripts\mve_tda_volatility.py --database_path D:\codex_crypto_cleaning\crypto_tda_recleaned.sqlite --panel_table modeling_daily_panel --output_dir outputs\recleaned_full_xgb_h0 --max_coins none --stride 5 --lookback 90 --horizon 7 --tda_mode h0_mst --model xgboost
```

Scope:

| Metric | Value |
|---|---:|
| Included coins | 602 |
| Panel rows | 1,018,352 |
| Feature windows | 192,234 |
| Statistical features | 37 |
| H0-TDA features | 8 |

Single-split result:

| Model | Feature set | RMSE | MAE | R2 | Pearson |
|---|---|---:|---:|---:|---:|
| Coin median train RV | naive | 0.315494 | 0.112750 | -0.003979 | 0.104077 |
| XGBoost | stat | 0.285592 | 0.098343 | 0.177314 | 0.436324 |
| XGBoost | tda | 0.292475 | 0.105235 | 0.137180 | 0.375795 |
| XGBoost | stat + tda | 0.284857 | 0.097881 | 0.181545 | 0.438533 |

Interpretation:

The single split shows a very small improvement from adding H0-TDA to statistical features, but the effect is too small to treat as paper-level evidence.

## Recleaned rolling-origin H0 + XGBoost result

Command:

```powershell
python scripts\rolling_origin_eval.py --input_features outputs\recleaned_full_xgb_h0\features_mve.csv --output_dir outputs\recleaned_rolling_h0_xgb --model xgboost --fold_starts 0.50,0.60,0.70 --val_fraction 0.10 --test_fraction 0.10
```

Fold-level RMSE:

| Fold | stat | tda | stat + tda | stat + tda minus stat |
|---:|---:|---:|---:|---:|
| 1 | 0.255836 | 0.276136 | 0.256981 | +0.001145 |
| 2 | 0.265434 | 0.271308 | 0.265917 | +0.000483 |
| 3 | 0.355553 | 0.360193 | 0.355337 | -0.000216 |

Coin-level rolling summary:

| Fold | Coins | Share improved by TDA | Median RMSE delta | Mean RMSE delta |
|---:|---:|---:|---:|---:|
| 1 | 602 | 0.470 | +0.000058 | +0.000616 |
| 2 | 602 | 0.525 | -0.000081 | +0.000071 |
| 3 | 602 | 0.478 | +0.000060 | +0.000036 |

Interpretation:

Traditional statistical features are useful. H0-TDA alone is weaker than statistical features. Adding H0-TDA does not produce robust aggregate improvement across rolling-origin folds. Current evidence supports, at most, a weak and conditional TDA effect.

## Current research implication

The paper should not claim:

> TDA improves cryptocurrency forecasting.

The defensible current claim is closer to:

> Under a whole-coin, continuity-preserving cleaning protocol, H0 topological summaries provide little robust aggregate improvement beyond conventional rolling statistical features for daily cryptocurrency volatility forecasting, although coin-level effects are heterogeneous.

## Next methodological step

If continuing the TDA line, the next experiment should test whether H1 persistence landscapes help in specific regimes or subgroups rather than assuming a global gain.

Recommended next analyses:

- high-volatility versus calm-period subgroup;
- liquid versus less-liquid assets;
- stablecoin and pegged-asset exclusion;
- H1 landscape rolling-origin on a controlled sample;
- feature importance and failure-case audit.

