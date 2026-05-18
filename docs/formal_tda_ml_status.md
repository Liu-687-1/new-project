# Formal TDA + ML Status

## Original research design

The intended design is:

`returns -> sliding windows -> Takens embedding -> persistent homology -> persistence landscape -> ML models -> ablation against non-TDA models`

Models:

- XGBoost
- LSTM
- Transformer

Comparison:

- Pure ML without TDA
- ML with persistence landscape TDA features

## What was implemented

Implemented script:

`scripts/formal_tda_ml_experiment.py`

This script uses the new continuity-preserving cleaned database:

`D:\codex_crypto_cleaning\crypto_tda_recleaned.sqlite`

Source table:

`modeling_daily_panel`

The implemented pipeline:

1. Select whole eligible coin series.
2. Compute per-coin log returns.
3. Build sliding windows without crossing coin boundaries.
4. Construct Takens embeddings from each return window.
5. Compute persistent homology.
6. Vectorize TDA with H0 summaries plus H1 persistence landscape.
7. Train and compare:
   - XGBoost with statistical features
   - XGBoost with TDA landscape features
   - XGBoost with statistical + TDA landscape features
   - LSTM with raw return sequence
   - LSTM with raw return sequence + TDA landscape features
   - Transformer with raw return sequence
   - Transformer with raw return sequence + TDA landscape features

## Formal pilot configuration

Output:

`outputs/formal_top100_landscape`

Configuration:

| Item | Value |
|---|---:|
| Coins | 100 |
| Windows | 16,699 |
| Lookback | 90 days |
| Forecast horizon | 7 days |
| Stride | 10 |
| Statistical features | 37 |
| TDA features | 71 |
| TDA | H0 summaries + H1 persistence landscape |
| Deep learning backend | PyTorch CPU |
| Epochs | 10 |

## Formal pilot result

Target:

Future 7-day realized volatility.

| Model | Feature set | RMSE | MAE | R2 | Pearson |
|---|---|---:|---:|---:|---:|
| XGBoost | stat | 0.149530 | 0.059748 | 0.148597 | 0.398217 |
| XGBoost | tda_landscape | 0.160084 | 0.065531 | 0.024163 | 0.245969 |
| XGBoost | stat + tda_landscape | 0.147521 | 0.058106 | 0.171314 | 0.417471 |
| LSTM | sequence | 0.151941 | 0.061522 | 0.120916 | 0.352702 |
| LSTM | sequence + tda_landscape | 0.151392 | 0.058207 | 0.127255 | 0.357004 |
| Transformer | sequence | 0.154431 | 0.057700 | 0.091874 | 0.305612 |
| Transformer | sequence + tda_landscape | 0.155328 | 0.063580 | 0.081291 | 0.294482 |

Single-split interpretation:

- XGBoost improves when TDA landscape is added to statistical features.
- LSTM improves slightly when TDA landscape is added.
- Transformer becomes worse when TDA landscape is added.
- TDA landscape alone is weaker than conventional statistical features.

This supports continuing the original research direction, but not claiming a strong universal TDA effect.

## Rolling-origin XGBoost check

Output:

`outputs/formal_top100_landscape_rolling_xgb`

Fold-level RMSE:

| Fold | stat | tda | stat + tda | stat + tda minus stat |
|---:|---:|---:|---:|---:|
| 1 | 0.226357 | 0.232226 | 0.228517 | +0.002159 |
| 2 | 0.125059 | 0.120150 | 0.126075 | +0.001016 |
| 3 | 0.185584 | 0.212874 | 0.182860 | -0.002724 |

Coin-level rolling summary:

| Fold | Coins | Share improved by stat + TDA | Median RMSE delta | Mean RMSE delta |
|---:|---:|---:|---:|---:|
| 1 | 100 | 0.540 | -0.000416 | +0.001708 |
| 2 | 99 | 0.556 | -0.000305 | -0.000659 |
| 3 | 99 | 0.556 | -0.000451 | -0.001975 |

Rolling interpretation:

- The aggregate XGBoost TDA gain is not stable across folds.
- Coin-level deltas are more favorable: over half of coins improve in each fold.
- This suggests TDA landscape may have heterogeneous value rather than a global unconditional gain.

## Current status of the original research direction

The original direction is now partially implemented and empirically testable.

Completed:

- Continuity-preserving cleaning.
- Whole-coin modeling panel.
- Persistence landscape feature generation.
- XGBoost / LSTM / Transformer ablation in a 100-coin formal pilot.
- Rolling-origin check for XGBoost on the same pilot.

Not yet completed:

- Full 602-coin persistence landscape experiment.
- Rolling-origin LSTM and Transformer evaluation.
- Hyperparameter tuning for embedding, landscape resolution and model settings.
- Regime and subgroup analysis.
- Directional prediction and structure-change tasks.

## Current scientific conclusion

The safe conclusion is:

> Persistence landscape features can provide small incremental gains for XGBoost and LSTM in a formal 100-coin pilot, but the effect is not uniformly stable under rolling-origin validation. TDA appears more likely to be conditionally useful for subsets of assets or market regimes than universally beneficial.

This is aligned with a rigorous paper direction:

> Evaluate when, where and for which model classes TDA features add information beyond conventional time-series features.

## Recommended next experiment

Run a full 602-coin XGBoost landscape experiment with stride 10 first.

If the effect remains weak but coin-level deltas are consistently positive in subgroups, then run:

- subgroup analysis by volatility regime;
- subgroup analysis by market-cap/liquidity;
- stablecoin and pegged-asset exclusion;
- rolling-origin LSTM and Transformer on selected representative subsets.

