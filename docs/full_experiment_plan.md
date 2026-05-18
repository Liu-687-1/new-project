# Full Experiment Plan

## 1. Study design

The full paper should be a controlled empirical study, not a model showcase.

Core contribution:

> Evaluate whether topological features of local return trajectories provide incremental predictive information beyond conventional statistical features in cryptocurrency time-series forecasting.

## 2. Data construction

### Source panel

Start from `filtered`, then derive a unique daily panel:

1. Remove invalid values: non-positive `price` or `close`, negative `volume`, negative `market_cap`.
2. Deduplicate `name-date`, preferring CoinMarketCap over CoinGecko.
3. Preserve source fields for audit.
4. Compute log returns per coin.
5. Exclude or separately analyze stablecoins, wrapped assets and anomalous pegged assets.

### Candidate sample definitions

Main sample:

- Coins with at least 1,095 observed days.
- Date coverage at least 0.95.
- Average market cap at least 10 million USD.

Current audit suggests about 465 coins under this sample.

Robustness samples:

- Broad sample: `n >= 1095`, coverage `>= 0.95`, no market-cap threshold.
- Liquid sample: average market cap at least 100 million USD.
- Long-history sample: at least 1,825 observed days and coverage at least 0.95.

## 3. Prediction tasks

### Task A: Volatility forecasting

Primary task.

Targets:

- Next-day absolute log return.
- Next-7-day realized volatility.
- Next-14-day realized volatility as robustness.

Metrics:

- MAE, RMSE.
- Spearman correlation.
- QLIKE if modeling variance directly.
- Top-decile risk-event precision and recall.

### Task B: Directional forecasting

Secondary task.

Targets:

- Next-day direction.
- Next-7-day cumulative direction.
- Three-class direction with a neutral band.

Metrics:

- Balanced accuracy.
- AUC.
- F1 for positive and negative moves.
- Calibration curves if probabilities are reported.

### Task C: Structure-change or stress-regime detection

Exploratory task.

Targets:

- High-volatility regime by rolling realized-volatility quantile.
- Large drawdown or jump event.
- Change-point proximity, defined using only past-safe labeling rules where possible.

Metrics:

- AUC and average precision.
- Event precision at top-k risk scores.
- Lead-time analysis for event detection.

## 4. Feature families

### Conventional features

- Return lags.
- Rolling mean, standard deviation, skewness and kurtosis.
- Rolling absolute return and realized volatility.
- Rolling drawdown.
- Volume level and change.
- Market-cap level and change.
- Optional cross-sectional market features such as Bitcoin return or market-wide volatility, computed without leakage.

### TDA features

Pipeline:

1. Per-coin trailing return window.
2. Takens embedding.
3. Persistent homology, at least H0 and H1.
4. Vectorization by persistence landscape or persistence image.
5. Optional summary features: number of bars, total persistence, max persistence, entropy.

Parameter grid:

| Parameter | Candidate values |
|---|---|
| Window length | 30, 60, 90, 180 |
| Embedding dimension | 2, 3, 4 |
| Delay | 1, 2, 3 or selected from training autocorrelation / mutual information |
| Homology | H0, H1, H0+H1 |
| Vectorization | Landscape, image, summary statistics |

All parameter selection must happen inside training or validation folds.

## 5. Models

### Tabular models

Required:

- Linear or elastic-net baseline.
- Random forest or gradient boosting baseline.
- XGBoost or LightGBM, if available.

### Sequence models

Optional but useful for the full paper:

- LSTM on raw return and auxiliary sequences.
- Transformer or temporal convolutional network.

Important:

Deep models should not be presented as the core contribution unless there is enough evidence and careful tuning. They can serve as strong baselines or as a test of whether learned sequence representations subsume TDA.

### Model variants

For each main model:

- No TDA: conventional features only.
- TDA only.
- Conventional plus TDA.
- Optional: raw sequence plus TDA for sequence models.

## 6. Evaluation protocol

Use rolling-origin or expanding-window evaluation.

Recommended:

- Multiple chronological folds.
- Train, validation and test segments within each fold.
- Same folds for all models and all feature sets.

Rules:

- No random split.
- No global scaler fitting.
- No global feature selection.
- No tuning on the test period.
- No combining different coins into one chronological sequence.
- If pooling across coins, maintain coin identity and temporal order.

Statistical comparison:

- Paired fold-level metric deltas.
- Coin-level bootstrap confidence intervals.
- Diebold-Mariano tests for forecast-error comparison where assumptions are reasonable.
- Multiple-comparison correction or clear exploratory labeling for large grids.

## 7. Required experiments

1. Data audit and panel construction.
2. Main volatility forecasting result.
3. TDA incremental ablation against conventional features.
4. Sensitivity to TDA window length and embedding dimension.
5. Subgroup analysis by market cap, history length and volatility regime.
6. Robustness to alternative samples and horizons.
7. Leakage checks and duplicate-source checks.

## 8. Optional experiments

1. Directional forecasting.
2. Regime-change detection.
3. LSTM and Transformer comparison.
4. Alternative TDA vectorizations.
5. Transaction-cost-aware trading backtest.
6. Cross-market features, such as Bitcoin return or market index volatility.

## 9. Expected paper structure

1. Introduction

   Crypto markets are noisy, heavy-tailed and regime-dependent. Existing predictive features often summarize local moments and lagged behavior, but may miss geometric structure in local trajectories.

2. Data and panel construction

   Explain sources, cleaning, duplicate resolution and eligibility filters.

3. Topological feature extraction

   Define Takens embedding, persistent homology and vectorization as a feature-engineering pipeline.

4. Experimental design

   Define targets, baselines, models, temporal splits and leakage controls.

5. Main results

   Show whether TDA adds value beyond conventional features.

6. Diagnostics

   Show where TDA helps, where it fails, and sensitivity to parameters.

7. Discussion

   Interpret TDA as an incremental structural descriptor, not as proof of price predictability.

## 10. Stop conditions

If TDA fails to improve the main volatility task under temporal validation, the full paper should not be forced into a positive story.

Possible honest reframing:

> Topological descriptors provide limited incremental value beyond conventional volatility features for daily cryptocurrency forecasting, but reveal where local trajectory geometry changes during stress regimes.

