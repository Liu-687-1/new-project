# Minimum Viable Experiment

## Purpose

The minimum viable experiment is not the final paper. It is a fast, leakage-controlled test of whether the research logic is worth scaling.

It should answer:

> Do TDA features add measurable out-of-sample signal beyond standard rolling time-series features on a sufficiently large and clean crypto panel?

## 1. Data panel

Source:

`filtered` table from `D:\codex_crypto_cleaning\crypto_cleaning.sqlite`

Derived panel:

1. Keep records with `price > 0`, `close > 0`, `volume >= 0`, `market_cap >= 0`.
2. Deduplicate by `name-date`.
3. Prefer CoinMarketCap over CoinGecko when both exist.
4. Sort by `name, date`.
5. Compute log return per coin only, never across coins.

Minimum sample:

- Use all coins satisfying at least 1,095 observed days and date coverage at least 0.95.
- Current audit suggests about 560 coins and 931,596 daily rows before target/window trimming.

Optional quick test:

- Use the top 30 to 50 coins by average market cap only to debug code.
- Label every result from this subset as "quick test", not as evidence.

## 2. Primary task

Primary target:

Next-7-day realized volatility:

`RV7_t = sqrt(sum(r_{t+1}, ..., r_{t+7})^2)`

Alternative if simpler:

Next-day absolute return:

`ABS1_t = |r_{t+1}|`

Recommended first metric:

- RMSE and MAE for regression.
- Spearman correlation between predicted and realized volatility.
- Top-decile volatility event precision if converting to a risk-alert task.

## 3. Features

### Baseline statistical features

For each coin and date:

- Lagged returns: `r_t`, `r_{t-1}`, ..., selected short lags.
- Rolling mean returns: 7, 14, 30 days.
- Rolling volatility: 7, 14, 30, 60 days.
- Rolling absolute return mean.
- Rolling min/max drawdown within window.
- Log volume and rolling volume change.
- Log market cap and market-cap change.

All rolling features must use information available up to date `t`.

### TDA features

For each coin-date:

1. Take a trailing return window ending at `t`.
2. Construct Takens embedding from returns inside that window.
3. Compute persistent homology.
4. Vectorize using persistence landscape or persistence image.
5. Join the vectorized TDA feature to the same prediction row.

Initial hyperparameters:

- Window length: 60 or 90 days.
- Embedding dimension: 3.
- Delay: 1 or selected inside training only.
- Homology dimensions: H0 and H1.
- Vectorization: persistence landscape with fixed resolution.

## 4. Models

Minimum models:

1. Historical-volatility baseline.
2. XGBoost or another gradient-boosted tree on baseline features.
3. XGBoost on baseline plus TDA features.

Do not start with LSTM and Transformer in the minimum experiment. They add implementation and tuning complexity before the main question is tested.

## 5. Splitting protocol

Use temporal splits only.

Example:

- Train: earliest 60%
- Validation: next 20%
- Test: final 20%

Better:

- Rolling-origin evaluation with multiple folds.

Rules:

- Fit scalers only on training data in each fold.
- Fit TDA vector normalization only on training data in each fold.
- Do not let future returns enter targets or features.
- If overlapping labels are used, consider an embargo between train and validation/test.

## 6. Ablation

Minimum ablation table:

| Model | Statistical features | TDA features | Purpose |
|---|---|---|---|
| Naive volatility | No | No | Simple benchmark |
| XGBoost-stat | Yes | No | Main baseline |
| XGBoost-stat+TDA | Yes | Yes | Incremental TDA test |

The key number is the delta between XGBoost-stat and XGBoost-stat+TDA on the same temporal test sets.

## 7. Minimum success criteria

The project is worth scaling if:

- TDA improves volatility metrics consistently across several temporal folds or coin groups;
- improvement remains after baseline volatility features are included;
- gains are not limited to one or two coins;
- feature-importance or subgroup analysis suggests a plausible mechanism.

The project should be reframed if:

- TDA does not beat strong rolling-volatility features;
- gains appear only under random splitting;
- gains disappear after duplicate removal or source correction;
- TDA works only for illiquid coins with suspicious data quality.

## 8. Immediate deliverables after MVE

1. A reproducible derived panel script.
2. A feature-generation script with explicit train-only fitting.
3. One results table for volatility forecasting.
4. One diagnostic plot showing per-coin or per-fold TDA deltas.
5. A short negative-result note if TDA does not help.

