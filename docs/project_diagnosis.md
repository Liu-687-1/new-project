# Project Diagnosis

## 1. Nature-skills availability

Checked local Codex skills under `C:\Users\刘嘉豪\.codex\skills`.

Available:

- `nature-writing`
- `nature-polishing`
- `nature-figure`
- `nature-citation`
- `nature-reader`

Working interpretation for this project:

- Use `nature-writing` to define the paper argument before drafting text.
- Use `nature-figure` to make each figure defend a specific claim before plotting.
- Use `nature-citation` to split manuscript claims into verifiable literature-search tasks.
- Use `nature-reader` to read method papers in a source-grounded way and extract reusable design decisions.
- Use `nature-polishing` later, after the argument and results exist, not as a way to hide weak evidence.

## 2. Database source

Database:

`D:\codex_crypto_cleaning\crypto_cleaning.sqlite`

SQLite tables:

| Table | Rows | Main role |
|---|---:|---|
| `filtered` | 3,102,730 | Best starting point, but not directly model-ready because of duplicate `name-date` records |
| `filtered_raw` | 3,171,633 | Less filtered version, useful for audit trail |
| `zero_raw` | 2,220,327 | Records with zero market cap, useful for cleaning audit but not recommended for modeling |
| `source_summary` | 14 | Source-file level cleaning summary |

Recommended modeling source:

Use `filtered` as the source table, then create a derived modeling panel with exactly one row per `name-date`.

Do not model directly on `filtered`.

## 3. Schema audit

`filtered` columns:

| Column | Type | Modeling use |
|---|---|---|
| `name` | TEXT | Coin identifier |
| `date` | TEXT | Daily timestamp, ISO-like date string |
| `price` | REAL | Price, appears equal or close to close price for many records |
| `open` | REAL | Available for CoinMarketCap rows, missing for CoinGecko rows |
| `high` | REAL | Available for CoinMarketCap rows, missing for CoinGecko rows |
| `low` | REAL | Available for CoinMarketCap rows, missing for CoinGecko rows |
| `close` | REAL | Main price field for returns |
| `volume` | REAL | Trading activity feature |
| `market_cap` | REAL | Size, liquidity and filtering feature |
| `source_type` | TEXT | Data-source routing |
| `source_file` | TEXT | Audit trail |

## 4. Data coverage

Overall `filtered` table:

| Metric | Value |
|---|---:|
| Rows | 3,102,730 |
| Distinct coins | 4,064 |
| Date range | 2014-01-01 to 2022-12-31 |
| Distinct dates | 3,287 |
| Null `price` | 0 |
| Null `close` | 0 |
| Null `volume` | 0 |
| Null `market_cap` | 0 |
| Null `open/high/low` | 1,475,215 each |
| Non-positive `price` or `close` | 159 |
| Negative `volume` | 4 |

Source coverage:

| Source | Rows | Coins | Date range | OHLC completeness |
|---|---:|---:|---|---|
| CoinMarketCap ZIP CSV | 1,627,515 | 2,300 | 2014-01-01 to 2022-12-31 | Complete OHLC |
| CoinGecko CSV | 1,475,215 | 2,869 | 2014-04-01 to 2021-12-31 | Missing open/high/low |

## 5. Duplicate audit

`filtered` contains many duplicate `name-date` keys:

| Duplicate type | Duplicate keys | Duplicate rows |
|---|---:|---:|
| One source only | 107,628 | 215,482 |
| Two sources | 498,249 | 1,079,269 |

Within-source duplicate keys:

| Source | Duplicate keys | Duplicate rows |
|---|---:|---:|
| CoinGecko CSV | 189,868 | 380,492 |
| CoinMarketCap ZIP CSV | 1 | 2 |

Implication:

The table is not a clean daily panel yet. Any model that uses `filtered` directly would overweight duplicated days and could create artificial patterns.

Recommended derived panel:

1. Remove invalid records where `price <= 0`, `close <= 0`, `volume < 0`, or `market_cap < 0`.
2. For duplicated `name-date`, prefer CoinMarketCap because it has OHLC and fewer within-source duplicates.
3. Use CoinGecko only when CoinMarketCap is unavailable for that `name-date`.
4. Keep `source_type` and `source_file` as audit fields.

After invalid removal and source-priority deduplication:

| Metric | Value |
|---|---:|
| Rows | 2,413,806 |
| Coins | 4,064 |
| Date range | 2014-01-01 to 2022-12-31 |
| Rows missing OHLC | 786,449 |

## 6. Modeling viability

Viable coin counts under a source-priority unique daily panel:

| Minimum observed days | Coverage >= 0.95 | Rows |
|---:|---:|---:|
| 365 | 1,462 coins | 1,509,019 |
| 730 | 846 coins | 1,180,053 |
| 1,095 | 560 coins | 931,596 |
| 1,460 | 361 coins | 673,839 |
| 1,825 | 159 coins | 340,806 |

Market-cap filtered examples for `n >= 1095` and coverage `>= 0.95`:

| Average market cap threshold | Coins | Rows |
|---:|---:|---:|
| 0 | 560 | 931,596 |
| 10,000,000 | 465 | 790,336 |
| 100,000,000 | 150 | 272,667 |
| 1,000,000,000 | 34 | 67,879 |

This is enough for a serious multi-asset daily time-series study, provided the experiment is designed as a temporal evaluation and not as random cross-sectional shuffling.

## 7. Return distribution sanity check

Using the source-priority panel with `n >= 1095` and coverage `>= 0.95`:

| Statistic | Log-return value |
|---|---:|
| Number of returns | 931,036 |
| Mean | -0.00062 |
| Standard deviation | 0.11812 |
| 0.1% quantile | -0.64452 |
| 1% quantile | -0.24292 |
| 5% quantile | -0.12383 |
| Median | -0.00130 |
| 95% quantile | 0.12530 |
| 99% quantile | 0.27580 |
| 99.9% quantile | 0.73108 |

Implication:

Daily crypto returns are heavy-tailed and asymmetric enough that raw next-day return regression is likely noisy. Directional prediction, volatility forecasting, or regime/structure-change detection may be more defensible than exact price-return prediction.

## 8. Suitability for TDA plus ML

The data is suitable for TDA plus ML if the project is framed carefully:

- Good: daily returns by coin, per-coin sliding windows, Takens embedding within each coin, persistent homology from local dynamics, temporal train-validation-test split.
- Risky: mixing coins into one time series, random splitting, fitting scalers on all dates, interpreting weak prediction deltas as proof of market predictability.
- Best current framing: test whether TDA features add out-of-sample information beyond conventional lagged return, volatility, volume and market-cap features.

Recommended first target:

Predict next-horizon volatility or next-horizon absolute return, with directional classification as a secondary task.

Reason:

Topological features from embedded return trajectories are more naturally connected to local shape, recurrence, instability and regime geometry than to the sign of one noisy next-day return.

## 9. Main project risks

1. Leakage risk

   Sliding windows, scalers, feature selection and hyperparameter tuning must be nested inside temporal splits.

2. Duplicate and source-mixing risk

   The current database requires a reproducible derived panel before modeling.

3. Survivorship and liquidity bias

   Filtering by long history and market cap improves data quality but changes the research population.

4. Multiple testing risk

   Many coins, horizons, windows, embeddings and models can produce accidental gains.

5. TDA interpretation risk

   If TDA improves XGBoost slightly but not deep models, the paper should not claim universal superiority.

6. Deep-learning sample-size risk

   LSTM and Transformer may be weak or unstable on short per-coin daily series unless trained in a pooled but properly panel-aware way.

7. Stablecoin and anomalous asset risk

   Stablecoins, wrapped assets and de-pegging events may behave differently from speculative assets. They may need separate analysis or exclusion.

