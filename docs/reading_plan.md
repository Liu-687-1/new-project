# Reading Plan

This plan follows the `nature-reader` idea: read papers as source-grounded method artifacts, not as loose summaries.

## 1. Reading order

### Stage 1: Problem and market behavior

Goal:

Understand which forecasting tasks are defensible for crypto data.

Read:

- Cryptocurrency return stylized facts.
- Crypto volatility clustering and heavy-tail studies.
- Market efficiency and predictability studies.

Extract from each paper:

- Data frequency and time range.
- Assets included and filtering rules.
- Target variable.
- Main empirical finding.
- Limitations.
- Whether the paper supports volatility, direction or regime prediction.

How it affects this project:

This stage decides whether the primary task should be volatility, direction or regime detection.

### Stage 2: Financial forecasting evaluation

Goal:

Prevent leakage and weak validation.

Read:

- Walk-forward validation in financial forecasting.
- Purged or embargoed cross-validation.
- Leakage in time-series machine learning.
- Forecast comparison tests.

Extract:

- Split design.
- How overlapping labels are handled.
- How scalers and feature selection are fit.
- Statistical comparison method.
- Common reviewer objections.

How it affects this project:

This stage defines the evaluation protocol before model tuning begins.

### Stage 3: TDA foundations for time series

Goal:

Understand when Takens embedding and persistent homology are appropriate.

Read:

- Takens/delay embedding foundations.
- Persistent homology introductions focused on time series.
- Persistence landscapes and persistence images.
- Stability and vectorization papers.

Extract:

- Required assumptions.
- Embedding dimension and delay choices.
- Window-length logic.
- Which homology dimensions are used and why.
- How persistence features enter ML models.

How it affects this project:

This stage sets the TDA hyperparameter grid and prevents arbitrary choices.

### Stage 4: TDA in finance or crypto

Goal:

Position novelty and avoid reinventing existing work.

Read:

- TDA for financial market crashes or regimes.
- Persistent homology for stock or index time series.
- Any TDA plus cryptocurrency papers.

Extract:

- Asset universe.
- Point-cloud construction.
- TDA features.
- Prediction or detection task.
- Baselines.
- Whether the paper shows incremental value beyond conventional features.

How it affects this project:

This stage decides the exact novelty claim.

### Stage 5: ML and deep learning for crypto forecasting

Goal:

Choose fair baselines.

Read:

- XGBoost or tree-based crypto forecasting papers.
- LSTM crypto forecasting papers.
- Transformer or attention-based time-series forecasting papers.
- Crypto volatility forecasting papers.

Extract:

- Input features.
- Target.
- Split design.
- Metric.
- Whether transaction costs are considered.
- Whether claims are overstrong.

How it affects this project:

This stage decides which baselines are necessary and which are optional.

## 2. Reader template for each paper

For each important paper, create a local reading note with:

```text
Paper:
DOI / URL:
Task:
Data:
Assets:
Frequency:
Target:
Features:
Model:
Evaluation split:
Leakage controls:
Main result:
Limitations:
What this paper supports:
What this paper does not support:
Implication for our design:
Key quotes or source anchors:
```

## 3. Minimum reading set before modeling is scaled

Before the full experiment, read at least:

- 2 to 3 papers on crypto stylized facts and volatility.
- 2 papers on financial forecasting validation or leakage.
- 2 foundational TDA time-series papers.
- 2 papers on persistence landscapes or images.
- 3 papers on ML/deep learning crypto forecasting.
- Any directly related TDA-finance or TDA-crypto papers found.

## 4. How reading should change the experiment

Reading should be allowed to change:

- Primary target.
- TDA window lengths.
- Embedding delay choice.
- Baseline feature set.
- Evaluation split.
- Sample filters.
- How strongly the paper claims novelty.

Reading should not be used to:

- Cherry-pick only papers that make TDA look good.
- Justify random splitting.
- Claim support from papers that study a different task.

