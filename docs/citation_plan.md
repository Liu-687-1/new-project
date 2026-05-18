# Citation Plan

This is a claim-to-literature plan. It does not invent references. Each claim should later be verified using structured search and source-grounded reading.

## 1. Claims that require literature support

### Claim family A: Cryptocurrency markets are noisy, heavy-tailed and regime-dependent

Why needed:

This motivates why naive price prediction is difficult and why volatility or regime tasks may be more appropriate.

Search directions:

- `cryptocurrency returns heavy tails volatility clustering`
- `Bitcoin return volatility clustering stylized facts`
- `cryptocurrency market regime change volatility`
- `crypto assets market efficiency predictability`

Preferred evidence:

- Empirical finance papers on stylized facts of cryptocurrency returns.
- Survey papers only for background, not for precise quantitative claims.

### Claim family B: Traditional time-series and machine-learning features are widely used for crypto forecasting

Why needed:

This establishes the baseline landscape.

Search directions:

- `cryptocurrency price prediction machine learning survey`
- `Bitcoin volatility forecasting machine learning`
- `cryptocurrency return prediction XGBoost LSTM Transformer`
- `deep learning cryptocurrency time series forecasting`

Preferred evidence:

- Recent reviews for overview.
- Original empirical studies for specific model comparisons.

### Claim family C: Takens embedding reconstructs state-space structure from scalar time series

Why needed:

This justifies turning return windows into point clouds.

Search directions:

- `Takens embedding theorem time series reconstruction`
- `delay embedding nonlinear time series analysis`
- `time series point cloud persistent homology Takens embedding`

Preferred evidence:

- Foundational nonlinear dynamics references.
- Modern TDA time-series papers that apply delay embeddings.

### Claim family D: Persistent homology and persistence landscapes provide stable vectorized summaries of topological structure

Why needed:

This justifies persistence diagrams and landscape features as machine-learning inputs.

Search directions:

- `persistent homology persistence landscape machine learning`
- `persistence images topological data analysis machine learning`
- `stability persistence landscapes`
- `topological data analysis time series classification`

Preferred evidence:

- Foundational TDA and persistence landscape/image papers.
- Applied time-series TDA studies.

### Claim family E: TDA has been used for financial time series, market regimes or cryptocurrency analysis

Why needed:

This positions the contribution and avoids presenting TDA in finance as completely new if it is not.

Search directions:

- `topological data analysis financial time series`
- `persistent homology financial markets`
- `TDA cryptocurrency time series`
- `persistent homology Bitcoin market`
- `topological features volatility forecasting`

Preferred evidence:

- Direct finance or crypto TDA papers.
- If crypto-specific work is sparse, use financial-market TDA papers plus crypto forecasting literature separately.

### Claim family F: Proper temporal validation is necessary for financial prediction

Why needed:

This supports the no-random-split rule and leakage controls.

Search directions:

- `financial machine learning time series cross validation leakage`
- `purged cross validation financial time series`
- `walk forward validation financial forecasting`
- `data leakage time series forecasting machine learning`

Preferred evidence:

- Financial ML validation methodology papers/books.
- Time-series forecasting evaluation papers.

### Claim family G: Volatility forecasting is a meaningful target in financial risk modeling

Why needed:

This supports choosing volatility as the primary prediction target.

Search directions:

- `realized volatility forecasting financial markets`
- `cryptocurrency volatility forecasting`
- `Bitcoin realized volatility prediction machine learning`
- `volatility forecasting risk management crypto`

Preferred evidence:

- Volatility forecasting literature.
- Crypto-specific volatility forecasting studies.

## 2. Claims that should be phrased cautiously

Potential overclaim:

> TDA captures hidden market structure.

Safer:

> TDA provides a set of geometric summaries of local return trajectories, which may capture aspects of temporal structure not explicit in rolling moments.

Potential overclaim:

> TDA improves cryptocurrency prediction.

Safer:

> We test whether TDA features improve out-of-sample forecasting after controlling for conventional features and temporal validation.

Potential overclaim:

> Deep learning is the strongest baseline.

Safer:

> Deep sequence models provide a complementary benchmark, but their performance depends on sample size, pooling strategy and tuning.

## 3. Literature-search workflow

For each claim:

1. Convert the manuscript sentence into a precise English search claim.
2. Search foundational and recent sources separately.
3. Prefer original method papers for method claims.
4. Prefer domain empirical papers for crypto-market claims.
5. Grade support as strong, partial, background, contradictory or metadata-only.
6. Do not use a paper as support only because the title sounds related.

## 4. Output expected from future citation work

For each manuscript claim, create:

| Segment ID | Claim | Search query | Candidate paper | Support grade | Evidence note |
|---|---|---|---|---|---|

Reference-manager exports can be added later as `.ris`, `.bib` or `.enw` after real searches.

