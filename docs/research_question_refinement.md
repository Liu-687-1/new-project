# Research Question Refinement

## 1. Original idea

Initial method chain:

`crypto prices -> returns -> per-coin sliding windows -> Takens embedding -> point clouds -> persistent homology -> persistence landscape -> ML models -> ablation against non-TDA baselines`

This is methodologically plausible, but the first version risks sounding like:

> We used TDA to predict cryptocurrency prices.

That framing is too broad and easy to criticize. It invites reviewers to ask why price prediction should be possible, why TDA is the right tool, and whether small gains are economically or statistically meaningful.

## 2. Refined research question

Recommended central question:

> Do topological summaries of local return trajectories provide incremental out-of-sample information beyond conventional statistical features for cryptocurrency time-series forecasting?

This question is stronger because it:

- avoids claiming that TDA can predict prices in general;
- makes the contribution testable through ablation;
- focuses on incremental information rather than absolute model performance;
- allows negative or mixed results to remain scientifically useful;
- connects topology to local temporal structure, not to a vague idea of complexity.

## 3. One-sentence paper argument

Using the `nature-writing` argument pattern:

> In noisy and heavy-tailed cryptocurrency markets, we test whether persistent-homology summaries of sliding-window return geometry capture local structure not represented by standard lagged return, volatility, volume and size features, using a source-audited multi-asset daily panel and strictly temporal out-of-sample evaluation.

This statement is deliberately bounded. It says "test whether", not "prove that".

## 4. Recommended prediction targets

### Primary target: realized volatility or absolute-return forecasting

Candidate definitions:

- Next-day absolute log return: `|r_{t+1}|`
- Next-7-day realized volatility: `sqrt(sum_{i=1..7} r_{t+i}^2)`
- Next-7-day average absolute return: `mean(|r_{t+1:t+7}|)`

Why this is most defensible:

- TDA features from embedded windows describe local shape, loops, spread and recurrence in return dynamics.
- These structures are more plausibly linked to instability, volatility clustering and regime complexity than to the sign of the next return.
- Heavy-tailed return distribution makes exact return regression noisy.

### Secondary target: directional movement

Candidate definitions:

- Binary sign: `1[r_{t+1} > 0]`
- Horizon sign: `1[sum r_{t+1:t+7} > 0]`
- Risk-adjusted direction with a dead zone: positive, neutral, negative based on return thresholds.

Why secondary:

- Directional labels are noisy at daily frequency.
- Class balance may vary by coin and time.
- Small accuracy gains may not be economically meaningful.

### Exploratory target: regime or structure-change detection

Candidate definitions:

- Market-stress label from realized volatility quantiles.
- Large drawdown or jump label.
- Change-point proximity label.

Why exploratory:

- TDA may be especially useful for detecting changes in local trajectory geometry.
- However, labels must be defined carefully to avoid look-ahead bias.

## 5. Research hypotheses

H1:

TDA features improve out-of-sample volatility-related prediction more consistently than directional prediction.

H2:

TDA features add more value during high-volatility or regime-transition periods than during calm periods.

H3:

TDA features are complementary to conventional time-series features for tree-based models, but their value in LSTM or Transformer models may be smaller if deep models already learn trajectory shape from raw sequences.

H4:

The effect of TDA is heterogeneous across liquidity and asset-age groups.

## 6. What the paper should not claim

Do not claim:

- TDA proves crypto markets are predictable.
- TDA universally improves all machine-learning models.
- Persistent homology reveals the true market structure.
- The model can be used for profitable trading without transaction costs, slippage and execution constraints.
- A single random split or a small coin subset is sufficient evidence.

## 7. Reviewer-facing novelty

The novelty should be framed as:

- a carefully controlled test of whether topological time-series features provide incremental information;
- a multi-asset crypto panel with temporal validation and ablation;
- a comparison across target types: volatility, direction and structure-change labels;
- a diagnostic analysis of where TDA helps and where it does not.

Not as:

- a new TDA algorithm;
- a new deep-learning architecture;
- a guaranteed prediction system.

## 8. Most likely critical questions

1. Why should TDA help this financial task?

   Answer through the connection between local trajectory geometry, recurrence, volatility clustering and regime transitions.

2. Are gains due to leakage?

   Answer through temporal splits, train-only scaling, purged or embargoed windows if needed, and no random split.

3. Are gains robust across coins and horizons?

   Answer through per-coin and aggregate results, bootstrap confidence intervals, Diebold-Mariano or paired tests when appropriate, and subgroup analysis.

4. Are deep models compared fairly?

   Answer through identical splits, same input windows where possible, and clear distinction between tabular-feature models and sequence models.

5. Does TDA still help after standard volatility features?

   This is the core ablation. If no, the paper becomes a negative or boundary-setting result.

