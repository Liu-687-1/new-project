# Figure Plan

This plan follows the `nature-figure` principle that each figure must defend one scientific claim. No plotting should begin until the figure contract is clear.

## Main Figure 1: Data panel and study design

Claim:

The study uses a large, source-audited, multi-asset daily crypto panel with temporal evaluation.

Data needed:

- Table-level row counts.
- Number of coins by history length.
- Date range and source coverage.
- Deduplication flow from `filtered` to unique daily panel.
- Temporal split diagram.

Suggested panels:

- Panel A: data construction flowchart.
- Panel B: histogram of observed days per coin.
- Panel C: timeline showing source coverage and train-validation-test periods.
- Panel D: distribution of average market cap for eligible coins.

Status:

Main figure, should be included.

Do not include if:

- The derived panel is not reproducible.
- Duplicate handling is not finalized.

## Main Figure 2: Method pipeline from returns to TDA features

Claim:

The method transforms local return windows into topological summaries that can be tested as incremental features.

Data needed:

- One representative coin window.
- Takens embedding point cloud.
- Persistence diagram or barcode.
- Persistence landscape or vector representation.
- Feature concatenation with conventional rolling statistics.

Suggested panels:

- Panel A: return window.
- Panel B: Takens embedding point cloud.
- Panel C: persistence diagram or barcode.
- Panel D: persistence landscape vector.
- Panel E: modeling and ablation schema.

Status:

Main figure, essential for reader understanding.

Do not overclaim:

This figure shows the feature construction logic, not evidence of predictive improvement.

## Main Figure 3: Primary volatility forecasting performance

Claim:

TDA either does or does not add out-of-sample information beyond conventional features for volatility forecasting.

Data needed:

- Test-fold metrics for baseline, conventional ML and conventional plus TDA.
- Same folds and same target across all models.
- Confidence intervals or paired fold/coin deltas.

Suggested panels:

- Panel A: model comparison table or dot plot by metric.
- Panel B: paired delta plot for XGBoost-stat+TDA minus XGBoost-stat.
- Panel C: per-fold performance stability.
- Panel D: calibration or predicted-vs-realized volatility bins.

Status:

Main figure only after results are real.

Do not include if:

- TDA gains are only from a quick test subset.
- Results use random splits.
- Confidence intervals overlap heavily and there is no honest discussion.

## Main Figure 4: Where TDA helps and where it fails

Claim:

The incremental value of TDA is heterogeneous across regimes, liquidity groups or asset histories.

Data needed:

- Per-coin or per-group performance deltas.
- Market-cap groups.
- Volatility regime groups.
- History-length groups.

Suggested panels:

- Panel A: TDA delta by market-cap quantile.
- Panel B: TDA delta by volatility regime.
- Panel C: heatmap of TDA window length versus embedding dimension.
- Panel D: example windows where TDA features are high versus low.

Status:

Main figure if it reveals a coherent pattern; otherwise move to appendix.

Do not include if:

- Heterogeneity is noisy and not interpretable.
- Subgroups are too small.

## Main Figure 5: Robustness and ablation summary

Claim:

The conclusion is robust to reasonable changes in sample, horizon and TDA parameterization.

Data needed:

- Multiple horizons.
- Multiple sample definitions.
- TDA-only, stat-only and stat+TDA models.
- Alternative vectorizations if tested.

Suggested panels:

- Panel A: ablation matrix.
- Panel B: horizon sensitivity.
- Panel C: sample-definition sensitivity.
- Panel D: TDA feature-family ablation.

Status:

Main or appendix depending on result importance.

Do not include if:

- It becomes a dense grid without a clear message.

## Appendix Figure A1: Source and duplicate audit

Claim:

The raw database required source-aware deduplication before modeling.

Data needed:

- Duplicate key counts.
- Source overlap counts.
- OHLC missingness by source.
- Invalid-value counts.

Status:

Appendix, but important for reproducibility.

## Appendix Figure A2: Return distribution and heavy tails

Claim:

Daily crypto returns are heavy-tailed, motivating volatility and regime-focused tasks.

Data needed:

- Log-return distribution.
- Quantile table.
- Tail plots by coin group.

Status:

Appendix or introduction support.

Do not include if:

- It distracts from the main experiment and the statement can be handled in text.

## Appendix Figure A3: TDA parameter sensitivity

Claim:

TDA results are not driven by one arbitrary embedding or window choice.

Data needed:

- Window length grid.
- Embedding dimension grid.
- Delay grid if tested.
- Vectorization type.

Status:

Appendix unless it becomes a key result.

## Appendix Figure A4: Directional prediction results

Claim:

TDA is weaker or less stable for directional prediction than volatility prediction, if supported by results.

Data needed:

- Directional task metrics.
- Class balance.
- Threshold or dead-zone definitions.

Status:

Appendix unless directional prediction becomes surprisingly robust.

## Figures that should not be used as main evidence

- Pretty persistence diagrams without downstream performance connection.
- A single coin example presented as general evidence.
- A t-SNE or UMAP plot of features unless it directly supports a diagnostic claim.
- Trading equity curves without transaction costs and leakage controls.
- Any figure based on random splits.

