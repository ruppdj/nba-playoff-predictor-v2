# Claude Code — Data Science Project Instructions

Extends global instructions. These rules apply to all data science / ML projects.

## Model Validation
- Never use standard k-fold cross-validation on time-series or
  temporally ordered data. Use walk-forward (expanding window) CV.
- Before marking any model phase complete, run a leakage check:
  - Does any training step see test data before evaluation?
  - Is calibration fit on held-out data only?
  - Are all feature lookback windows time-safe?

## No-Fallback Policy (ML-specific)
- Real data and real models must be used for all predictions.
- No silent fallbacks to simpler models or backup data sources.
- When a fallback is unavoidable:
  1. Document it in conf/fallback_rules.yaml (or equivalent)
  2. Log a warning at runtime
  3. Report in the README the % of predictions affected

## Regression and Count Models
- Always check prediction variance alongside MAE/RMSE.
- A model predicting the mean for every sample can have acceptable
  MAE but zero utility. Print prediction distribution alongside
  actual distribution before signing off.

## Missing Data
- Never silently impute or drop missing data without documenting it.
- Flag any feature with >20% nulls in the data audit step.
- If a key feature is null for the current prediction run, raise
  an error — do not substitute silently.

## Notebooks
- All notebooks must be fully executable top-to-bottom with no manual steps.
- Notebooks must be re-run and outputs verified before handing back.
- Any domain-specific term (e.g. VORP, BPM, ECE) must have a plain-English
  explanation where it first appears.
