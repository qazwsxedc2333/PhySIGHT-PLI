# Reproducibility Notes

The public code is intentionally small and data-agnostic. It reproduces the evaluated decision protocol once processed feature tables are available.

## Temporal Protocol

1. Fit base predictors on `fit` records.
2. Generate out-of-period base-prediction columns for `meta_fit`, `select`, and `test`.
3. Fit candidate Ridge fusion rules on `meta_fit`.
4. Select the Ridge penalty on `select`.
5. Refit the selected Ridge fusion on `meta_fit + select`.
6. Score `test` exactly once.
7. Use the fixed non-GEMS fallback only when complete GEMS evidence is unavailable.

## Leakage Control

The `test` split must not be used for feature selection, model selection, hyperparameter selection, standardization, or fallback design. The scripts enforce this for the fusion protocol, but users are responsible for constructing leakage-controlled input features and splits.

## Large Files

The following are intentionally excluded:

- structure archives;
- GEMS tensor dumps;
- embeddings;
- model checkpoints;
- full prediction matrices;
- logs and manuscript files.

