from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import TableSpec, split_masks
from .features import FeatureSpec, feature_columns, non_gems_groups
from .metrics import metric_row


@dataclass(frozen=True)
class ProtocolConfig:
    table: TableSpec = TableSpec()
    features: FeatureSpec = FeatureSpec()
    ridge_alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0)
    seed: int = 2026


def _base_estimators(seed: int):
    return [
        ("ridge", make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=10.0))),
        (
            "extra_trees",
            make_pipeline(
                SimpleImputer(),
                ExtraTreesRegressor(
                    n_estimators=128,
                    min_samples_leaf=2,
                    max_features=0.7,
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ),
        (
            "rf",
            make_pipeline(
                SimpleImputer(),
                RandomForestRegressor(
                    n_estimators=128,
                    min_samples_leaf=2,
                    max_features=0.7,
                    random_state=seed + 1,
                    n_jobs=-1,
                ),
            ),
        ),
        (
            "hgb",
            make_pipeline(
                SimpleImputer(),
                HistGradientBoostingRegressor(max_iter=300, learning_rate=0.04, random_state=seed + 2),
            ),
        ),
    ]


def _ensure_meta_fit(table: pd.DataFrame, masks: dict[str, pd.Series], cfg: ProtocolConfig):
    if masks["meta_fit"].any():
        return masks
    fit_idx = np.flatnonzero(masks["fit"].to_numpy())
    if len(fit_idx) < 4:
        raise ValueError("Need meta_fit rows or at least four fit rows for deterministic smoke split.")
    rng = np.random.default_rng(cfg.seed)
    chosen = rng.choice(fit_idx, size=max(2, len(fit_idx) // 4), replace=False)
    masks = {k: v.copy() for k, v in masks.items()}
    masks["meta_fit"].iloc[chosen] = True
    masks["fit"].iloc[chosen] = False
    return masks


def make_base_predictions(table: pd.DataFrame, cfg: ProtocolConfig) -> tuple[pd.DataFrame, list[str], list[str]]:
    groups = feature_columns(table, cfg.features)
    masks = _ensure_meta_fit(table, split_masks(table, cfg.table), cfg)
    y = table[cfg.table.target_column].to_numpy(float)
    predictions = pd.DataFrame({cfg.table.id_column: table[cfg.table.id_column].to_numpy()})
    non_gems_prediction_cols: list[str] = []
    all_prediction_cols: list[str] = []
    for group_name, cols in groups.items():
        for est_name, estimator in _base_estimators(cfg.seed):
            pred_name = f"pred_{group_name}_{est_name}"
            model = estimator
            model.fit(table.loc[masks["fit"], cols], y[masks["fit"]])
            predictions[pred_name] = model.predict(table[cols])
            all_prediction_cols.append(pred_name)
            if group_name != "gems_b6":
                non_gems_prediction_cols.append(pred_name)
    return predictions, all_prediction_cols, non_gems_prediction_cols


def _select_ridge_alpha(v: pd.DataFrame, y: np.ndarray, masks: dict[str, pd.Series], alphas):
    best_alpha = None
    best_rmse = float("inf")
    for alpha in alphas:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(v.loc[masks["meta_fit"]], y[masks["meta_fit"]])
        pred = model.predict(v.loc[masks["select"]])
        rmse = float(np.sqrt(np.mean((pred - y[masks["select"]]) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_alpha = alpha
    return float(best_alpha), best_rmse


def run_temporal_protocol(table: pd.DataFrame, cfg: ProtocolConfig = ProtocolConfig()) -> dict[str, object]:
    masks = _ensure_meta_fit(table, split_masks(table, cfg.table), cfg)
    y = table[cfg.table.target_column].to_numpy(float)
    base_pred, pred_cols, non_gems_cols = make_base_predictions(table, cfg)
    v = base_pred[pred_cols]
    alpha, selection_rmse = _select_ridge_alpha(v, y, masks, cfg.ridge_alphas)
    fusion = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    fusion_mask = masks["meta_fit"] | masks["select"]
    fusion.fit(v.loc[fusion_mask], y[fusion_mask])
    fused = fusion.predict(v)
    fallback = base_pred[non_gems_cols].mean(axis=1).to_numpy(float)
    has_gems = table[cfg.table.gems_available_column].to_numpy(int).astype(bool)
    full_coverage = np.where(has_gems, fused, fallback)
    test_mask = masks["test"].to_numpy()
    pred_table = table[[cfg.table.id_column, cfg.table.split_column, cfg.table.target_column]].copy()
    pred_table["has_gems"] = has_gems.astype(int)
    pred_table["pred_fused"] = fused
    pred_table["pred_fallback"] = fallback
    pred_table["pred_full_coverage"] = full_coverage
    metrics = [
        metric_row("full_coverage", y[test_mask], full_coverage[test_mask], int(test_mask.sum())),
        metric_row("fused_common", y[test_mask & has_gems], fused[test_mask & has_gems], int((test_mask & has_gems).sum())),
        metric_row("fallback_portfolio", y[test_mask], fallback[test_mask], int(test_mask.sum())),
    ]
    return {
        "selected_alpha": alpha,
        "selection_rmse": selection_rmse,
        "metrics": pd.DataFrame(metrics),
        "predictions": pred_table,
    }


def write_protocol_outputs(result: dict[str, object], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result["metrics"].to_csv(out / "metrics.csv", index=False)
    predictions = result["predictions"]
    predictions.to_csv(out / "predictions.csv", index=False)
    if "split" in predictions.columns:
        test_predictions = predictions[predictions["split"].astype(str).str.lower() == "test"]
    else:
        test_predictions = predictions
    test_predictions.to_csv(out / "test_predictions.csv", index=False)
    meta = pd.DataFrame(
        [{"selected_alpha": result["selected_alpha"], "selection_rmse": result["selection_rmse"]}]
    )
    meta.to_csv(out / "selection.csv", index=False)
