from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.preprocessing import StandardScaler

from .metrics import metric_row


@dataclass(frozen=True)
class PaperProtocolConfig:
    id_column: str = "complex_id"
    split_column: str = "split"
    target_column: str = "target"
    gems_available_column: str = "has_gems"
    fallback_column: str = "pred_fallback"
    ridge_alphas: tuple[float, ...] = (1e-8, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def _convex_weights(matrix: np.ndarray, target: np.ndarray) -> np.ndarray:
    n_columns = matrix.shape[1]
    initial = np.full(n_columns, 1.0 / n_columns)

    def objective(weights: np.ndarray) -> float:
        return float(np.mean((target - matrix @ weights) ** 2))

    result = minimize(
        objective,
        initial,
        bounds=[(0.0, 1.0)] * n_columns,
        constraints={"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0},
        method="SLSQP",
        options={"maxiter": 1000},
    )
    return result.x if result.success else initial


def _fit_candidate(
    kind: str,
    alpha: float | None,
    fit_matrix: np.ndarray,
    fit_target: np.ndarray,
    apply_matrix: np.ndarray,
) -> np.ndarray:
    if kind == "mean":
        return apply_matrix.mean(axis=1)
    if kind == "convex":
        return apply_matrix @ _convex_weights(fit_matrix, fit_target)

    scaler = StandardScaler()
    fit_scaled = scaler.fit_transform(fit_matrix)
    apply_scaled = scaler.transform(apply_matrix)
    if kind == "ridge":
        model = Ridge(alpha=float(alpha))
    elif kind == "huber":
        model = HuberRegressor(epsilon=1.35, alpha=0.0001, max_iter=1000)
    else:
        raise ValueError(f"Unsupported fusion candidate: {kind}")
    model.fit(fit_scaled, fit_target)
    return model.predict(apply_scaled)


def _rmse(target: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.sqrt(np.mean((target - prediction) ** 2)))


def run_paper_fusion(
    table: pd.DataFrame,
    prediction_columns: list[str],
    config: PaperProtocolConfig = PaperProtocolConfig(),
) -> dict[str, object]:
    required = {
        config.id_column,
        config.split_column,
        config.target_column,
        config.gems_available_column,
        config.fallback_column,
        *prediction_columns,
    }
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    split = table[config.split_column].astype(str).str.lower()
    meta_fit = split.eq("meta_fit")
    select = split.eq("select")
    test = split.eq("test")
    if not meta_fit.any() or not select.any() or not test.any():
        raise ValueError("The paper protocol requires meta_fit, select, and test rows.")

    target = table[config.target_column].to_numpy(float)
    matrix = table[prediction_columns].to_numpy(float)
    fit_matrix = matrix[meta_fit]
    fit_target = target[meta_fit]
    select_matrix = matrix[select]
    select_target = target[select]

    candidates: list[tuple[str, str, float | None]] = [
        (f"ridge_alpha{alpha:g}", "ridge", alpha) for alpha in config.ridge_alphas
    ]
    candidates.extend(
        [
            ("huber_stack", "huber", None),
            ("convex_weight_stack", "convex", None),
            ("mean_all_models", "mean", None),
        ]
    )

    selection_rows = []
    for name, kind, alpha in candidates:
        prediction = _fit_candidate(kind, alpha, fit_matrix, fit_target, select_matrix)
        selection_rows.append(
            {
                "candidate": name,
                "kind": kind,
                "alpha": alpha,
                "selection_rmse": _rmse(select_target, prediction),
            }
        )
    selection = pd.DataFrame(selection_rows).sort_values(
        ["selection_rmse", "candidate"], ignore_index=True
    )
    selected = selection.iloc[0]

    development = meta_fit | select
    fused = _fit_candidate(
        str(selected["kind"]),
        None if pd.isna(selected["alpha"]) else float(selected["alpha"]),
        matrix[development],
        target[development],
        matrix,
    )
    fallback = table[config.fallback_column].to_numpy(float)
    has_gems = table[config.gems_available_column].to_numpy(int).astype(bool)
    full_coverage = np.where(has_gems, fused, fallback)

    predictions = table[
        [config.id_column, config.split_column, config.target_column, config.gems_available_column]
    ].copy()
    predictions["pred_fused"] = fused
    predictions["pred_fallback"] = fallback
    predictions["pred_full_coverage"] = full_coverage

    test_mask = test.to_numpy()
    common_mask = test_mask & has_gems
    metrics = pd.DataFrame(
        [
            metric_row(
                "full_coverage",
                target[test_mask],
                full_coverage[test_mask],
                int(test_mask.sum()),
            ),
            metric_row(
                "fused_common",
                target[common_mask],
                fused[common_mask],
                int(common_mask.sum()),
            ),
            metric_row(
                "fallback_portfolio",
                target[test_mask],
                fallback[test_mask],
                int(test_mask.sum()),
            ),
        ]
    )
    return {
        "selected_candidate": str(selected["candidate"]),
        "selection": selection,
        "metrics": metrics,
        "predictions": predictions,
    }
