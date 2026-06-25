from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error


def _corr(func, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(func(y_true, y_pred)[0])


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "pearson": _corr(pearsonr, y_true, y_pred),
        "spearman": _corr(spearmanr, y_true, y_pred),
    }


def metric_row(name: str, y_true, y_pred, n: int | None = None) -> dict[str, float | str | int]:
    row: dict[str, float | str | int] = {"method": name}
    if n is not None:
        row["n"] = int(n)
    row.update(regression_metrics(y_true, y_pred))
    return row
