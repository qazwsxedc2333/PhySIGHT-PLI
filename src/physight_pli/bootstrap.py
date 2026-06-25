from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .metrics import regression_metrics


def paired_bootstrap(
    y_true,
    pred,
    baseline,
    *,
    n_resamples: int = 10000,
    seed: int = 2026,
) -> dict[str, object]:
    y_true = np.asarray(y_true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    n = len(y_true)
    rng = np.random.default_rng(seed)
    deltas = {"rmse": [], "mae": [], "pearson": [], "spearman": []}
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        m_pred = regression_metrics(y_true[idx], pred[idx])
        m_base = regression_metrics(y_true[idx], baseline[idx])
        for key in deltas:
            deltas[key].append(m_pred[key] - m_base[key])
    summary: dict[str, object] = {"n": n, "n_resamples": n_resamples, "seed": seed}
    for key, values in deltas.items():
        arr = np.asarray(values, dtype=float)
        if key in {"rmse", "mae"}:
            gain = float(np.mean(arr < 0))
        else:
            gain = float(np.mean(arr > 0))
        summary[key] = {
            "mean_delta": float(np.mean(arr)),
            "ci95": [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))],
            "p_gain": gain,
        }
    return summary


def write_json(obj: object, path: str | Path) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")

