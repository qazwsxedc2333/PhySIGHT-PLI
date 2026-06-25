from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .metrics import regression_metrics


def casf_summary(
    table: pd.DataFrame,
    *,
    target_column: str = "target",
    prediction_column: str = "pred",
    target_id_column: str = "target_id",
) -> dict[str, float | int]:
    y = table[target_column].to_numpy(float)
    p = table[prediction_column].to_numpy(float)
    metrics = regression_metrics(y, p)
    rank_values = []
    for _, group in table.groupby(target_id_column):
        if len(group) >= 2 and np.std(group[target_column]) > 0 and np.std(group[prediction_column]) > 0:
            rank_values.append(float(spearmanr(group[target_column], group[prediction_column])[0]))
    return {
        "n": int(len(table)),
        "n_targets": int(table[target_id_column].nunique()),
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "pearson": metrics["pearson"],
        "spearman": metrics["spearman"],
        "targetwise_spearman_mean": float(np.mean(rank_values)) if rank_values else float("nan"),
    }

