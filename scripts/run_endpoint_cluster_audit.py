from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def metric_values(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    error = target - prediction
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "pearson": float(pearsonr(target, prediction).statistic),
        "spearman": float(spearmanr(target, prediction).statistic),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--endpoint-column", default="endpoint")
    parser.add_argument("--cluster-column", default="protein_cluster30")
    parser.add_argument("--target-column", default="target")
    parser.add_argument("--prediction-column", default="prediction")
    parser.add_argument("--baseline-column", default="baseline")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260625)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    endpoint_rows = []
    for endpoint, subset in frame.groupby(args.endpoint_column):
        target = subset[args.target_column].to_numpy(float)
        prediction = subset[args.prediction_column].to_numpy(float)
        baseline = subset[args.baseline_column].to_numpy(float)
        final_metrics = metric_values(target, prediction)
        baseline_metrics = metric_values(target, baseline)
        endpoint_rows.append(
            {
                "endpoint": endpoint,
                "n": len(subset),
                **{f"final_{key}": value for key, value in final_metrics.items()},
                **{f"baseline_{key}": value for key, value in baseline_metrics.items()},
                "delta_rmse": final_metrics["rmse"] - baseline_metrics["rmse"],
                "delta_mae": final_metrics["mae"] - baseline_metrics["mae"],
            }
        )

    clusters = frame[args.cluster_column].astype(str).to_numpy()
    unique_clusters = np.unique(clusters)
    indices = {cluster: np.flatnonzero(clusters == cluster) for cluster in unique_clusters}
    target = frame[args.target_column].to_numpy(float)
    prediction = frame[args.prediction_column].to_numpy(float)
    baseline = frame[args.baseline_column].to_numpy(float)
    rng = np.random.default_rng(args.seed)
    bootstrap_rows = []
    for sample_id in range(args.resamples):
        sampled = rng.choice(unique_clusters, len(unique_clusters), replace=True)
        selected = np.concatenate([indices[cluster] for cluster in sampled])
        final_metrics = metric_values(target[selected], prediction[selected])
        baseline_metrics = metric_values(target[selected], baseline[selected])
        bootstrap_rows.append(
            {
                "resample": sample_id,
                **{
                    f"delta_{key}": final_metrics[key] - baseline_metrics[key]
                    for key in final_metrics
                },
            }
        )
    bootstrap = pd.DataFrame(bootstrap_rows)
    summary = []
    for metric in ["rmse", "mae", "pearson", "spearman"]:
        values = bootstrap[f"delta_{metric}"].to_numpy(float)
        lower, upper = np.quantile(values, [0.025, 0.975])
        favorable = values < 0 if metric in {"rmse", "mae"} else values > 0
        summary.append(
            {
                "metric": metric,
                "ci_lower": lower,
                "ci_upper": upper,
                "gain_probability": float(np.mean(favorable)),
                "n_clusters": len(unique_clusters),
                "n_complexes": len(frame),
                "n_resamples": args.resamples,
                "seed": args.seed,
            }
        )

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(endpoint_rows).to_csv(out / "endpoint_metrics.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "cluster_bootstrap.csv", index=False)
    bootstrap.to_csv(out / "cluster_bootstrap_samples.csv", index=False)


if __name__ == "__main__":
    main()
