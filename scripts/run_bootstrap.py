from __future__ import annotations

import argparse

import pandas as pd

from physight_pli.bootstrap import paired_bootstrap, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--target-column", default="target")
    parser.add_argument("--prediction-column", default="pred_full_coverage")
    parser.add_argument("--baseline-column", default="pred_fallback")
    parser.add_argument("--split-column", default="split")
    parser.add_argument("--split-value", default="")
    parser.add_argument("--n-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    table = pd.read_csv(args.input)
    if args.split_value and args.split_column in table.columns:
        table = table[table[args.split_column].astype(str).str.lower() == args.split_value.lower()]
    if table.empty:
        raise ValueError("No rows remain for paired bootstrap after optional split filtering.")
    summary = paired_bootstrap(
        table[args.target_column],
        table[args.prediction_column],
        table[args.baseline_column],
        n_resamples=args.n_resamples,
        seed=args.seed,
    )
    write_json(summary, args.out)
    print(summary)


if __name__ == "__main__":
    main()
