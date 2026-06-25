from __future__ import annotations

import argparse

import pandas as pd

from physight_pli.casf import casf_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--target-column", default="target")
    parser.add_argument("--prediction-column", default="pred")
    parser.add_argument("--target-id-column", default="target_id")
    args = parser.parse_args()
    table = pd.read_csv(args.input)
    summary = casf_summary(
        table,
        target_column=args.target_column,
        prediction_column=args.prediction_column,
        target_id_column=args.target_id_column,
    )
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

