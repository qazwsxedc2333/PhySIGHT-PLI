from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from physight_pli.paper_protocol import PaperProtocolConfig, run_paper_fusion


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--prediction-prefix", default="pred_base_")
    parser.add_argument("--fallback-column", default="pred_fallback")
    args = parser.parse_args()

    table = pd.read_csv(args.input)
    prediction_columns = [
        column for column in table.columns if column.startswith(args.prediction_prefix)
    ]
    if not prediction_columns:
        raise ValueError(f"No columns start with {args.prediction_prefix!r}.")
    config = PaperProtocolConfig(fallback_column=args.fallback_column)
    result = run_paper_fusion(table, prediction_columns, config)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result["selection"].to_csv(out / "selection.csv", index=False)
    result["metrics"].to_csv(out / "metrics.csv", index=False)
    result["predictions"].to_csv(out / "predictions.csv", index=False)
    print(result["selection"].head(10).to_string(index=False))
    print(result["metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
