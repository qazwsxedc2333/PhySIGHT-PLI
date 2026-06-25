from __future__ import annotations

import argparse
from pathlib import Path

from physight_pli.data import TableSpec, load_table
from physight_pli.protocol import ProtocolConfig, run_temporal_protocol, write_protocol_outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Processed feature CSV.")
    parser.add_argument("--out-dir", required=True, help="Output directory.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--target-column", default="target")
    parser.add_argument("--id-column", default="complex_id")
    parser.add_argument("--split-column", default="split")
    parser.add_argument("--gems-available-column", default="has_gems")
    args = parser.parse_args()
    spec = TableSpec(
        id_column=args.id_column,
        split_column=args.split_column,
        target_column=args.target_column,
        gems_available_column=args.gems_available_column,
    )
    table = load_table(args.input, spec)
    result = run_temporal_protocol(table, ProtocolConfig(table=spec, seed=args.seed))
    write_protocol_outputs(result, Path(args.out_dir))
    print(result["metrics"].to_string(index=False))
    print(f"selected_alpha={result['selected_alpha']} selection_rmse={result['selection_rmse']:.6f}")


if __name__ == "__main__":
    main()

