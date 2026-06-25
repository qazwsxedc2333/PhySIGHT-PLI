from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_temporal(out_dir: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    rows = []
    splits = ["fit"] * 80 + ["meta_fit"] * 24 + ["select"] * 24 + ["test"] * 40
    for i, split in enumerate(splits):
        latent = rng.normal()
        row = {
            "complex_id": f"T{i:04d}",
            "split": split,
            "target": 6.5 + 0.9 * latent + rng.normal(scale=0.25),
            "has_gems": int(rng.random() > 0.08),
        }
        for j in range(4):
            row[f"chem_{j}"] = latent + rng.normal(scale=0.8)
            row[f"geom_{j}"] = 0.7 * latent + rng.normal(scale=0.7)
            row[f"radial_{j}"] = 0.6 * latent + rng.normal(scale=0.7)
            row[f"inter_{j}"] = 0.5 * latent + rng.normal(scale=0.8)
            row[f"multi_{j}"] = 0.8 * latent + rng.normal(scale=0.6)
            row[f"gems_{j}"] = 0.9 * latent + rng.normal(scale=0.5)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "toy_affinity_table.csv", index=False, float_format="%.3f")


def make_casf(out_dir: Path, seed: int) -> None:
    rng = np.random.default_rng(seed + 1)
    rows = []
    for target_id in range(10):
        base = rng.normal()
        for ligand_id in range(6):
            y = 6.0 + base + rng.normal(scale=0.7)
            rows.append(
                {
                    "target_id": f"C{target_id:02d}",
                    "complex_id": f"C{target_id:02d}_L{ligand_id:02d}",
                    "target": y,
                    "pred": y + rng.normal(scale=0.45),
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "toy_casf_table.csv", index=False, float_format="%.3f")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="examples")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    make_temporal(out_dir, args.seed)
    make_casf(out_dir, args.seed)


if __name__ == "__main__":
    main()
