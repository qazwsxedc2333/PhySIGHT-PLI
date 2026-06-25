from __future__ import annotations

import numpy as np
import pandas as pd

from physight_pli.gems_pooling import pool_gems_graph
from physight_pli.paper_protocol import run_paper_fusion


def test_paper_fusion_and_fallback():
    rng = np.random.default_rng(11)
    rows = []
    splits = ["meta_fit"] * 24 + ["select"] * 12 + ["test"] * 16
    for index, split in enumerate(splits):
        target = rng.normal(6.5, 1.1)
        row = {
            "complex_id": f"c{index}",
            "split": split,
            "target": target,
            "has_gems": int(index % 7 != 0),
            "pred_fallback": target + rng.normal(0, 0.7),
        }
        for column in range(14):
            row[f"pred_base_{column:02d}"] = target + rng.normal(0, 0.5 + column / 100)
        rows.append(row)
    result = run_paper_fusion(
        pd.DataFrame(rows),
        [f"pred_base_{column:02d}" for column in range(14)],
    )
    assert result["selected_candidate"] in set(result["selection"]["candidate"])
    assert len(result["metrics"]) == 3
    assert result["predictions"]["pred_full_coverage"].notna().all()


def test_gems_pooling_shape():
    node = np.arange(24, dtype=np.float32).reshape(6, 4)
    edge = np.arange(15, dtype=np.float32).reshape(5, 3)
    ligand = np.arange(7, dtype=np.float32)
    counts = np.asarray([6, 2, 4], dtype=np.float32)
    pooled = pool_gems_graph(node, edge, ligand, counts)
    assert pooled.shape == (4 * 4 + 2 * 3 + 7 + 3 + 2,)
