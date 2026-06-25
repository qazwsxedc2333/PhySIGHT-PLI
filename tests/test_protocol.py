from __future__ import annotations

import numpy as np
import pandas as pd

from physight_pli.protocol import run_temporal_protocol


def test_temporal_protocol_smoke():
    rng = np.random.default_rng(7)
    rows = []
    splits = ["fit"] * 20 + ["meta_fit"] * 8 + ["select"] * 8 + ["test"] * 10
    for i, split in enumerate(splits):
        z = rng.normal()
        row = {
            "complex_id": f"x{i}",
            "split": split,
            "target": z + rng.normal(scale=0.2),
            "has_gems": int(i % 9 != 0),
        }
        for prefix in ["chem", "geom", "radial", "inter", "multi", "gems"]:
            for j in range(3):
                row[f"{prefix}_{j}"] = z + rng.normal(scale=0.5)
        rows.append(row)
    result = run_temporal_protocol(pd.DataFrame(rows))
    metrics = result["metrics"]
    predictions = result["predictions"]
    assert len(metrics) == 3
    assert predictions["pred_full_coverage"].notna().all()
    assert result["selected_alpha"] in {0.1, 1.0, 10.0, 100.0, 1000.0}

