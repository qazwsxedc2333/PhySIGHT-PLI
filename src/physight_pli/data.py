from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class TableSpec:
    id_column: str = "complex_id"
    split_column: str = "split"
    target_column: str = "target"
    gems_available_column: str = "has_gems"


def load_table(path: str | Path, spec: TableSpec = TableSpec()) -> pd.DataFrame:
    table = pd.read_csv(path)
    required = {
        spec.id_column,
        spec.split_column,
        spec.target_column,
        spec.gems_available_column,
    }
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    table = table.copy()
    table[spec.split_column] = table[spec.split_column].astype(str)
    table[spec.gems_available_column] = table[spec.gems_available_column].astype(int)
    return table


def split_masks(table: pd.DataFrame, spec: TableSpec) -> dict[str, pd.Series]:
    split = table[spec.split_column].str.lower()
    return {
        "fit": split.eq("fit"),
        "meta_fit": split.eq("meta_fit"),
        "select": split.eq("select"),
        "test": split.eq("test"),
    }

