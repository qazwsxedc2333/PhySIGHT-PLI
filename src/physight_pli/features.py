from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


DEFAULT_PREFIXES = {
    "chemical": "chem_",
    "geometry": "geom_",
    "radial": "radial_",
    "interaction": "inter_",
    "multibody": "multi_",
    "gems_b6": "gems_",
}


@dataclass(frozen=True)
class FeatureSpec:
    prefixes: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_PREFIXES))


def feature_columns(table: pd.DataFrame, spec: FeatureSpec = FeatureSpec()) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for name, prefix in spec.prefixes.items():
        cols = [col for col in table.columns if col.startswith(prefix)]
        if cols:
            groups[name] = cols
    if not groups:
        raise ValueError("No feature columns found. Check expected prefixes.")
    return groups


def non_gems_groups(groups: dict[str, list[str]]) -> dict[str, list[str]]:
    return {name: cols for name, cols in groups.items() if name != "gems_b6"}

