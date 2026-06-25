# Data Preparation

This repository does not redistribute PDBbind, CASF-2016, or GEMS-derived tensors. Download these resources from their original providers and keep raw files under `data/raw/` or `data/gems_zenodo/`, both of which are ignored by Git.

## Required Processed Table

The public scripts operate on a processed CSV table. Each row is a protein-ligand complex.

Required columns:

| Column | Meaning |
| --- | --- |
| `complex_id` | Unique complex identifier, typically a PDB ID plus ligand key. |
| `split` | One of `fit`, `meta_fit`, `select`, `test`. |
| `target` | Binding affinity in pK units. |
| `has_gems` | `1` if complete GEMS B6-derived evidence exists, otherwise `0`. |

Feature columns are grouped by prefix:

| Prefix | Evidence view |
| --- | --- |
| `chem_` | Ligand/protein composition or chemical identity features. |
| `geom_` | Geometric/contact descriptors. |
| `radial_` | Radial or distance-shell descriptors. |
| `inter_` | Interaction-count descriptors. |
| `multi_` | Multibody descriptors. |
| `gems_` | Precomputed GEMS B6-derived evidence. |

The public protocol excludes GEMS teacher predictions as predictor features.

## CASF-Style Summary Table

For `scripts/run_casf_summary.py`, provide at least:

| Column | Meaning |
| --- | --- |
| `target_id` | CASF target or protein family identifier. |
| `target` | Measured pK affinity. |
| `pred` | Predicted pK affinity. |

The script reports global scoring metrics and mean target-wise ranking Spearman.

