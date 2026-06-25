# PhySIGHT-PLI

Reproducible code for leakage-controlled temporal protein-ligand binding-affinity prediction.

This repository contains two implementations. The toy workflow provides a small installation smoke test. The paper workflow reproduces validation-selected fusion over 14 out-of-period base predictions, GEMS-coverage fallback, endpoint-stratified evaluation, protein-cluster bootstrap, and CASF-style scoring/ranking. Large benchmark assets are not included; place downloaded PDBbind/CASF/GEMS-derived tables under `data/` following `docs/DATA.md`.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python scripts/make_toy_data.py --out-dir examples
python scripts/run_temporal_protocol.py --input examples/toy_affinity_table.csv --out-dir outputs/toy
python scripts/run_casf_summary.py --input examples/toy_casf_table.csv --prediction-column pred --target-column target --target-id-column target_id
```

The toy run is only a smoke test. It verifies the protocol and file formats without redistributing benchmark data.

## Paper Workflow

The exact paper-level fusion and audit entry points are:

```bash
python scripts/run_paper_fusion.py \
  --input data/processed/paper_base_predictions.csv \
  --out-dir outputs/paper_fusion

python scripts/run_endpoint_cluster_audit.py \
  --input data/processed/temporal_audit.csv \
  --out-dir outputs/endpoint_cluster_audit
```

See `docs/PAPER_REPRODUCIBILITY.md` and `configs/paper_protocol.yaml` for the
table contracts and frozen settings.

## Toy Input Format

The temporal protocol expects one CSV table with:

- `complex_id`: unique complex identifier.
- `split`: one of `fit`, `meta_fit`, `select`, or `test`.
- `target`: pAffinity value.
- `has_gems`: `1` if all GEMS B6-derived evidence is available, otherwise `0`.
- feature columns prefixed by one of `chem_`, `geom_`, `radial_`, `inter_`, `multi_`, or `gems_`.

`meta_fit` rows fit candidate fusion rules, `select` rows choose the fusion rule, and `test` rows remain hidden until final evaluation. If `meta_fit` is absent, the command creates an internal deterministic split from `fit`; this is meant for smoke tests only.

## Main Commands

```bash
# Run temporal protocol
python scripts/run_temporal_protocol.py \
  --input data/processed/affinity_features.csv \
  --out-dir outputs/temporal \
  --seed 2026

# Paired bootstrap from a prediction table
python scripts/run_bootstrap.py \
  --input outputs/temporal/test_predictions.csv \
  --target-column target \
  --prediction-column pred_fused \
  --baseline-column pred_fallback \
  --out outputs/temporal/bootstrap.json

# CASF-style scoring/ranking summary
python scripts/run_casf_summary.py \
  --input data/processed/casf_predictions.csv \
  --prediction-column pred \
  --target-column target \
  --target-id-column target_id
```

## Repository Scope

Included:

- paper-level validation-selected fusion and GEMS pooling;
- command-line scripts for temporal evaluation, endpoint audits, bootstrap, and CASF summaries;
- toy examples and tests;
- frozen paper configuration and data-preparation guidance.

Excluded:

- raw PDBbind/CASF structure archives;
- precomputed GEMS tensors or embeddings;
- model checkpoints, logs, large prediction matrices, and manuscript files.

## Citation

Please cite the associated manuscript when using this code. Bibliographic details will be added after publication.
