# Paper-Level Reproducibility

The repository provides two reproducibility layers.

1. The toy workflow checks installation and table contracts.
2. The paper workflow reproduces validation-selected fusion, coverage fallback,
   endpoint-stratified evaluation, and protein-cluster bootstrap from
   out-of-period base-prediction tables.

The paper workflow does not redistribute PDBbind, CASF-2016, or GEMS files.
Users must obtain those resources from their original providers.

## Required Paper-Fusion Table

Each row represents one complex and contains:

- `complex_id`
- `split`: `meta_fit`, `select`, or `test`
- `target`: pAffinity
- `has_gems`
- `pred_fallback`
- fourteen out-of-period prediction columns prefixed with `pred_base_`

The base-prediction columns must be generated without using labels from their
application block. The released GEMS branch uses graph inputs and independently
pretrained ligand embeddings; affinity-model checkpoints, hidden activations,
and teacher predictions are excluded.

## Run the Frozen Fusion

```bash
python scripts/run_paper_fusion.py \
  --input data/processed/paper_base_predictions.csv \
  --out-dir outputs/paper_fusion
```

The command fits candidate fusion rules on `meta_fit`, selects the rule on
`select`, refits the selected rule on both development blocks, and evaluates
`test` once. The fixed non-GEMS prediction is used only when `has_gems=0`.

## Endpoint and Cluster Audit

Provide a table containing `endpoint`, `protein_cluster30`, `target`,
`prediction`, and `baseline`, then run:

```bash
python scripts/run_endpoint_cluster_audit.py \
  --input data/processed/temporal_audit.csv \
  --out-dir outputs/endpoint_cluster_audit
```

The default analysis uses 10,000 paired bootstrap resamples over protein
clusters defined at 30% sequence identity.

## Configuration

`configs/paper_protocol.yaml` records the temporal blocks, evidence dimensions,
candidate fusion rules, selected Ridge penalty, fallback, and bootstrap setup
reported in the manuscript.
