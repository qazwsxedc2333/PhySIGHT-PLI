from __future__ import annotations

import numpy as np


def pool_gems_graph(
    node_attributes: np.ndarray,
    edge_attributes: np.ndarray,
    ligand_embedding: np.ndarray,
    node_counts: np.ndarray,
) -> np.ndarray:
    """Pool released GEMS graph inputs without using teacher predictions."""
    node = np.asarray(node_attributes, dtype=np.float32)
    edge = np.asarray(edge_attributes, dtype=np.float32)
    ligand = np.asarray(ligand_embedding, dtype=np.float32).reshape(-1)
    counts = np.asarray(node_counts, dtype=np.float32).reshape(-1)
    if node.ndim != 2 or edge.ndim != 2:
        raise ValueError("Node and edge attributes must be two-dimensional.")
    parts = [
        node.mean(axis=0),
        node.std(axis=0),
        node.max(axis=0),
        node.min(axis=0),
        edge.mean(axis=0),
        edge.std(axis=0),
        ligand,
        counts,
        np.asarray([node.shape[0], edge.shape[0]], dtype=np.float32),
    ]
    return np.concatenate(parts).astype(np.float32)
