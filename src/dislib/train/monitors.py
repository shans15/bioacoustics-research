"""Training monitors: kNN accuracy, embedding collapse, alignment/uniformity.

These watch SSL training health (CLAUDE.md section 7 gates:
"kNN monitor rises; leakage measured").
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.neighbors import KNeighborsClassifier


def knn_monitor(
    train_emb: torch.Tensor,
    train_labels: torch.Tensor,
    val_emb: torch.Tensor,
    val_labels: torch.Tensor,
    k: int,
) -> float:
    """Weighted-kNN validation accuracy from frozen embeddings.

    Args:
        train_emb: Training embeddings, shape [N_train, D].
        train_labels: Integer class labels, shape [N_train].
        val_emb: Validation embeddings, shape [N_val, D].
        val_labels: Integer class labels, shape [N_val].
        k: Number of neighbours.

    Returns:
        Top-1 accuracy in [0, 1].
    """
    clf = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    clf.fit(train_emb.cpu().numpy(), train_labels.cpu().numpy())
    preds = clf.predict(val_emb.cpu().numpy())
    return float((preds == val_labels.cpu().numpy()).mean())


def per_dim_std(emb: torch.Tensor) -> np.ndarray:
    """Per-dimension embedding standard deviation (collapse detector).

    Returns std ≈ 0 for a collapsed (constant) embedding.

    Args:
        emb: Embeddings, shape [N, D].

    Returns:
        Array of shape [D].
    """
    return emb.std(dim=0).cpu().numpy()


def alignment_uniformity(z_i: torch.Tensor, z_j: torch.Tensor) -> tuple[float, float]:
    """Wang & Isola (2020) alignment and uniformity metrics.

    Both tensors should be L2-normalised before calling.

    Args:
        z_i: First-view projections, shape [B, D] (unit sphere).
        z_j: Second-view projections, shape [B, D] (unit sphere).

    Returns:
        ``(alignment, uniformity)`` as Python floats.
        Alignment = E[||z_i - z_j||²] ∈ [0, 4].
        Uniformity = log E[exp(-2 ||z_i - z_j||²)] over all pairs ≤ 0.
    """
    align = (z_i - z_j).pow(2).sum(dim=1).mean().item()

    z = torch.cat([z_i, z_j], dim=0)
    sq_dists = torch.pdist(z, p=2).pow(2)
    unif = sq_dists.mul(-2).exp().mean().log().item()

    return align, unif
