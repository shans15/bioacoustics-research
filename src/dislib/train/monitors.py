"""Training monitors: kNN accuracy, embedding collapse, alignment/uniformity.

Owner implements (section 9). These watch SSL training health (CLAUDE.md section 7
gates: "kNN monitor rises; leakage measured").
"""

from __future__ import annotations

import numpy as np
import torch


def knn_monitor(
    train_emb: torch.Tensor,
    train_labels: torch.Tensor,
    val_emb: torch.Tensor,
    val_labels: torch.Tensor,
    k: int,
) -> float:
    """Weighted-kNN validation accuracy from frozen embeddings.

    Raises:
        NotImplementedError: Always — owner implements in stage 5.
    """
    raise NotImplementedError("TODO(stage5): kNN monitor")


def per_dim_std(emb: torch.Tensor) -> np.ndarray:
    """Per-dimension embedding std (collapse detector).

    Raises:
        NotImplementedError: Always — owner implements in stage 5.
    """
    raise NotImplementedError("TODO(stage5): per-dim embedding std")


def alignment_uniformity(z_i: torch.Tensor, z_j: torch.Tensor) -> tuple[float, float]:
    """Wang & Isola (2020) alignment and uniformity metrics.

    Raises:
        NotImplementedError: Always — owner implements in stage 5.
    """
    raise NotImplementedError("TODO(stage5): alignment/uniformity")
