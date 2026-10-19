"""HDBSCAN clustering of top-novelty windows + purity. Owner implements (section 9)."""

from __future__ import annotations

from typing import Any

import numpy as np


def cluster_candidates(emb: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Run HDBSCAN on candidate embeddings; return cluster labels (-1 = noise).

    Raises:
        NotImplementedError: Always — owner implements.
    """
    raise NotImplementedError("TODO(eval): HDBSCAN on top-novelty candidates")


def cluster_purity(
    cluster_labels: np.ndarray,
    true_labels: np.ndarray,
) -> dict[str, float]:
    """Compute purity per hidden class from cluster assignments.

    Raises:
        NotImplementedError: Always — owner implements.
    """
    raise NotImplementedError("TODO(eval): per-hidden-class cluster purity")
