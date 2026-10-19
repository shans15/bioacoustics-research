"""Discovery curve: expert decisions to find each hidden class. Owner implements.

Clusters-ranked vs windows-ranked (CLAUDE.md section 8).
"""

from __future__ import annotations

import numpy as np


def discovery_curve(
    novelty_scores: np.ndarray,
    is_hidden: np.ndarray,
    hidden_class: np.ndarray,
    cluster_labels: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute discovery curves (expert decisions to find each hidden class).

    Args:
        novelty_scores: Per-window novelty scores.
        is_hidden: Boolean mask of hidden-class windows.
        hidden_class: Per-window hidden-class label (for per-class curves).
        cluster_labels: Optional HDBSCAN labels, enabling the clusters-ranked curve.

    Returns:
        Dict with ``windows_ranked`` and (if clusters given) ``clusters_ranked``
        curves.

    Raises:
        NotImplementedError: Always — owner implements.
    """
    raise NotImplementedError("TODO(eval): discovery curve (clusters- vs windows-ranked)")
