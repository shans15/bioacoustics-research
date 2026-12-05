"""Discovery curve: expert decisions to find each hidden class.

Clusters-ranked vs windows-ranked (CLAUDE.md section 8).

A discovery curve answers: "If an expert reviews windows in order of decreasing
novelty score, what fraction of each hidden class have they found after reviewing
k windows?"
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
        novelty_scores: float array [N] — higher = more novel.
        is_hidden: bool array [N] — True if this window belongs to a hidden class.
        hidden_class: str array [N] — class label per window (meaningful only
            where is_hidden=True).
        cluster_labels: optional int array [N] — HDBSCAN labels (-1=noise); if
            given, enables the clusters-ranked curve.

    Returns:
        Dict with:

        * ``"windows_ranked"``: float array [N] where entry k = fraction of all
          hidden-class windows found after reviewing the top-(k+1) windows by
          novelty score.
        * ``"clusters_ranked"`` (only when *cluster_labels* is provided): float
          array [C] (C = number of unique non-noise clusters) where entry k =
          fraction of all hidden-class windows found after reviewing the top-(k+1)
          clusters, each ranked by its max novelty score.

    Note:
        ``hidden_class`` is accepted for future per-class breakdown but is not
        used in the aggregated curve returned here.
    """
    novelty_scores = np.asarray(novelty_scores, dtype=float)
    is_hidden = np.asarray(is_hidden, dtype=bool)
    n = len(novelty_scores)
    total_hidden = int(is_hidden.sum())

    # ------------------------------------------------------------------
    # windows_ranked
    # ------------------------------------------------------------------
    # Sort indices by novelty score descending (highest novelty reviewed first).
    sorted_idx = np.argsort(novelty_scores)[::-1]
    # Cumulative count of hidden windows seen as we walk through sorted order.
    cumulative_hidden = np.cumsum(is_hidden[sorted_idx].astype(float))
    windows_ranked = cumulative_hidden / total_hidden  # fraction in [0, 1]

    result: dict[str, np.ndarray] = {"windows_ranked": windows_ranked}

    # ------------------------------------------------------------------
    # clusters_ranked (optional)
    # ------------------------------------------------------------------
    if cluster_labels is not None:
        cluster_labels = np.asarray(cluster_labels, dtype=int)
        unique_clusters = np.unique(cluster_labels)
        # Drop noise label (-1).
        unique_clusters = unique_clusters[unique_clusters != -1]

        if len(unique_clusters) == 0:
            # No real clusters — return an empty curve so the key is present.
            result["clusters_ranked"] = np.empty(0, dtype=float)
            return result

        # Score each cluster by the max novelty score of its member windows.
        cluster_scores = np.array(
            [novelty_scores[cluster_labels == c].max() for c in unique_clusters]
        )
        # Sort clusters by score descending.
        cluster_order = np.argsort(cluster_scores)[::-1]
        sorted_clusters = unique_clusters[cluster_order]

        # Walk through clusters; at each step tally how many hidden windows have
        # been revealed (reviewing a cluster = reviewing ALL windows in it).
        cumulative = 0.0
        clusters_ranked = np.empty(len(sorted_clusters), dtype=float)
        for i, c in enumerate(sorted_clusters):
            mask = cluster_labels == c
            cumulative += float(is_hidden[mask].sum())
            clusters_ranked[i] = cumulative / total_hidden

        result["clusters_ranked"] = clusters_ranked

    return result
