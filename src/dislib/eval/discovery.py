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
) -> dict[str, dict[str, np.ndarray]]:
    """Compute discovery curves (expert decisions to find each hidden class).

    Args:
        novelty_scores: float array [N] — higher = more novel.
        is_hidden: bool array [N] — True if this window belongs to a hidden class.
        hidden_class: str array [N] — class label per window (meaningful only
            where is_hidden=True).
        cluster_labels: optional int array [N] — HDBSCAN labels (-1=noise); if
            given, enables the clusters-ranked curve.

    Returns:
        Dict keyed by hidden class name (e.g. ``"KW_OKW"``, ``"UndBio"``) plus
        ``"all"`` for the aggregate over all hidden classes.  Each value is itself
        a dict with:

        * ``"windows_ranked"``: float array [N] where entry k = fraction of that
          class's hidden windows found after reviewing the top-(k+1) windows by
          novelty score.  The denominator for each per-class curve is the number
          of hidden windows belonging to that class; for ``"all"`` it is the total
          count of hidden windows.
        * ``"clusters_ranked"`` (only when *cluster_labels* is provided): float
          array [C] (C = number of unique non-noise clusters) where entry k =
          fraction of that class's hidden windows found after reviewing the
          top-(k+1) clusters, each ranked by its max novelty score.  For
          ``"all"``, the denominator is total hidden windows.

    Note:
        AUC = ``np.trapz(windows_ranked) / len(windows_ranked)``; random
        baseline = 0.5.

    Raises:
        ValueError: if no hidden windows exist in total, or if a class label
            appears in *hidden_class* at a position where *is_hidden* is False
            (which would cause a zero denominator for that class).
    """
    novelty_scores = np.asarray(novelty_scores, dtype=float)
    is_hidden = np.asarray(is_hidden, dtype=bool)
    hidden_class = np.asarray(hidden_class, dtype=str)
    n = len(novelty_scores)

    # ------------------------------------------------------------------
    # Guard: aggregate denominator must be > 0
    # ------------------------------------------------------------------
    total_hidden = int(is_hidden.sum())
    if total_hidden == 0:
        raise ValueError(
            "No hidden-class windows found (is_hidden is all False). "
            "discovery_curve requires at least one hidden window."
        )

    # ------------------------------------------------------------------
    # Sort indices by novelty score descending (highest novelty first).
    # ------------------------------------------------------------------
    sorted_idx = np.argsort(novelty_scores)[::-1]
    sorted_is_hidden = is_hidden[sorted_idx]
    sorted_hidden_class = hidden_class[sorted_idx]

    # ------------------------------------------------------------------
    # Determine which per-class curves to compute.
    # Only classes where is_hidden=True are included; a label that appears
    # only on non-hidden windows would produce a zero denominator.
    # ------------------------------------------------------------------
    # Collect classes that actually appear on hidden windows.
    hidden_classes = sorted(set(hidden_class[is_hidden].tolist()))

    # Also check for labels in hidden_class where is_hidden=False — those
    # would indicate a misconfigured call and must raise.
    all_labels_in_col = set(hidden_class[(~is_hidden) & (hidden_class != "")].tolist())
    # A label that appears only on non-hidden rows is a logic error.
    for label in all_labels_in_col:
        if label not in hidden_classes:
            raise ValueError(
                f"No hidden-class windows found for class {label!r}. "
                "discovery_curve requires at least one hidden window per class."
            )

    # ------------------------------------------------------------------
    # Helper: build windows_ranked for a boolean mask over sorted windows.
    # ------------------------------------------------------------------
    def _windows_ranked(sorted_mask: np.ndarray, denom: int) -> np.ndarray:
        cumulative = np.cumsum(sorted_mask.astype(float))
        return cumulative / denom

    # ------------------------------------------------------------------
    # Helper: build clusters_ranked for a boolean mask over all windows.
    # ------------------------------------------------------------------
    def _clusters_ranked(
        mask_all: np.ndarray, denom: int, unique_clusters: np.ndarray
    ) -> np.ndarray:
        if len(unique_clusters) == 0:
            return np.empty(0, dtype=float)
        cluster_scores = np.array(
            [novelty_scores[cluster_labels == c].max() for c in unique_clusters]
        )
        cluster_order = np.argsort(cluster_scores)[::-1]
        sorted_clusters = unique_clusters[cluster_order]
        cumulative = 0.0
        result_arr = np.empty(len(sorted_clusters), dtype=float)
        for i, c in enumerate(sorted_clusters):
            cmask = cluster_labels == c
            cumulative += float(mask_all[cmask].sum())
            result_arr[i] = cumulative / denom
        return result_arr

    # ------------------------------------------------------------------
    # Prepare cluster infrastructure (if provided)
    # ------------------------------------------------------------------
    unique_clusters: np.ndarray | None = None
    if cluster_labels is not None:
        cluster_labels_arr = np.asarray(cluster_labels, dtype=int)
        uc = np.unique(cluster_labels_arr)
        unique_clusters = uc[uc != -1]
    else:
        cluster_labels_arr = None  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # Build aggregate ("all") curve
    # ------------------------------------------------------------------
    all_entry: dict[str, np.ndarray] = {
        "windows_ranked": _windows_ranked(sorted_is_hidden, total_hidden),
    }
    if cluster_labels_arr is not None:
        all_entry["clusters_ranked"] = _clusters_ranked(
            is_hidden, total_hidden, unique_clusters  # type: ignore[arg-type]
        )

    result: dict[str, dict[str, np.ndarray]] = {"all": all_entry}

    # ------------------------------------------------------------------
    # Build per-class curves
    # ------------------------------------------------------------------
    for cls in hidden_classes:
        cls_hidden_mask = is_hidden & (hidden_class == cls)
        cls_total = int(cls_hidden_mask.sum())
        if cls_total == 0:
            raise ValueError(
                f"No hidden-class windows found for class {cls!r}. "
                "discovery_curve requires at least one hidden window per class."
            )

        # sorted mask for this class
        sorted_cls_mask = cls_hidden_mask[sorted_idx]
        cls_entry: dict[str, np.ndarray] = {
            "windows_ranked": _windows_ranked(sorted_cls_mask, cls_total),
        }
        if cluster_labels_arr is not None:
            cls_entry["clusters_ranked"] = _clusters_ranked(
                cls_hidden_mask, cls_total, unique_clusters  # type: ignore[arg-type]
            )
        result[cls] = cls_entry

    return result
