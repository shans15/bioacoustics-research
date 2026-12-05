"""HDBSCAN clustering of top-novelty windows + purity."""

from __future__ import annotations

import warnings
from collections import Counter
from typing import Any

import numpy as np
from sklearn.cluster import HDBSCAN

# Production defaults must match configs/eval.yaml hdbscan block.
_DEFAULT_MIN_CLUSTER_SIZE = 25
_DEFAULT_MIN_SAMPLES = 10
_DEFAULT_METRIC = "euclidean"


def cluster_candidates(emb: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Run HDBSCAN on candidate embeddings; return cluster labels (-1 = noise).

    Args:
        emb: Float array of shape (N, D) — the embeddings to cluster.
        cfg: Config dict. Reads ``cfg["hdbscan"]`` for HDBSCAN hyperparameters:
            - ``min_cluster_size`` (int, default 25 — matches eval.yaml)
            - ``min_samples`` (int, default 10 — matches eval.yaml)
            - ``metric`` (str, default "euclidean")

    Returns:
        Integer array of shape (N,) with cluster ids. -1 means noise (not
        assigned to any cluster). Valid cluster ids are >= 0.

    Warns:
        UserWarning: If all returned labels are -1 (all points classified as
            noise). This can indicate that ``min_cluster_size`` is too large
            for the candidate pool — check that ``len(emb)`` is at least
            ``2 * min_cluster_size``.
    """
    hdbscan_cfg: dict[str, Any] = cfg.get("hdbscan", {})
    min_cluster_size: int = int(hdbscan_cfg.get("min_cluster_size", _DEFAULT_MIN_CLUSTER_SIZE))
    min_samples: int = int(hdbscan_cfg.get("min_samples", _DEFAULT_MIN_SAMPLES))
    metric: str = str(hdbscan_cfg.get("metric", _DEFAULT_METRIC))

    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric=metric,
    )
    labels: np.ndarray = clusterer.fit_predict(emb)
    result = labels.astype(np.intp)

    if np.all(result == -1):
        warnings.warn(
            f"cluster_candidates: all {len(emb)} points classified as noise (-1). "
            f"min_cluster_size={min_cluster_size}. "
            "Check that the candidate pool is large enough (>= 2 * min_cluster_size) "
            "and that embeddings are sufficiently structured.",
            UserWarning,
            stacklevel=2,
        )

    return result


def cluster_purity(
    cluster_labels: np.ndarray,
    true_labels: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Compute purity per cluster, excluding noise points.

    For each unique cluster id c (excluding -1), purity is defined as the
    fraction of rows in cluster c whose true_label matches the most common
    true_label in that cluster::

        purity(c) = max_count(true_labels[cluster_labels == c]) / |c|

    Args:
        cluster_labels: Integer array of shape (N,) with HDBSCAN output labels.
            -1 denotes noise and is excluded from all computations.
        true_labels: String array of shape (N,) with ground-truth class names.
            May be hidden-class names (e.g. ``"KW_OKW"``, ``"UndBio"``) or
            known-class names — both are valid inputs. Known-class windows that
            appear in the candidate pool will reduce purity if they contaminate
            an otherwise hidden-class cluster; this is intentional and allows
            contamination measurement. Must be the same length as
            ``cluster_labels``.

    Returns:
        Dict mapping ``str(cluster_id)`` → ``{"purity": float, "dominant_label": str}``.
        ``purity`` is in [0, 1]; ``dominant_label`` is the most common true_label
        in that cluster (the class the cluster is "about").
        Empty dict when all cluster_labels are -1 (all noise).
    """
    result: dict[str, dict[str, Any]] = {}

    cluster_labels = np.asarray(cluster_labels)
    true_labels = np.asarray(true_labels)

    unique_clusters = np.unique(cluster_labels)
    for cid in unique_clusters:
        if cid == -1:
            continue  # skip noise
        mask = cluster_labels == cid
        labels_in_cluster = true_labels[mask]
        counter = Counter(labels_in_cluster)
        dominant_label, most_common_count = counter.most_common(1)[0]
        purity = most_common_count / len(labels_in_cluster)
        result[str(cid)] = {"purity": purity, "dominant_label": str(dominant_label)}

    return result
