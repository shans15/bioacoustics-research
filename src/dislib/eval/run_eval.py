"""The one evaluation entry point (CLAUDE.md section 2.2, section 8).

``evaluate()`` takes any embeddings file whose rows align with the window table and
returns the full metrics table. Every encoder (Perch, SimCLR, bio/site) goes through
this exact code.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

log = logging.getLogger(__name__)

from dislib.eval import embeddings as emb_io
from dislib.eval.clustering import cluster_candidates, cluster_purity
from dislib.eval.discovery import discovery_curve
from dislib.eval.novelty import knn_distance_scores
from dislib.eval.probes import provider_leakage, species_probe_f1


def evaluate(
    embeddings_path: str | Path,
    windows_path: str | Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute the full metrics table for one embeddings file.

    Steps: read embeddings; assert alignment against the window table; apply optional
    per-deployment mean subtraction (baselines); compute every metric in
    ``cfg['metrics']``: novelty AUROC near/far, FPR@95TPR, cluster purity,
    held-out-provider F1, provider leakage, species-from-site, discovery curve
    (CLAUDE.md section 8).

    Args:
        embeddings_path: Path to a ``data/embeddings/<name>.npz`` file.
        windows_path: Path to the frozen ``windows.parquet``.
        cfg: The resolved ``eval.yaml`` config (or a subset for tests).

    Returns:
        A metrics dict suitable for :func:`dislib.eval.report.write_results`.
    """
    windows = pd.read_parquet(windows_path)
    window_id, emb, _meta = emb_io.read_embeddings(embeddings_path)
    emb_io.check_alignment(window_id, windows)

    emb = emb.copy().astype(np.float64)

    if cfg.get("site_correction", {}).get("per_deployment_mean_subtraction", False):
        for dep in windows["deployment"].unique():
            mask = (windows["deployment"] == dep).to_numpy()
            emb[mask] -= emb[mask].mean(axis=0)

    metrics_to_compute: list[str] = cfg.get("metrics", [])
    result: dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # Shared test-split variables: computed once, reused by novelty + downstream
    # -------------------------------------------------------------------------
    _needs_test = {
        "novelty_auroc_near",
        "novelty_auroc_far",
        "fpr_at_95tpr",
        "cluster_purity",
        "discovery_curve",
    }
    test_emb: np.ndarray | None = None
    test_windows: pd.DataFrame | None = None
    scores: np.ndarray | None = None

    if _needs_test & set(metrics_to_compute):
        train_mask = (
            (windows["split"] == "train")
            & ~windows["is_hidden"]
            & ~windows["is_heldout_provider"]
        ).to_numpy()
        test_mask = (windows["split"] == "test").to_numpy()

        train_emb = emb[train_mask]
        test_emb = emb[test_mask]
        test_windows = windows[test_mask].reset_index(drop=True)

        k = cfg.get("knn", {}).get("k", 20)
        scores = knn_distance_scores(
            train_emb.astype(np.float32),
            test_emb.astype(np.float32),
            k=k,
        )

    # -------------------------------------------------------------------------
    # Novelty AUROC near / far + FPR@95TPR
    # -------------------------------------------------------------------------
    _novelty_metrics = {"novelty_auroc_near", "novelty_auroc_far", "fpr_at_95tpr"}
    if _novelty_metrics & set(metrics_to_compute):
        assert test_windows is not None and scores is not None
        novelty_cfg = cfg.get("novelty", {})
        near_class: str | None = novelty_cfg.get("near_class")
        far_class: str | None = novelty_cfg.get("far_class")

        if "novelty_auroc_near" in metrics_to_compute:
            result["novelty_auroc_near"] = _auroc_hidden_vs_known(
                test_windows, scores, hidden_label=near_class
            )

        if "novelty_auroc_far" in metrics_to_compute:
            result["novelty_auroc_far"] = _auroc_hidden_vs_known(
                test_windows, scores, hidden_label=far_class, exclude_near=near_class
            )

        if "fpr_at_95tpr" in metrics_to_compute:
            result["fpr_at_95tpr"] = math.nan  # TODO(stage8): implement FPR@95TPR

    # -------------------------------------------------------------------------
    # Cluster purity (HDBSCAN on test embeddings)
    # -------------------------------------------------------------------------
    cluster_labels: np.ndarray | None = None  # reused for discovery_curve
    if "cluster_purity" in metrics_to_compute:
        assert test_emb is not None and test_windows is not None
        cluster_labels = cluster_candidates(test_emb, cfg)
        purity_by_cluster = cluster_purity(cluster_labels, test_windows["label"].to_numpy())
        # Map cluster → hidden-class purities: for each cluster whose dominant_label
        # matches a class, keep the max purity for that class (a hidden class may span
        # multiple clusters).
        purity_by_class: dict[str, float] = {}
        for cid_info in purity_by_cluster.values():
            cls = cid_info["dominant_label"]
            p = float(cid_info["purity"])
            if cls not in purity_by_class or p > purity_by_class[cls]:
                purity_by_class[cls] = p
        result["cluster_purity"] = purity_by_class  # dict[str, float]

    # -------------------------------------------------------------------------
    # Species probe F1 + heldout provider F1
    # -------------------------------------------------------------------------
    if "heldout_provider_f1" in metrics_to_compute:
        train_mask_probe = (
            (windows["split"] == "train")
            & ~windows["is_hidden"]
            & ~windows["is_heldout_provider"]
        ).to_numpy()
        seen_test_mask = (
            (windows["split"] == "test")
            & ~windows["is_heldout_provider"]
            & ~windows["is_hidden"]
        ).to_numpy()
        heldout_test_mask = (
            (windows["split"] == "test")
            & windows["is_heldout_provider"]
            & ~windows["is_hidden"]
        ).to_numpy()

        # Drop heldout test windows whose labels never appear in train —
        # the probe can't score them (KW_SAR is UAF_NGOS-only, for example).
        train_labels = set(windows["label"].to_numpy()[train_mask_probe])
        heldout_labels_all = windows["label"].to_numpy()[heldout_test_mask]
        known_heldout_mask = np.isin(heldout_labels_all, list(train_labels))
        dropped = set(heldout_labels_all[~known_heldout_mask])
        if dropped:
            log.warning(
                "heldout_provider_f1: dropping %d windows with labels unseen in train: %s",
                (~known_heldout_mask).sum(), sorted(dropped),
            )
        heldout_emb_filtered = emb[heldout_test_mask][known_heldout_mask]
        heldout_labels_filtered = heldout_labels_all[known_heldout_mask]

        if (
            train_mask_probe.sum() > 0
            and seen_test_mask.sum() > 0
            and known_heldout_mask.sum() > 0
        ):
            try:
                f1_result = species_probe_f1(
                    emb[train_mask_probe],
                    windows["label"].to_numpy()[train_mask_probe],
                    emb[seen_test_mask],
                    windows["label"].to_numpy()[seen_test_mask],
                    heldout_emb_filtered,
                    heldout_labels_filtered,
                    cfg,
                )
                result["heldout_provider_f1"] = f1_result
            except ValueError:
                result["heldout_provider_f1"] = math.nan
        else:
            result["heldout_provider_f1"] = math.nan

    # -------------------------------------------------------------------------
    # Provider leakage (3-fold CV predicting provider from embedding)
    # -------------------------------------------------------------------------
    if "provider_leakage" in metrics_to_compute:
        non_hidden_mask = (~windows["is_hidden"]).to_numpy()
        if non_hidden_mask.sum() > 0:
            try:
                result["provider_leakage"] = provider_leakage(
                    emb[non_hidden_mask],
                    windows["provider"].to_numpy()[non_hidden_mask],
                    cfg,
                )
            except ValueError:
                result["provider_leakage"] = math.nan
        else:
            result["provider_leakage"] = math.nan

    # -------------------------------------------------------------------------
    # Species from site (only meaningful for h_site embeddings)
    # -------------------------------------------------------------------------
    if "species_from_site" in metrics_to_compute:
        # Only meaningful for h_site embeddings; caller must pass the site embedding.
        # We cannot determine here which embedding type was passed, so return NaN and
        # let the caller invoke species_from_site() directly for h_site runs.
        result["species_from_site"] = math.nan

    # -------------------------------------------------------------------------
    # Discovery curve → AUC scalars per class
    # -------------------------------------------------------------------------
    if "discovery_curve" in metrics_to_compute:
        assert test_windows is not None and scores is not None
        test_is_hidden = test_windows["is_hidden"].to_numpy()
        test_hidden_class = np.where(
            test_is_hidden,
            test_windows["label"].to_numpy(),
            "",  # non-hidden rows get empty string (ignored by discovery_curve)
        )

        if test_is_hidden.sum() > 0:
            try:
                disc = discovery_curve(
                    scores,
                    test_is_hidden,
                    test_hidden_class,
                    cluster_labels if cluster_labels is not None else None,
                )
                # Compute AUC for each key; store scalars (not arrays) so report.py
                # can include them in the results table without TypeError.
                disc_auc: dict[str, float] = {}
                for cls_key, curves in disc.items():
                    wr = curves["windows_ranked"]
                    if len(wr) > 0:
                        disc_auc[cls_key] = float(np.trapezoid(wr) / len(wr))
                result["discovery_curve_auc"] = disc_auc  # dict keyed "all", "KW_OKW", etc.
            except ValueError:
                result["discovery_curve_auc"] = math.nan
        else:
            result["discovery_curve_auc"] = math.nan

    # -------------------------------------------------------------------------
    # Fill any remaining requested metrics with NaN (future stubs)
    # -------------------------------------------------------------------------
    for m in metrics_to_compute:
        if m not in result:
            result[m] = math.nan

    return result


def _compute_novelty_metrics(
    windows: pd.DataFrame,
    emb: np.ndarray,
    cfg: dict[str, Any],
    metrics: list[str],
) -> dict[str, Any]:
    """Compute kNN-based novelty AUROC (near/far) and FPR@95TPR.

    .. deprecated::
        This helper is kept for backward compatibility but is no longer called
        by :func:`evaluate`. Novelty metrics are now computed inline to share
        ``test_emb`` and ``scores`` with the downstream metrics.
    """
    train_mask = (
        (windows["split"] == "train")
        & ~windows["is_hidden"]
        & ~windows["is_heldout_provider"]
    ).to_numpy()
    test_mask = (windows["split"] == "test").to_numpy()

    train_emb = emb[train_mask]
    test_emb = emb[test_mask]
    test_windows = windows[test_mask].reset_index(drop=True)

    k = cfg.get("knn", {}).get("k", 20)
    scores = knn_distance_scores(train_emb.astype(np.float32), test_emb.astype(np.float32), k=k)

    novelty_cfg = cfg.get("novelty", {})
    near_class: str | None = novelty_cfg.get("near_class")
    far_class: str | None = novelty_cfg.get("far_class")

    result: dict[str, Any] = {}

    if "novelty_auroc_near" in metrics:
        result["novelty_auroc_near"] = _auroc_hidden_vs_known(
            test_windows, scores, hidden_label=near_class
        )

    if "novelty_auroc_far" in metrics:
        result["novelty_auroc_far"] = _auroc_hidden_vs_known(
            test_windows, scores, hidden_label=far_class, exclude_near=near_class
        )

    if "fpr_at_95tpr" in metrics:
        result["fpr_at_95tpr"] = math.nan  # owner implements

    return result


def _auroc_hidden_vs_known(
    test_windows: pd.DataFrame,
    scores: np.ndarray,
    hidden_label: str | None,
    exclude_near: str | None = None,
) -> float:
    """AUROC of novelty scores: hidden rows as positive, known rows as negative.

    Args:
        test_windows: Test-split rows of the window table (index reset).
        scores: Per-row novelty scores, aligned with test_windows.
        hidden_label: If given, only rows with this label count as hidden
            positive; otherwise all is_hidden rows are positive.
        exclude_near: If given, exclude rows with this label from the
            positives (used to isolate the far hidden class).

    Returns:
        AUROC, or ``nan`` if positives or negatives are absent.
    """
    is_hidden = test_windows["is_hidden"].to_numpy()

    if hidden_label is not None:
        pos_mask = (test_windows["label"] == hidden_label).to_numpy()
    else:
        pos_mask = is_hidden.copy()

    if exclude_near is not None:
        pos_mask = pos_mask & (test_windows["label"] != exclude_near).to_numpy()

    neg_mask = ~is_hidden

    combined = pos_mask | neg_mask
    if pos_mask[combined].sum() == 0 or neg_mask[combined].sum() == 0:
        return math.nan

    y_true = pos_mask[combined].astype(int)
    y_score = scores[combined]
    return float(roc_auc_score(y_true, y_score))
