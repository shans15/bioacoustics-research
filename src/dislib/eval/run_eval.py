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
from dislib.eval.probes import provider_leakage, species_from_site, species_probe_f1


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
    windows_full = pd.read_parquet(windows_path)
    window_id, emb, _meta = emb_io.read_embeddings(embeddings_path)
    aligned_idx = emb_io.check_alignment(window_id, windows_full)

    # Subset the window table to only the rows covered by this embeddings file.
    # For full-coverage encoders (SimCLR, BioSite) aligned_idx is 0..N-1 in order.
    # For Perch, it may cover a strict subset (84 DFO_WDLP files absent from GCS).
    windows = windows_full.iloc[aligned_idx].reset_index(drop=True)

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

        boot_cfg = cfg.get("bootstrap", {})
        n_boot = boot_cfg.get("n_boot", 1000)
        boot_seed = boot_cfg.get("seed", 0)

        if "novelty_auroc_near" in metrics_to_compute:
            auroc_near, ci_lo, ci_hi = _auroc_hidden_vs_known(
                test_windows, scores, hidden_label=near_class, n_boot=n_boot, boot_seed=boot_seed
            )
            result["novelty_auroc_near"] = auroc_near
            result["novelty_auroc_near_ci"] = (ci_lo, ci_hi)

        if "novelty_auroc_far" in metrics_to_compute:
            auroc_far, ci_lo, ci_hi = _auroc_hidden_vs_known(
                test_windows, scores, hidden_label=far_class, exclude_near=near_class,
                n_boot=n_boot, boot_seed=boot_seed
            )
            result["novelty_auroc_far"] = auroc_far
            result["novelty_auroc_far_ci"] = (ci_lo, ci_hi)

        if "fpr_at_95tpr" in metrics_to_compute:
            result["fpr_at_95tpr"] = _fpr_at_95tpr(
                test_windows, scores, hidden_label=far_class, exclude_near=near_class
            )
            result["fpr_at_95tpr_near"] = _fpr_at_95tpr(
                test_windows, scores, hidden_label=near_class
            )

    # -------------------------------------------------------------------------
    # Cluster purity (HDBSCAN on hidden-only embeddings)
    # -------------------------------------------------------------------------
    # cluster_labels: full-test-set clustering (None here), used by discovery_curve
    # for the clusters_ranked curve if explicitly requested alongside cluster_purity.
    cluster_labels: np.ndarray | None = None  # reused for discovery_curve
    if "cluster_purity" in metrics_to_compute:
        assert test_emb is not None and test_windows is not None
        # Cluster only hidden rows: novelty discovery measures structure among
        # unknown-class candidates, not the full test set. Clustering the full set
        # lets large known-class clusters dominate and absorbs hidden-class points,
        # inflating purity.
        hidden_mask = test_windows["is_hidden"].to_numpy()
        if hidden_mask.sum() >= 2:
            hidden_emb = test_emb[hidden_mask]
            hidden_labels = test_windows["label"].to_numpy()[hidden_mask]
            cluster_labels_hidden = cluster_candidates(hidden_emb, cfg)
            purity_by_cluster = cluster_purity(cluster_labels_hidden, hidden_labels)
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
        else:
            result["cluster_purity"] = {}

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
    # Collapse guard: a near-collapsed embedding returns majority-class accuracy that
    # looks like a "good low-leakage" result. Warn loudly so the number isn't trusted.
    _emb_std_mean = float(emb.std(axis=0).mean())
    if _emb_std_mean < 1e-4:
        log.warning(
            "Embedding near-collapsed (per-dim std mean=%.2e < 1e-4); "
            "provider_leakage / species_from_site values are unreliable.",
            _emb_std_mean,
        )
    result["embedding_std_mean"] = _emb_std_mean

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
        # Computed for all embeddings: h_site should score LOW (doesn't encode species);
        # h_bio may score higher (encodes species identity). Both are informative.
        non_hidden_mask = (~windows["is_hidden"]).to_numpy()
        if non_hidden_mask.sum() > 0:
            try:
                result["species_from_site"] = species_from_site(
                    emb[non_hidden_mask],
                    windows["label"].to_numpy()[non_hidden_mask],
                    cfg,
                )
            except ValueError:
                result["species_from_site"] = math.nan
        else:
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
                        disc_auc[cls_key] = float(getattr(np, "trapezoid", np.trapz)(wr) / len(wr))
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
        result["novelty_auroc_near"], _, _ = _auroc_hidden_vs_known(
            test_windows, scores, hidden_label=near_class, n_boot=0
        )

    if "novelty_auroc_far" in metrics:
        result["novelty_auroc_far"], _, _ = _auroc_hidden_vs_known(
            test_windows, scores, hidden_label=far_class, exclude_near=near_class, n_boot=0
        )

    if "fpr_at_95tpr" in metrics:
        result["fpr_at_95tpr"] = math.nan  # owner implements

    return result


def _fpr_at_95tpr(
    test_windows: pd.DataFrame,
    scores: np.ndarray,
    hidden_label: str | None,
    exclude_near: str | None = None,
    tpr_target: float = 0.95,
) -> float:
    """FPR at the threshold that achieves ``tpr_target`` TPR on the hidden class.

    Uses the same pos/neg mask logic as :func:`_auroc_hidden_vs_known`.

    Args:
        test_windows: Test-split rows of the window table (index reset).
        scores: Per-row novelty scores, aligned with test_windows.
        hidden_label: If given, only rows with this label count as positives.
        exclude_near: If given, exclude rows with this label from positives.
        tpr_target: TPR level at which to report FPR (default 0.95).

    Returns:
        FPR at ``tpr_target`` TPR, or ``nan`` if positives or negatives are absent.
    """
    is_hidden = test_windows["is_hidden"].to_numpy()
    is_heldout = test_windows["is_heldout_provider"].to_numpy()

    if hidden_label is not None:
        pos_mask = (test_windows["label"] == hidden_label).to_numpy()
    else:
        pos_mask = is_hidden.copy()

    if exclude_near is not None:
        pos_mask = pos_mask & (test_windows["label"] != exclude_near).to_numpy()

    neg_mask = ~is_hidden & ~is_heldout
    combined = pos_mask | neg_mask

    if pos_mask[combined].sum() == 0 or neg_mask[combined].sum() == 0:
        return math.nan

    pos_scores = scores[pos_mask]
    neg_scores = scores[neg_mask]

    # Threshold that achieves tpr_target on positives (percentile of positives)
    threshold = float(np.percentile(pos_scores, (1.0 - tpr_target) * 100))
    fpr = float((neg_scores >= threshold).mean())
    return fpr


def _bootstrap_auroc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap percentile 95% CI for AUROC.

    Args:
        y_true: Binary labels (0/1), already masked to pos+neg rows.
        y_score: Novelty scores aligned with y_true.
        n_boot: Number of bootstrap resamples.
        alpha: Error level (0.05 → 95% CI).
        seed: RNG seed for reproducibility.

    Returns:
        (lower, upper) CI bounds, or (nan, nan) if fewer than 10 valid resamples.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_aurocs: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        ys = y_score[idx]
        if yt.sum() == 0 or yt.sum() == n:
            continue
        boot_aurocs.append(float(roc_auc_score(yt, ys)))
    if len(boot_aurocs) < 10:
        return math.nan, math.nan
    lo = float(np.percentile(boot_aurocs, alpha / 2 * 100))
    hi = float(np.percentile(boot_aurocs, (1.0 - alpha / 2) * 100))
    return lo, hi


def _auroc_hidden_vs_known(
    test_windows: pd.DataFrame,
    scores: np.ndarray,
    hidden_label: str | None,
    exclude_near: str | None = None,
    n_boot: int = 1000,
    boot_seed: int = 0,
) -> tuple[float, float, float]:
    """AUROC of novelty scores: hidden rows as positive, known rows as negative.

    Args:
        test_windows: Test-split rows of the window table (index reset).
        scores: Per-row novelty scores, aligned with test_windows.
        hidden_label: If given, only rows with this label count as hidden
            positive; otherwise all is_hidden rows are positive.
        exclude_near: If given, exclude rows with this label from the
            positives (used to isolate the far hidden class).
        n_boot: Bootstrap resamples for 95% CI (0 to skip).

    Returns:
        (auroc, ci_lo, ci_hi); all nan if positives or negatives are absent.
    """
    is_hidden = test_windows["is_hidden"].to_numpy()

    if hidden_label is not None:
        pos_mask = (test_windows["label"] == hidden_label).to_numpy()
    else:
        pos_mask = is_hidden.copy()

    if exclude_near is not None:
        pos_mask = pos_mask & (test_windows["label"] != exclude_near).to_numpy()

    # Exclude held-out provider rows from negatives: they were never seen during
    # training, so their kNN distances are large and would artificially inflate
    # novelty scores, suppressing AUROC for the hidden classes.
    neg_mask = ~is_hidden & ~test_windows["is_heldout_provider"].to_numpy()

    combined = pos_mask | neg_mask
    if pos_mask[combined].sum() == 0 or neg_mask[combined].sum() == 0:
        return math.nan, math.nan, math.nan

    y_true = pos_mask[combined].astype(int)
    y_score = scores[combined]
    auroc = float(roc_auc_score(y_true, y_score))
    ci_lo, ci_hi = _bootstrap_auroc_ci(y_true, y_score, n_boot=n_boot, seed=boot_seed) if n_boot > 0 else (math.nan, math.nan)
    return auroc, ci_lo, ci_hi
