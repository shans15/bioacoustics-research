"""The one evaluation entry point (CLAUDE.md section 2.2, section 8).

``evaluate()`` takes any embeddings file whose rows align with the window table and
returns the full metrics table. Every encoder (Perch, SimCLR, bio/site) goes through
this exact code.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from dislib.eval import embeddings as emb_io
from dislib.eval.novelty import knn_distance_scores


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

    _novelty_metrics = {"novelty_auroc_near", "novelty_auroc_far", "fpr_at_95tpr"}
    if _novelty_metrics & set(metrics_to_compute):
        result.update(_compute_novelty_metrics(windows, emb, cfg, metrics_to_compute))

    # Remaining metrics — stubs (owner implements clustering/probes/discovery)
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
    """Compute kNN-based novelty AUROC (near/far) and FPR@95TPR."""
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
