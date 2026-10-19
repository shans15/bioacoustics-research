"""Evaluation contract: metrics run end-to-end; perfect embeddings -> AUROC 1.0.

Stubs, so EXPECTED TO FAIL until implemented. Run with ``pytest -m stage3``.
"""

from __future__ import annotations

import numpy as np
import pytest

from dislib.eval import embeddings as emb_io
from dislib.eval import run_eval

pytestmark = pytest.mark.stage3


def test_alignment_check_passes_for_aligned_ids(synthetic_windows, random_embeddings):
    """check_alignment accepts embeddings whose ids match the window table."""
    window_id, _emb = random_embeddings
    emb_io.check_alignment(window_id, synthetic_windows)  # should not raise


def test_alignment_check_fails_for_misaligned_ids(synthetic_windows, random_embeddings):
    """check_alignment rejects a reordered/missing id set."""
    window_id, _emb = random_embeddings
    shuffled = window_id[::-1]
    with pytest.raises((AssertionError, ValueError)):
        emb_io.check_alignment(shuffled, synthetic_windows)


def test_embeddings_roundtrip(tmp_path, random_embeddings):
    """write_embeddings then read_embeddings returns the same arrays."""
    window_id, emb = random_embeddings
    path = tmp_path / "x.npz"
    emb_io.write_embeddings(path, window_id, emb, {"encoder": "test"})
    rid, remb, meta = emb_io.read_embeddings(path)
    assert list(rid) == list(window_id)
    assert np.allclose(remb, emb)
    assert meta["encoder"] == "test"


def test_metrics_run_end_to_end(tmp_path, synthetic_windows, random_embeddings):
    """evaluate() returns a metrics dict for random embeddings."""
    window_id, emb = random_embeddings
    win_path = tmp_path / "windows.parquet"
    synthetic_windows.to_parquet(win_path)
    emb_path = tmp_path / "rand.npz"
    emb_io.write_embeddings(emb_path, window_id, emb, {"encoder": "rand"})

    cfg = {"knn": {"k": 2}, "metrics": ["novelty_auroc_near"],
           "site_correction": {"per_deployment_mean_subtraction": False}}
    metrics = run_eval.evaluate(emb_path, win_path, cfg)
    assert isinstance(metrics, dict)


def test_perfect_embeddings_give_auroc_one(tmp_path, synthetic_windows):
    """Perfectly separable embeddings yield novelty AUROC 1.0."""
    # Hidden rows placed far from known rows -> perfect novelty separation.
    df = synthetic_windows
    emb = np.where(df["is_hidden"].to_numpy()[:, None], 100.0, 0.0).astype(np.float32)
    emb = np.repeat(emb, 8, axis=1)
    window_id = df["window_id"].to_numpy().astype(str)

    win_path = tmp_path / "windows.parquet"
    df.to_parquet(win_path)
    emb_path = tmp_path / "perfect.npz"
    emb_io.write_embeddings(emb_path, window_id, emb, {"encoder": "perfect"})

    cfg = {"knn": {"k": 1}, "metrics": ["novelty_auroc_near", "novelty_auroc_far"],
           "site_correction": {"per_deployment_mean_subtraction": False}}
    metrics = run_eval.evaluate(emb_path, win_path, cfg)
    assert metrics["novelty_auroc_near"] == pytest.approx(1.0)
