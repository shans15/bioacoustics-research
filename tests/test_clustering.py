"""Tests for src/dislib/eval/clustering.py.

All tests are marked stage3. Run with:
    pytest tests/test_clustering.py -m stage3 --tb=short -q
"""

from __future__ import annotations

import numpy as np
import pytest

from dislib.eval.clustering import cluster_candidates, cluster_purity


# ---------------------------------------------------------------------------
# cluster_candidates
# ---------------------------------------------------------------------------


@pytest.mark.stage3
def test_cluster_candidates_returns_integer_array() -> None:
    """cluster_candidates must return an integer-dtype ndarray."""
    rng = np.random.default_rng(42)
    emb = rng.standard_normal((30, 8)).astype(np.float32)
    cfg: dict = {"hdbscan": {"min_cluster_size": 5, "min_samples": 3}}
    labels = cluster_candidates(emb, cfg)
    assert isinstance(labels, np.ndarray)
    assert np.issubdtype(labels.dtype, np.integer)


@pytest.mark.stage3
def test_cluster_candidates_output_length_matches_input() -> None:
    """Output label array must have the same length as the input embedding."""
    rng = np.random.default_rng(1)
    emb = rng.standard_normal((50, 16)).astype(np.float32)
    cfg: dict = {"hdbscan": {"min_cluster_size": 5, "min_samples": 3}}
    labels = cluster_candidates(emb, cfg)
    assert len(labels) == len(emb)


@pytest.mark.stage3
def test_cluster_candidates_noise_label_is_minus_one() -> None:
    """Every label must be -1 (noise) or >= 0 (a valid cluster id)."""
    rng = np.random.default_rng(2)
    emb = rng.standard_normal((40, 8)).astype(np.float32)
    cfg: dict = {"hdbscan": {"min_cluster_size": 5, "min_samples": 3}}
    labels = cluster_candidates(emb, cfg)
    assert np.all((labels == -1) | (labels >= 0))


@pytest.mark.stage3
def test_cluster_candidates_well_separated_clusters_found() -> None:
    """Three clearly separated Gaussian blobs should produce at least 2 clusters.

    Uses min_cluster_size=5 (not the production default of 25) because each blob
    has only 20 points. The production value of 25 would require blobs of >= 50
    points to reliably find clusters.
    """
    rng = np.random.default_rng(0)
    # 3 blobs, 20 points each, centers 20 units apart
    centers = np.array([[0.0, 0.0], [20.0, 0.0], [0.0, 20.0]])
    blobs = [rng.standard_normal((20, 2)) + c for c in centers]
    emb = np.vstack(blobs).astype(np.float32)
    cfg = {"hdbscan": {"min_cluster_size": 5, "min_samples": 3}}
    labels = cluster_candidates(emb, cfg)
    n_clusters = len(set(labels.tolist()) - {-1})
    assert n_clusters >= 2, f"Expected >= 2 clusters, got {n_clusters}"


@pytest.mark.stage3
def test_cluster_candidates_min_cluster_size_is_forwarded() -> None:
    """min_cluster_size must be passed through to HDBSCAN.

    When min_cluster_size > len(emb), every point must be classified as noise
    (-1). If the parameter were silently ignored, clusters would still form.
    Uses min_samples=1 to avoid sklearn rejecting min_samples > N.
    """
    rng = np.random.default_rng(7)
    # Tight single Gaussian blob — easy to cluster normally
    emb = rng.standard_normal((30, 4)).astype(np.float32)
    # min_cluster_size larger than the entire dataset → must yield all noise
    cfg = {"hdbscan": {"min_cluster_size": 100, "min_samples": 1}}
    with pytest.warns(UserWarning, match="all.*noise"):
        labels = cluster_candidates(emb, cfg)
    assert np.all(labels == -1), "Expected all labels to be -1 when min_cluster_size > N"


# ---------------------------------------------------------------------------
# cluster_purity
# ---------------------------------------------------------------------------


@pytest.mark.stage3
def test_cluster_purity_pure_clusters_give_purity_one() -> None:
    """When each cluster contains only one class, purity and dominant_label are set."""
    cluster_labels = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    true_labels = np.array(
        [
            "killer_whale",
            "killer_whale",
            "killer_whale",
            "humpback",
            "humpback",
            "humpback",
            "dolphin",
            "dolphin",
            "dolphin",
        ]
    )
    result = cluster_purity(cluster_labels, true_labels)
    assert set(result.keys()) == {"0", "1", "2"}
    assert result["0"]["purity"] == pytest.approx(1.0)
    assert result["0"]["dominant_label"] == "killer_whale"
    assert result["1"]["purity"] == pytest.approx(1.0)
    assert result["1"]["dominant_label"] == "humpback"
    assert result["2"]["purity"] == pytest.approx(1.0)
    assert result["2"]["dominant_label"] == "dolphin"


@pytest.mark.stage3
def test_cluster_purity_mixed_cluster_gives_fractional_purity() -> None:
    """3 of class A + 1 of class B in one cluster → purity = 0.75, dominant = A."""
    cluster_labels = np.array([0, 0, 0, 0])
    true_labels = np.array(["A", "A", "A", "B"])
    result = cluster_purity(cluster_labels, true_labels)
    assert "0" in result
    assert result["0"]["purity"] == pytest.approx(0.75)
    assert result["0"]["dominant_label"] == "A"


@pytest.mark.stage3
def test_cluster_purity_ignores_noise_label() -> None:
    """Rows with cluster label -1 must be excluded from purity computation."""
    # cluster 0: 2×A, 1×B → purity = 2/3, dominant = A
    # noise rows (-1): various classes, should not count
    cluster_labels = np.array([-1, 0, 0, 0, -1])
    true_labels = np.array(["X", "A", "A", "B", "A"])
    result = cluster_purity(cluster_labels, true_labels)
    assert set(result.keys()) == {"0"}
    assert result["0"]["purity"] == pytest.approx(2 / 3)
    assert result["0"]["dominant_label"] == "A"


@pytest.mark.stage3
def test_cluster_purity_empty_when_all_noise() -> None:
    """When all labels are -1 (noise), the result must be an empty dict."""
    cluster_labels = np.array([-1, -1, -1])
    true_labels = np.array(["A", "B", "C"])
    result = cluster_purity(cluster_labels, true_labels)
    assert result == {}


@pytest.mark.stage3
def test_cluster_purity_end_to_end_with_cluster_candidates() -> None:
    """cluster_candidates output fed to cluster_purity gives >= 0.9 purity.

    Uses two tight, well-separated hidden-class blobs (40 pts each) with
    min_cluster_size=10. The dominant label for each recovered cluster must
    match one of the two hidden classes, and purity must be high.
    """
    rng = np.random.default_rng(99)
    centers = np.array([[0.0, 0.0, 0.0, 0.0], [30.0, 0.0, 0.0, 0.0]])
    class_names = ["KW_OKW", "UndBio"]
    blobs = [rng.standard_normal((40, 4)) * 0.5 + c for c in centers]
    emb = np.vstack(blobs).astype(np.float32)
    true_labels = np.array(class_names[0:1] * 40 + class_names[1:2] * 40)

    cfg = {"hdbscan": {"min_cluster_size": 10, "min_samples": 5}}
    labels = cluster_candidates(emb, cfg)
    result = cluster_purity(labels, true_labels)

    # At least one cluster must be found
    assert len(result) >= 1, "Expected at least 1 cluster from well-separated blobs"

    # Every recovered cluster must be highly pure
    for cid, info in result.items():
        assert info["purity"] >= 0.9, (
            f"Cluster {cid} purity {info['purity']:.3f} < 0.9; "
            f"dominant_label={info['dominant_label']!r}"
        )

    # The dominant labels across all clusters must include the hidden-class names
    dominant_labels = {info["dominant_label"] for info in result.values()}
    assert dominant_labels <= set(class_names), (
        f"Unexpected dominant labels: {dominant_labels - set(class_names)}"
    )
