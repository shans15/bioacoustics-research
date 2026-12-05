"""Discovery curve tests: windows-ranked and clusters-ranked curves.

All tests are marked ``stage3`` and are expected to fail until
``dislib.eval.discovery.discovery_curve`` is implemented.
"""

from __future__ import annotations

import numpy as np
import pytest

from dislib.eval.discovery import discovery_curve

pytestmark = pytest.mark.stage3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _simple_inputs(n: int = 10, n_hidden: int = 3, seed: int = 42):
    """Return (scores, is_hidden, hidden_class) for N windows.

    Hidden windows have the LOWEST novelty scores so that they are found last.
    Useful for structure tests that don't need a specific ordering.
    """
    rng = np.random.default_rng(seed)
    scores = rng.random(n).astype(np.float64)
    is_hidden = np.zeros(n, dtype=bool)
    is_hidden[:n_hidden] = True
    hidden_class = np.where(is_hidden, "KW_OKW", "")
    return scores, is_hidden, hidden_class


def _perfect_inputs():
    """10 windows: 3 hidden with top-3 novelty scores, 7 known with lower scores.

    Hidden scores: [0.9, 0.8, 0.7]  (indices 0, 1, 2)
    Known  scores: [0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1]  (indices 3..9)

    After sorting descending: idx 0 (0.9), 1 (0.8), 2 (0.7), 3 (0.6), ...
    windows_ranked[:3] must be [1/3, 2/3, 1.0].
    """
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1])
    is_hidden = np.array([True, True, True, False, False, False, False, False, False, False])
    hidden_class = np.where(is_hidden, "KW_OKW", "")
    return scores, is_hidden, hidden_class


# ---------------------------------------------------------------------------
# windows_ranked tests
# ---------------------------------------------------------------------------

@pytest.mark.stage3
def test_discovery_curve_returns_windows_ranked_key():
    """Return dict always contains the 'windows_ranked' key."""
    scores, is_hidden, hidden_class = _simple_inputs()
    result = discovery_curve(scores, is_hidden, hidden_class)
    assert "windows_ranked" in result


@pytest.mark.stage3
def test_discovery_curve_windows_ranked_length_equals_n_windows():
    """windows_ranked length equals the total number of windows (N)."""
    n = 15
    scores, is_hidden, hidden_class = _simple_inputs(n=n, n_hidden=4)
    result = discovery_curve(scores, is_hidden, hidden_class)
    assert len(result["windows_ranked"]) == n


@pytest.mark.stage3
def test_discovery_curve_windows_ranked_is_nondecreasing():
    """Reviewing more windows can only find more hidden windows; curve is non-decreasing."""
    scores, is_hidden, hidden_class = _simple_inputs()
    curve = discovery_curve(scores, is_hidden, hidden_class)["windows_ranked"]
    diffs = np.diff(curve)
    assert np.all(diffs >= 0), f"Curve decreases at some point: diffs={diffs}"


@pytest.mark.stage3
def test_discovery_curve_windows_ranked_ends_at_one():
    """After reviewing all windows the fraction of hidden found must be 1.0."""
    scores, is_hidden, hidden_class = _simple_inputs()
    curve = discovery_curve(scores, is_hidden, hidden_class)["windows_ranked"]
    assert curve[-1] == pytest.approx(1.0)


@pytest.mark.stage3
def test_discovery_curve_perfect_scores_find_hidden_first():
    """Hidden windows ranked first => first 3 entries of curve are [1/3, 2/3, 1.0]."""
    scores, is_hidden, hidden_class = _perfect_inputs()
    curve = discovery_curve(scores, is_hidden, hidden_class)["windows_ranked"]
    expected = [1 / 3, 2 / 3, 1.0]
    assert curve[:3] == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# clusters_ranked tests
# ---------------------------------------------------------------------------

@pytest.mark.stage3
def test_discovery_curve_no_clusters_ranked_without_cluster_labels():
    """'clusters_ranked' must NOT be in the result when cluster_labels is None."""
    scores, is_hidden, hidden_class = _simple_inputs()
    result = discovery_curve(scores, is_hidden, hidden_class, cluster_labels=None)
    assert "clusters_ranked" not in result


@pytest.mark.stage3
def test_discovery_curve_clusters_ranked_present_with_cluster_labels():
    """'clusters_ranked' IS in result when cluster_labels are provided."""
    scores, is_hidden, hidden_class = _simple_inputs(n=10, n_hidden=3)
    # 3 clusters (0, 1, 2) + 2 noise windows (-1)
    cluster_labels = np.array([0, 0, 0, 1, 1, 2, 2, 2, -1, -1])
    result = discovery_curve(scores, is_hidden, hidden_class, cluster_labels=cluster_labels)
    assert "clusters_ranked" in result


@pytest.mark.stage3
def test_discovery_curve_clusters_ranked_nondecreasing():
    """clusters_ranked curve must be non-decreasing."""
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1])
    is_hidden = np.array([True, True, False, False, True, False, False, False, False, False])
    hidden_class = np.where(is_hidden, "KW_OKW", "")
    # Cluster 0 has highest max score (0.9), cluster 2 next (0.5), cluster 1 lowest (0.3)
    cluster_labels = np.array([0, 0, 1, 1, 2, 2, 2, -1, -1, -1])
    result = discovery_curve(scores, is_hidden, hidden_class, cluster_labels=cluster_labels)
    curve = result["clusters_ranked"]
    diffs = np.diff(curve)
    assert np.all(diffs >= 0), f"clusters_ranked decreases: diffs={diffs}"
