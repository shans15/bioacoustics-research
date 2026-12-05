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


def _two_class_inputs():
    """12 windows with two hidden classes: KW_OKW (3) and UndBio (2).

    Indices 0-2: KW_OKW hidden, scores 0.95, 0.85, 0.75
    Indices 3-4: UndBio hidden, scores 0.65, 0.55
    Indices 5-11: known, scores 0.45 down to 0.05
    """
    scores = np.array([0.95, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.20, 0.15, 0.10, 0.05])
    is_hidden = np.array([True, True, True, True, True, False, False, False, False, False, False, False])
    hidden_class = np.array(
        ["KW_OKW", "KW_OKW", "KW_OKW", "UndBio", "UndBio", "", "", "", "", "", "", ""]
    )
    return scores, is_hidden, hidden_class


# ---------------------------------------------------------------------------
# windows_ranked tests — updated for new nested structure (Bug 1)
# ---------------------------------------------------------------------------

@pytest.mark.stage3
def test_discovery_curve_returns_all_key():
    """Return dict always contains the 'all' key."""
    scores, is_hidden, hidden_class = _simple_inputs()
    result = discovery_curve(scores, is_hidden, hidden_class)
    assert "all" in result


@pytest.mark.stage3
def test_discovery_curve_returns_per_class_keys():
    """Return dict contains per-class keys for each unique hidden class."""
    scores, is_hidden, hidden_class = _two_class_inputs()
    result = discovery_curve(scores, is_hidden, hidden_class)
    assert "KW_OKW" in result
    assert "UndBio" in result


@pytest.mark.stage3
def test_discovery_curve_returns_windows_ranked_key():
    """result['all'] always contains the 'windows_ranked' key."""
    scores, is_hidden, hidden_class = _simple_inputs()
    result = discovery_curve(scores, is_hidden, hidden_class)
    assert "windows_ranked" in result["all"]


@pytest.mark.stage3
def test_discovery_curve_windows_ranked_length_equals_n_windows():
    """windows_ranked length equals the total number of windows (N)."""
    n = 15
    scores, is_hidden, hidden_class = _simple_inputs(n=n, n_hidden=4)
    result = discovery_curve(scores, is_hidden, hidden_class)
    assert len(result["all"]["windows_ranked"]) == n


@pytest.mark.stage3
def test_discovery_curve_windows_ranked_is_nondecreasing():
    """Reviewing more windows can only find more hidden windows; curve is non-decreasing."""
    scores, is_hidden, hidden_class = _simple_inputs()
    curve = discovery_curve(scores, is_hidden, hidden_class)["all"]["windows_ranked"]
    diffs = np.diff(curve)
    assert np.all(diffs >= 0), f"Curve decreases at some point: diffs={diffs}"


@pytest.mark.stage3
def test_discovery_curve_windows_ranked_ends_at_one():
    """After reviewing all windows the fraction of hidden found must be 1.0."""
    scores, is_hidden, hidden_class = _simple_inputs()
    curve = discovery_curve(scores, is_hidden, hidden_class)["all"]["windows_ranked"]
    assert curve[-1] == pytest.approx(1.0)


@pytest.mark.stage3
def test_discovery_curve_perfect_scores_find_hidden_first():
    """Hidden windows ranked first => first 3 entries of curve are [1/3, 2/3, 1.0]."""
    scores, is_hidden, hidden_class = _perfect_inputs()
    curve = discovery_curve(scores, is_hidden, hidden_class)["all"]["windows_ranked"]
    expected = [1 / 3, 2 / 3, 1.0]
    assert curve[:3] == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# clusters_ranked tests — updated for new nested structure (Bug 1)
# ---------------------------------------------------------------------------

@pytest.mark.stage3
def test_discovery_curve_no_clusters_ranked_without_cluster_labels():
    """'clusters_ranked' must NOT be in result['all'] when cluster_labels is None."""
    scores, is_hidden, hidden_class = _simple_inputs()
    result = discovery_curve(scores, is_hidden, hidden_class, cluster_labels=None)
    assert "clusters_ranked" not in result["all"]


@pytest.mark.stage3
def test_discovery_curve_clusters_ranked_present_with_cluster_labels():
    """'clusters_ranked' IS in result['all'] when cluster_labels are provided."""
    scores, is_hidden, hidden_class = _simple_inputs(n=10, n_hidden=3)
    # 3 clusters (0, 1, 2) + 2 noise windows (-1)
    cluster_labels = np.array([0, 0, 0, 1, 1, 2, 2, 2, -1, -1])
    result = discovery_curve(scores, is_hidden, hidden_class, cluster_labels=cluster_labels)
    assert "clusters_ranked" in result["all"]


@pytest.mark.stage3
def test_discovery_curve_clusters_ranked_nondecreasing():
    """clusters_ranked curve must be non-decreasing."""
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1])
    is_hidden = np.array([True, True, False, False, True, False, False, False, False, False])
    hidden_class = np.where(is_hidden, "KW_OKW", "")
    # Cluster 0 has highest max score (0.9), cluster 2 next (0.5), cluster 1 lowest (0.3)
    cluster_labels = np.array([0, 0, 1, 1, 2, 2, 2, -1, -1, -1])
    result = discovery_curve(scores, is_hidden, hidden_class, cluster_labels=cluster_labels)
    curve = result["all"]["clusters_ranked"]
    diffs = np.diff(curve)
    assert np.all(diffs >= 0), f"clusters_ranked decreases: diffs={diffs}"


# ---------------------------------------------------------------------------
# Bug 1: per-class curve correctness
# ---------------------------------------------------------------------------

@pytest.mark.stage3
def test_per_class_windows_ranked_correct_denominator():
    """Per-class curve denominator is that class's hidden count, not total hidden.

    Two classes: KW_OKW (3 hidden), UndBio (2 hidden).
    After reviewing 3 KW_OKW windows: KW_OKW curve hits 1.0, UndBio still at 0.0
    (all 5 hidden windows are top-5, so after reviewing 5 windows UndBio hits 1.0).
    """
    scores, is_hidden, hidden_class = _two_class_inputs()
    result = discovery_curve(scores, is_hidden, hidden_class)

    kw_curve = result["KW_OKW"]["windows_ranked"]
    und_curve = result["UndBio"]["windows_ranked"]

    # After reviewing top 3 windows (all KW_OKW): KW_OKW fraction = 3/3 = 1.0
    assert kw_curve[2] == pytest.approx(1.0), f"KW_OKW curve[2]={kw_curve[2]}"
    # After reviewing top 3 windows: UndBio found 0/2
    assert und_curve[2] == pytest.approx(0.0), f"UndBio curve[2]={und_curve[2]}"

    # After reviewing top 5 windows (3 KW_OKW + 2 UndBio): UndBio = 2/2 = 1.0
    assert und_curve[4] == pytest.approx(1.0), f"UndBio curve[4]={und_curve[4]}"


@pytest.mark.stage3
def test_per_class_windows_ranked_length_equals_n_windows():
    """Each per-class windows_ranked array has length N (total windows)."""
    scores, is_hidden, hidden_class = _two_class_inputs()
    n = len(scores)
    result = discovery_curve(scores, is_hidden, hidden_class)
    assert len(result["KW_OKW"]["windows_ranked"]) == n
    assert len(result["UndBio"]["windows_ranked"]) == n


@pytest.mark.stage3
def test_per_class_windows_ranked_ends_at_one():
    """Each per-class curve ends at 1.0 after all windows are reviewed."""
    scores, is_hidden, hidden_class = _two_class_inputs()
    result = discovery_curve(scores, is_hidden, hidden_class)
    assert result["KW_OKW"]["windows_ranked"][-1] == pytest.approx(1.0)
    assert result["UndBio"]["windows_ranked"][-1] == pytest.approx(1.0)


@pytest.mark.stage3
def test_per_class_windows_ranked_nondecreasing():
    """Each per-class curve must be non-decreasing."""
    scores, is_hidden, hidden_class = _two_class_inputs()
    result = discovery_curve(scores, is_hidden, hidden_class)
    for cls in ("KW_OKW", "UndBio"):
        curve = result[cls]["windows_ranked"]
        diffs = np.diff(curve)
        assert np.all(diffs >= 0), f"{cls} curve decreases: diffs={diffs}"


# ---------------------------------------------------------------------------
# Bug 2: division by zero guard
# ---------------------------------------------------------------------------

@pytest.mark.stage3
def test_raises_on_zero_hidden_windows():
    """Raises ValueError when is_hidden has no True entries (aggregate guard)."""
    scores = np.array([0.9, 0.5, 0.1])
    is_hidden = np.zeros(3, dtype=bool)
    hidden_class = np.array(["", "", ""])
    with pytest.raises(ValueError, match="No hidden-class windows"):
        discovery_curve(scores, is_hidden, hidden_class)


@pytest.mark.stage3
def test_raises_on_zero_hidden_for_one_class():
    """Raises ValueError when a named class appears in hidden_class but is_hidden is False for it.

    This guards against a hidden_class label appearing only where is_hidden=False,
    which would give a denominator of 0 for that class.
    """
    # 5 windows; only KW_OKW is marked hidden; UndBio label appears on a known window
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    is_hidden = np.array([True, True, False, False, False])
    # UndBio assigned to a non-hidden window — class exists as a label but has 0 hidden
    hidden_class = np.array(["KW_OKW", "KW_OKW", "UndBio", "", ""])
    with pytest.raises(ValueError, match="No hidden-class windows found for class"):
        discovery_curve(scores, is_hidden, hidden_class)


# ---------------------------------------------------------------------------
# Bug 3: known window at top of ranking finds nothing on first review
# ---------------------------------------------------------------------------

@pytest.mark.stage3
def test_known_window_top_ranked_gives_zero_first_entry():
    """When the highest-scored window is known (not hidden), curve[0] == 0.0."""
    # Scores: known=0.99 (highest), then 3 hidden, then 6 more known
    scores = np.array([0.99, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    is_hidden = np.array([False, True, True, True, False, False, False, False, False, False])
    hidden_class = np.where(is_hidden, "KW_OKW", "")
    result = discovery_curve(scores, is_hidden, hidden_class)
    # Top-ranked window is the known one (score 0.99), so at step 0 we find 0 hidden
    assert result["all"]["windows_ranked"][0] == pytest.approx(0.0)
    assert result["KW_OKW"]["windows_ranked"][0] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Bug 4: all-noise cluster_labels gives empty clusters_ranked
# ---------------------------------------------------------------------------

@pytest.mark.stage3
def test_all_noise_clusters_gives_empty_clusters_ranked():
    """When all cluster_labels are -1 (noise), clusters_ranked is an empty array."""
    scores, is_hidden, hidden_class = _simple_inputs(n=10, n_hidden=3)
    cluster_labels = np.full(10, -1, dtype=int)
    result = discovery_curve(scores, is_hidden, hidden_class, cluster_labels=cluster_labels)
    assert "clusters_ranked" in result["all"]
    assert len(result["all"]["clusters_ranked"]) == 0


# ---------------------------------------------------------------------------
# Bug 5 (docstring AUC note) — verified by inspecting the function signature
# ---------------------------------------------------------------------------

@pytest.mark.stage3
def test_docstring_mentions_auc():
    """discovery_curve docstring must mention the AUC formula and random baseline."""
    import inspect
    doc = inspect.getdoc(discovery_curve) or ""
    assert "AUC" in doc, "Docstring does not mention AUC"
    assert "0.5" in doc, "Docstring does not mention random baseline of 0.5"
