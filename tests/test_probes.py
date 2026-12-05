"""Tests for src/dislib/eval/probes.py.

All tests are marked stage3 and use small synthetic arrays (20–50 samples, 8–16 dims).
Run with:  pytest tests/test_probes.py -m stage3 --tb=short -q
"""

from __future__ import annotations

import numpy as np
import pytest

from dislib.eval.probes import provider_leakage, species_from_site, species_probe_f1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_separable_emb(n_classes: int, n_per_class: int, dim: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Return (embeddings, labels) where class i lives in a distinct corner.

    Each class occupies a unit-vector direction scaled to 100, so a linear probe
    separates them perfectly.
    """
    rng = np.random.default_rng(42)
    embs, labels = [], []
    for i in range(n_classes):
        center = np.zeros(dim, dtype=np.float32)
        center[i % dim] = 100.0
        noise = rng.standard_normal((n_per_class, dim)).astype(np.float32) * 0.01
        embs.append(np.tile(center, (n_per_class, 1)) + noise)
        labels.extend([i] * n_per_class)
    return np.vstack(embs), np.array(labels)


def _random_emb(n: int, dim: int = 8, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, dim)).astype(np.float32)


# ---------------------------------------------------------------------------
# species_probe_f1
# ---------------------------------------------------------------------------

@pytest.mark.stage3
def test_species_probe_f1_returns_seen_and_heldout_keys():
    """Return dict must contain exactly 'seen_f1' and 'heldout_f1' keys."""
    n_classes = 3

    train_emb = _random_emb(30)
    train_labels = np.tile(np.arange(n_classes), 10)

    seen_emb = _random_emb(15, seed=1)
    seen_labels = np.tile(np.arange(n_classes), 5)

    heldout_emb = _random_emb(15, seed=2)
    heldout_labels = np.tile(np.arange(n_classes), 5)

    result = species_probe_f1(
        train_emb, train_labels,
        seen_emb, seen_labels,
        heldout_emb, heldout_labels,
        cfg={},
    )

    assert isinstance(result, dict), "should return a dict"
    assert set(result.keys()) == {"seen_f1", "heldout_f1"}, (
        f"expected keys {{'seen_f1', 'heldout_f1'}}, got {set(result.keys())}"
    )


@pytest.mark.stage3
def test_species_probe_f1_values_in_unit_interval():
    """Both F1 scores must lie in [0.0, 1.0]."""
    n_classes = 3

    train_emb = _random_emb(30)
    train_labels = np.tile(np.arange(n_classes), 10)

    seen_emb = _random_emb(15, seed=1)
    seen_labels = np.tile(np.arange(n_classes), 5)

    heldout_emb = _random_emb(15, seed=2)
    heldout_labels = np.tile(np.arange(n_classes), 5)

    result = species_probe_f1(
        train_emb, train_labels,
        seen_emb, seen_labels,
        heldout_emb, heldout_labels,
        cfg={},
    )

    assert 0.0 <= result["seen_f1"] <= 1.0, f"seen_f1 out of range: {result['seen_f1']}"
    assert 0.0 <= result["heldout_f1"] <= 1.0, f"heldout_f1 out of range: {result['heldout_f1']}"


@pytest.mark.stage3
def test_species_probe_f1_perfect_embeddings_give_f1_one():
    """Perfectly separable train/test embeddings must yield both seen_f1 and heldout_f1 == 1.0."""
    n_classes = 3
    n_per_class = 10

    train_emb, train_labels = _make_separable_emb(n_classes, n_per_class, dim=n_classes)

    # Same rule, independent noise draw → still perfectly separable
    seen_emb, seen_labels = _make_separable_emb(n_classes, 5, dim=n_classes)
    heldout_emb, heldout_labels = _make_separable_emb(n_classes, 5, dim=n_classes)

    result = species_probe_f1(
        train_emb, train_labels,
        seen_emb, seen_labels,
        heldout_emb, heldout_labels,
        cfg={"probe": {"max_iter": 2000, "C": 10.0}},
    )

    assert result["seen_f1"] == pytest.approx(1.0, abs=1e-6), (
        f"expected seen_f1=1.0 for perfectly separable embeddings, got {result['seen_f1']}"
    )
    assert result["heldout_f1"] == pytest.approx(1.0, abs=1e-6), (
        f"expected heldout_f1=1.0 for perfectly separable embeddings, got {result['heldout_f1']}"
    )


@pytest.mark.stage3
def test_species_probe_f1_generalisation_gap():
    """Probe must score high on seen test set and low on a scrambled heldout set.

    This is the core discriminative purpose of the metric: a provider-memorising
    encoder will have high seen_f1 but degraded heldout_f1.  We simulate that by
    using perfectly separable embeddings for train+seen, but passing random
    (non-separable) embeddings as the heldout set with the same labels.
    """
    n_classes = 3
    n_per_class = 10

    train_emb, train_labels = _make_separable_emb(n_classes, n_per_class, dim=n_classes)
    seen_emb, seen_labels = _make_separable_emb(n_classes, 5, dim=n_classes)

    # Heldout uses random (non-separable) embeddings but the same label set
    heldout_emb = _random_emb(n_classes * 5, dim=n_classes, seed=77)
    heldout_labels = np.tile(np.arange(n_classes), 5)

    result = species_probe_f1(
        train_emb, train_labels,
        seen_emb, seen_labels,
        heldout_emb, heldout_labels,
        cfg={"probe": {"max_iter": 2000, "C": 10.0}},
    )

    assert result["seen_f1"] == pytest.approx(1.0, abs=1e-6), (
        f"seen_f1 should be 1.0 for perfectly separable seen set, got {result['seen_f1']}"
    )
    # Random heldout cannot be perfectly classified; gap should be real
    assert result["heldout_f1"] < result["seen_f1"], (
        f"expected heldout_f1 ({result['heldout_f1']:.3f}) < seen_f1 "
        f"({result['seen_f1']:.3f}) for scrambled heldout set"
    )


@pytest.mark.stage3
def test_species_probe_f1_respects_cfg_keys():
    """cfg probe.max_iter and probe.C must be accepted without error."""
    n_classes = 2

    train_emb = _random_emb(20)
    train_labels = np.array([0] * 10 + [1] * 10)

    seen_emb = _random_emb(10, seed=1)
    seen_labels = np.array([0] * 5 + [1] * 5)

    heldout_emb = _random_emb(10, seed=2)
    heldout_labels = np.array([0] * 5 + [1] * 5)

    result = species_probe_f1(
        train_emb, train_labels,
        seen_emb, seen_labels,
        heldout_emb, heldout_labels,
        cfg={"probe": {"max_iter": 500, "C": 0.5}},
    )

    assert "seen_f1" in result


@pytest.mark.stage3
def test_species_probe_f1_rejects_unseen_heldout_labels():
    """heldout_test_labels containing labels absent from train must raise ValueError.

    A novel species in the heldout set makes the task impossible for the probe
    and would produce misleading scores.
    """
    n_classes = 2
    train_emb = _random_emb(20)
    train_labels = np.array([0] * 10 + [1] * 10)

    seen_emb = _random_emb(10, seed=1)
    seen_labels = np.array([0] * 5 + [1] * 5)

    heldout_emb = _random_emb(15, seed=2)
    # Label 2 was never in training
    heldout_labels = np.array([0] * 5 + [1] * 5 + [2] * 5)

    with pytest.raises(ValueError, match="not seen during training"):
        species_probe_f1(
            train_emb, train_labels,
            seen_emb, seen_labels,
            heldout_emb, heldout_labels,
            cfg={},
        )


# ---------------------------------------------------------------------------
# provider_leakage
# ---------------------------------------------------------------------------

@pytest.mark.stage3
def test_provider_leakage_returns_float_in_unit_interval():
    """provider_leakage must return a float in [0.0, 1.0]."""
    emb = _random_emb(30)
    labels = np.array([0, 1, 2] * 10)

    result = provider_leakage(emb, labels, cfg={})

    assert isinstance(result, float), f"expected float, got {type(result)}"
    assert 0.0 <= result <= 1.0, f"accuracy out of range: {result}"


@pytest.mark.stage3
def test_provider_leakage_random_embeddings_near_chance():
    """Random embeddings with 4 providers → accuracy should be low (< 0.5).

    Chance level for 4 balanced classes is 0.25; we allow up to 0.5 for small
    sample variance, and also require > 0.1 to guard against a hardcoded-zero
    implementation.
    """
    n_providers = 4
    n_per_provider = 12  # 48 total
    emb = _random_emb(n_providers * n_per_provider, seed=99)
    labels = np.repeat(np.arange(n_providers), n_per_provider)

    result = provider_leakage(emb, labels, cfg={})

    assert result < 0.5, (
        f"random embeddings should give low leakage, got accuracy={result:.3f}"
    )
    assert result > 0.1, (
        f"leakage suspiciously near zero — may be a hardcoded return: {result:.3f}"
    )


@pytest.mark.stage3
def test_provider_leakage_perfectly_predictive_embeddings_give_high_accuracy():
    """Embeddings that ARE the one-hot provider → CV accuracy must be high (≥ 0.9)."""
    n_providers = 4
    n_per_provider = 15  # 60 total — enough for 3-fold CV

    emb, labels = _make_separable_emb(n_providers, n_per_provider, dim=n_providers)

    result = provider_leakage(emb, labels, cfg={})

    assert result >= 0.9, (
        f"perfectly predictive embeddings should give high leakage, got {result:.3f}"
    )


@pytest.mark.stage3
def test_provider_leakage_raises_on_single_class_input():
    """provider_leakage must raise ValueError when any class has fewer than 3 samples.

    StratifiedKFold with n_splits=3 requires at least 3 samples per class.
    Without a guard, sklearn raises an opaque internal error; we want a clear
    ValueError surfaced early.
    """
    emb = _random_emb(10)
    # Class 1 has only 2 samples — insufficient for 3-fold CV
    labels = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])

    with pytest.raises(ValueError, match="at least 3 samples"):
        provider_leakage(emb, labels, cfg={})


# ---------------------------------------------------------------------------
# species_from_site
# ---------------------------------------------------------------------------

@pytest.mark.stage3
def test_species_from_site_returns_float_in_unit_interval():
    """species_from_site must return a float in [0.0, 1.0]."""
    site_emb = _random_emb(30)
    species_labels = np.array([0, 1, 2] * 10)

    result = species_from_site(site_emb, species_labels, cfg={})

    assert isinstance(result, float), f"expected float, got {type(result)}"
    assert 0.0 <= result <= 1.0, f"accuracy out of range: {result}"


@pytest.mark.stage3
def test_species_from_site_has_same_interface_as_provider_leakage():
    """species_from_site(site_emb, labels, cfg) must accept the same call shape."""
    site_emb = _random_emb(30)
    # 2 classes × 15 samples each — passes the ≥3-per-class guard
    species_labels = np.array([0, 1] * 15)

    leak = provider_leakage(site_emb, species_labels, cfg={})
    site = species_from_site(site_emb, species_labels, cfg={})

    assert isinstance(site, float)
    assert isinstance(leak, float)


@pytest.mark.stage3
def test_species_from_site_raises_on_single_class_input():
    """species_from_site must raise ValueError when any class has fewer than 3 samples."""
    site_emb = _random_emb(10)
    species_labels = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])

    with pytest.raises(ValueError, match="at least 3 samples"):
        species_from_site(site_emb, species_labels, cfg={})
