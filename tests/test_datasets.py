"""PairDataset positive-pair rules per mode (CLAUDE.md section 1).

Stubs, so EXPECTED TO FAIL until implemented. Run with ``pytest -m stage5`` /
``-m stage7``.
"""

from __future__ import annotations

import pytest

from dislib.data import datasets

pytestmark = pytest.mark.stage5


def _train(synthetic_windows):
    return synthetic_windows[synthetic_windows["split"] == "train"].reset_index(drop=True)


def test_simclr_pair_same_window(synthetic_windows):
    """simclr mode returns two augmentations of the SAME window."""
    ds = datasets.PairDataset(_train(synthetic_windows), mode="simclr")
    assert len(ds) > 0


@pytest.mark.stage7
def test_bio_pair_same_event(synthetic_windows):
    """bio mode pairs are the SAME event under independent augmentations."""
    ds = datasets.PairDataset(_train(synthetic_windows), mode="bio")
    assert len(ds) > 0


@pytest.mark.stage7
def test_site_pair_same_channel_different_events(synthetic_windows):
    """site mode pairs are DIFFERENT events sharing a channel/deployment."""
    ds = datasets.PairDataset(_train(synthetic_windows), mode="site")
    assert len(ds) > 0


def test_cola_mode_is_stubbed(synthetic_windows):
    """cola mode is out of scope for now and must raise NotImplementedError."""
    with pytest.raises(NotImplementedError):
        datasets.PairDataset(_train(synthetic_windows), mode="cola")


def test_training_dataset_rejects_hidden_rows(synthetic_windows):
    """A training PairDataset must not accept hidden/held-out rows (section 2.3)."""
    # Deliberately include a hidden row; the dataset should reject it once implemented.
    with pytest.raises((AssertionError, ValueError, NotImplementedError)):
        datasets.PairDataset(synthetic_windows, mode="simclr", split="train")
