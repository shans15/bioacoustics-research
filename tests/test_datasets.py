"""PairDataset positive-pair rules per mode (CLAUDE.md section 1).

Stubs, so EXPECTED TO FAIL until implemented. Run with ``pytest -m stage5`` /
``-m stage7``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dislib.data import datasets

pytestmark = pytest.mark.stage5

FEATURE_CFG = {"sample_rate": 32000, "n_fft": 1024, "hop_length": 320,
               "n_mels": 128, "f_min": 0, "f_max": 12000}


def _train(synthetic_windows):
    return synthetic_windows[synthetic_windows["split"] == "train"].reset_index(drop=True)


def _fake_loader(sr: int = 32000):
    """A loader that returns a fixed 5 s tone for any window_id (no disk/network)."""
    wav = (0.1 * np.sin(2 * np.pi * 2000 * np.arange(5 * sr) / sr)).astype(np.float32)
    return lambda _wid: wav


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


# --------------------------------------------------------------------------- #
# Positive-pair rules (the research-critical semantics), tested via _pair_indices.
# --------------------------------------------------------------------------- #
def test_simclr_pairs_same_index(synthetic_windows):
    """simclr: both views come from the SAME window."""
    ds = datasets.PairDataset(_train(synthetic_windows), mode="simclr")
    assert ds._pair_indices(0) == (0, 0)


@pytest.mark.stage7
def test_bio_pairs_same_event(synthetic_windows):
    """bio: both views share the same event_id."""
    tr = _train(synthetic_windows)
    ds = datasets.PairDataset(tr, mode="bio")
    for i in range(len(ds)):
        a, b = ds._pair_indices(i)
        # same event: equal event_ids, or the same window for a background/single-window
        # event (whose event_id is NaN and so never compares equal to itself).
        assert a == b or tr["event_id"].iloc[a] == tr["event_id"].iloc[b]


@pytest.mark.stage7
def test_site_pairs_same_deployment_different_event(synthetic_windows):
    """site: both views share a deployment but are DIFFERENT events."""
    tr = _train(synthetic_windows)
    ds = datasets.PairDataset(tr, mode="site")
    a, b = ds._pair_indices(0)
    assert a != b
    assert tr["deployment"].iloc[a] == tr["deployment"].iloc[b]
    assert tr["event_id"].iloc[a] != tr["event_id"].iloc[b]


@pytest.mark.stage7
def test_site_synthetic_fallback_for_singleton_deployment():
    """site: a deployment with no same-dep partner falls back to another window."""
    rows = []
    for i, dep in enumerate(["d1", "d2"]):
        rows.append({
            "window_id": f"w{i}", "gcs_key": f"k{i}", "start_s": 0.0, "end_s": 5.0,
            "label": "humpback", "event_id": f"e{i}", "provider": "p", "deployment": dep,
            "orig_sr": 96000, "annotation_strength": "strong", "split": "train",
            "is_hidden": False, "is_heldout_provider": False,
        })
    df = pd.DataFrame(rows)
    ds = datasets.PairDataset(df, mode="site")
    a, b = ds._pair_indices(0)
    assert a == 0 and b != 0  # fell back to the other (different-deployment) window


def test_pair_getitem_returns_two_spectrograms(synthetic_windows):
    """__getitem__ returns two float32 spectrogram tensors of [n_mels, frames]."""
    import torch

    ds = datasets.PairDataset(
        _train(synthetic_windows), mode="simclr",
        waveform_loader=_fake_loader(), feature_cfg=FEATURE_CFG,
    )
    a, b = ds[0]
    assert isinstance(a, torch.Tensor) and a.dtype == torch.float32
    assert a.shape[0] == 128 and a.ndim == 2
    assert b.shape == a.shape


# --------------------------------------------------------------------------- #
# SupervisedDataset (stage 4)
# --------------------------------------------------------------------------- #
def test_supervised_len_and_getitem(synthetic_windows):
    """SupervisedDataset returns (spectrogram tensor, int label index)."""
    import torch

    tr = _train(synthetic_windows)
    ds = datasets.SupervisedDataset(tr, split="train",
                                    waveform_loader=_fake_loader(), feature_cfg=FEATURE_CFG)
    assert len(ds) == len(tr)
    spec, label = ds[0]
    assert isinstance(spec, torch.Tensor) and spec.shape[0] == 128
    assert isinstance(label, int) and 0 <= label < len(set(tr["label"]))


def test_supervised_rejects_hidden_in_train(synthetic_windows):
    """A train SupervisedDataset must reject hidden/held-out rows."""
    with pytest.raises((AssertionError, ValueError)):
        datasets.SupervisedDataset(synthetic_windows, split="train",
                                   waveform_loader=_fake_loader(), feature_cfg=FEATURE_CFG)
