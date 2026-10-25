"""Augmentation contract: shape preserved, and pitch is NEVER shifted (section 10).

Stubs, so EXPECTED TO FAIL until implemented. Run with ``pytest -m stage5``.
"""

from __future__ import annotations

import numpy as np
import pytest

from dislib.audio import augment

pytestmark = pytest.mark.stage5


def _dominant_freq(wav: np.ndarray, sr: int) -> float:
    spec = np.abs(np.fft.rfft(wav))
    freqs = np.fft.rfftfreq(len(wav), 1 / sr)
    return float(freqs[int(np.argmax(spec))])


def test_random_gain_preserves_shape(synthetic_audio):
    """Gain keeps the waveform shape."""
    wav, _sr = synthetic_audio
    out = augment.random_gain(wav, max_db=6.0, rng=np.random.default_rng(0))
    assert out.shape == wav.shape


def test_random_gain_within_range(synthetic_audio):
    """The applied factor stays within +/- max_db (pure scaling)."""
    wav, _sr = synthetic_audio
    max_db = 6.0
    out = augment.random_gain(wav, max_db=max_db, rng=np.random.default_rng(3))
    factor = float(np.max(np.abs(out)) / np.max(np.abs(wav)))
    assert 10 ** (-max_db / 20) - 1e-4 <= factor <= 10 ** (max_db / 20) + 1e-4


def test_time_crop_exact_length_crop_and_pad():
    """time_crop returns exactly n_samples: a contiguous slice when longer, padded when shorter."""
    rng = np.random.default_rng(0)
    long = np.arange(100, dtype=np.float32)
    cropped = augment.time_crop(long, 40, rng)
    assert cropped.shape == (40,)
    # contiguous slice of the original ramp
    assert np.array_equal(cropped, np.arange(cropped[0], cropped[0] + 40, dtype=np.float32))

    short = np.arange(1, 11, dtype=np.float32)
    padded = augment.time_crop(short, 16, rng)
    assert padded.shape == (16,)
    assert np.array_equal(padded[:10], short)
    assert np.array_equal(padded[10:], np.zeros(6, dtype=np.float32))


def test_foreign_noise_mix_shape_and_snr(synthetic_audio):
    """Mixed output keeps shape and the added noise sits at the target SNR."""
    wav, _sr = synthetic_audio
    rng = np.random.default_rng(0)
    bank = rng.standard_normal((4, len(wav))).astype(np.float32)
    snr_db = 10.0
    out = augment.foreign_noise_mix(wav, bank, snr_db=snr_db, rng=rng)
    assert out.shape == wav.shape
    added = out - wav
    measured = 10 * np.log10(np.mean(wav**2) / np.mean(added**2))
    assert abs(measured - snr_db) < 1e-3


def test_random_eq_does_not_shift_pitch(synthetic_audio):
    """EQ must not move the dominant frequency (no pitch shift)."""
    wav, sr = synthetic_audio
    before = _dominant_freq(wav, sr)
    out = augment.random_eq(wav, sr, rng=np.random.default_rng(0))
    after = _dominant_freq(out, sr)
    assert abs(after - before) < 50  # within ~one FFT bin


def test_specaugment_preserves_shape(synthetic_audio):
    """SpecAugment keeps the spectrogram shape."""
    rng = np.random.default_rng(0)
    spec = rng.standard_normal((128, 400)).astype(np.float32)
    cfg = {"specaugment_time_masks": 2, "specaugment_freq_masks": 1}
    out = augment.spec_augment(spec, cfg, rng)
    assert out.shape == spec.shape


def test_specaugment_applies_masks():
    """Masks actually zero out regions (input has no exact zeros)."""
    rng = np.random.default_rng(0)
    spec = rng.standard_normal((128, 400)).astype(np.float32)
    cfg = {"specaugment_time_masks": 2, "specaugment_freq_masks": 1}
    out = augment.spec_augment(spec, cfg, rng)
    assert (out == 0).any()


def test_specaugment_no_masks_is_identity():
    """Zero masks configured -> spectrogram returned unchanged (no masking)."""
    rng = np.random.default_rng(0)
    spec = rng.standard_normal((128, 400)).astype(np.float32)
    cfg = {"specaugment_time_masks": 0, "specaugment_freq_masks": 0}
    out = augment.spec_augment(spec, cfg, rng)
    assert np.array_equal(out, spec)
