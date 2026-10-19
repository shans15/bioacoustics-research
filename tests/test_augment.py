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
