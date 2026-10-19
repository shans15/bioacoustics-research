"""Audio contract: shapes, no NaNs, silence-safe, bandwidth removes HF energy.

Stubs, so EXPECTED TO FAIL until implemented. Run with ``pytest -m stage2``.
"""

from __future__ import annotations

import numpy as np
import pytest

from dislib.audio import bandwidth, features, io

pytestmark = pytest.mark.stage2


def test_crop_or_pad_exact_length(synthetic_audio):
    """crop_or_pad returns exactly n_samples and no NaNs."""
    wav, _sr = synthetic_audio
    out = io.crop_or_pad(wav, 160000)
    assert out.shape == (160000,)
    assert not np.isnan(out).any()


def test_log_mel_shape_and_finite(synthetic_audio):
    """log_mel returns a finite 2-D array with n_mels rows."""
    wav, sr = synthetic_audio
    cfg = {"sample_rate": sr, "n_fft": 1024, "hop_length": 320, "n_mels": 128,
           "f_min": 0, "f_max": 12000}
    spec = features.log_mel(wav, cfg)
    assert spec.ndim == 2
    assert spec.shape[0] == 128
    assert np.isfinite(spec).all()


def test_log_mel_silence_safe():
    """Silence must not produce NaNs/inf (log of zero guarded)."""
    sr = 32000
    silence = np.zeros(sr * 5, dtype=np.float32)
    cfg = {"sample_rate": sr, "n_fft": 1024, "hop_length": 320, "n_mels": 128,
           "f_min": 0, "f_max": 12000}
    spec = features.log_mel(silence, cfg)
    assert np.isfinite(spec).all()


def test_bandwidth_removes_high_frequency_energy():
    """Low-pass must remove energy above the cutoff."""
    sr = 32000
    t = np.arange(sr * 5) / sr
    high = np.sin(2 * np.pi * 15000 * t).astype(np.float32)  # 15 kHz tone
    out = bandwidth.lowpass(high, sr, cutoff_hz=12000)
    assert np.mean(out**2) < 0.1 * np.mean(high**2)
