"""Audio contract: shapes, no NaNs, silence-safe, bandwidth removes HF energy.

Stubs, so EXPECTED TO FAIL until implemented. Run with ``pytest -m stage2``.
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from dislib.audio import bandwidth, features, io

pytestmark = pytest.mark.stage2


def test_crop_or_pad_exact_length(synthetic_audio):
    """crop_or_pad returns exactly n_samples and no NaNs."""
    wav, _sr = synthetic_audio
    out = io.crop_or_pad(wav, 160000)
    assert out.shape == (160000,)
    assert not np.isnan(out).any()


def test_crop_or_pad_crops_from_front():
    """Longer-than-target input is cropped to the first n_samples."""
    wav = np.arange(100, dtype=np.float32)
    out = io.crop_or_pad(wav, 40)
    assert out.shape == (40,)
    assert np.array_equal(out, np.arange(40, dtype=np.float32))


def test_crop_or_pad_zero_pads_at_end():
    """Shorter-than-target input keeps its samples at the front, zeros at the end."""
    wav = np.arange(1, 11, dtype=np.float32)  # 10 samples, all non-zero
    out = io.crop_or_pad(wav, 16)
    assert out.shape == (16,)
    assert np.array_equal(out[:10], wav)
    assert np.array_equal(out[10:], np.zeros(6, dtype=np.float32))


def test_load_audio_seeks_to_requested_segment(tmp_path):
    """start_s/duration_s read exactly the requested slice (seek-based)."""
    sr = 1000
    path = tmp_path / "ramp.wav"
    # FLOAT subtype: store exact sample values (PCM_16 would clamp to [-1, 1]).
    sf.write(path, np.arange(5 * sr, dtype=np.float32), sr, subtype="FLOAT")  # sample i == i
    out = io.load_audio(path, target_sr=sr, start_s=2.0, duration_s=1.0)
    assert out.shape == (1000,)
    assert out.dtype == np.float32
    assert out[0] == 2000.0 and out[-1] == 2999.0


def test_load_audio_downmixes_to_mono(tmp_path):
    """Multi-channel audio is averaged across channels to 1-D mono."""
    sr = 1000
    path = tmp_path / "stereo.wav"
    stereo = np.stack([np.full(sr, 0.5, np.float32), np.full(sr, 1.5, np.float32)], axis=1)
    sf.write(path, stereo, sr, subtype="FLOAT")  # FLOAT: 1.5 would clip under PCM_16
    out = io.load_audio(path, target_sr=sr)
    assert out.ndim == 1
    assert np.allclose(out, 1.0)  # mean of 0.5 and 1.5


def test_load_audio_resamples_to_target_sr(tmp_path):
    """Source rate differing from target is resampled; length tracks target_sr."""
    src_sr = 48000
    path = tmp_path / "hi.wav"
    sf.write(path, np.zeros(2 * src_sr, dtype=np.float32), src_sr)  # 2 s
    out = io.load_audio(path, target_sr=32000)
    assert abs(len(out) - 2 * 32000) <= 1
    assert out.dtype == np.float32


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


def test_linear_spectrogram_shape_and_finite(synthetic_audio):
    """linear_spectrogram returns a finite [n_fft//2+1, frames] magnitude array."""
    wav, sr = synthetic_audio
    cfg = {"sample_rate": sr, "n_fft": 1024, "hop_length": 320}
    spec = features.linear_spectrogram(wav, cfg)
    assert spec.ndim == 2
    assert spec.shape[0] == 1024 // 2 + 1
    assert np.isfinite(spec).all()
    assert (spec >= 0).all()  # magnitude is non-negative


def test_pcen_shape_finite_and_nonnegative(synthetic_audio):
    """pcen returns a finite, non-negative [n_mels, frames] array."""
    wav, sr = synthetic_audio
    cfg = {"sample_rate": sr, "n_fft": 1024, "hop_length": 320, "n_mels": 128,
           "f_min": 0, "f_max": 12000,
           "time_constant": 0.4, "alpha": 0.98, "delta": 2.0, "r": 0.5, "eps": 1e-6}
    spec = features.pcen(wav, cfg)
    assert spec.shape[0] == 128
    assert spec.ndim == 2
    assert np.isfinite(spec).all()
    assert (spec >= 0).all()


def test_pcen_silence_safe():
    """Silence must not produce NaNs/inf in PCEN (eps guards the division)."""
    sr = 32000
    silence = np.zeros(sr * 5, dtype=np.float32)
    cfg = {"sample_rate": sr, "n_fft": 1024, "hop_length": 320, "n_mels": 128,
           "f_min": 0, "f_max": 12000,
           "time_constant": 0.4, "alpha": 0.98, "delta": 2.0, "r": 0.5, "eps": 1e-6}
    assert np.isfinite(features.pcen(silence, cfg)).all()


def test_bandwidth_removes_high_frequency_energy():
    """Low-pass must remove energy above the cutoff."""
    sr = 32000
    t = np.arange(sr * 5) / sr
    high = np.sin(2 * np.pi * 15000 * t).astype(np.float32)  # 15 kHz tone
    out = bandwidth.lowpass(high, sr, cutoff_hz=12000)
    assert np.mean(out**2) < 0.1 * np.mean(high**2)


def test_bandwidth_preserves_passband_energy():
    """A tone well below the cutoff passes through largely intact."""
    sr = 32000
    t = np.arange(sr * 5) / sr
    low = np.sin(2 * np.pi * 1000 * t).astype(np.float32)  # 1 kHz tone
    out = bandwidth.lowpass(low, sr, cutoff_hz=12000)
    assert np.mean(out**2) > 0.8 * np.mean(low**2)


def test_bandwidth_preserves_shape_and_dtype():
    """Output is same shape, float32, and finite."""
    sr = 32000
    wav = np.random.default_rng(0).standard_normal(sr * 5).astype(np.float32)
    out = bandwidth.lowpass(wav, sr, cutoff_hz=8000)
    assert out.shape == wav.shape
    assert out.dtype == np.float32
    assert np.isfinite(out).all()


def test_bandwidth_passthrough_at_or_above_nyquist():
    """A cutoff at/above Nyquist cannot low-pass -> return the signal unchanged."""
    sr = 32000
    wav = np.random.default_rng(1).standard_normal(sr).astype(np.float32)
    out = bandwidth.lowpass(wav, sr, cutoff_hz=16000)  # Nyquist = 16000
    assert np.array_equal(out, wav)
