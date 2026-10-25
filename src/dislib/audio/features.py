"""Spectrogram features: log-mel, linear, PCEN. Owner implements (section 9).

Parameters come from ``configs/features.yaml``. Perch computes its own spectrogram
from 32 kHz waveform (section 10) — these features are for OUR models only.
"""

from __future__ import annotations

from typing import Any

import librosa
import numpy as np


def _mel_power(wav: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Mel-scaled power spectrogram shared by :func:`log_mel` and :func:`pcen`."""
    return librosa.feature.melspectrogram(
        y=np.asarray(wav, dtype=np.float32),
        sr=cfg["sample_rate"],
        n_fft=cfg["n_fft"],
        hop_length=cfg["hop_length"],
        n_mels=cfg["n_mels"],
        fmin=cfg["f_min"],
        fmax=cfg["f_max"],
        power=2.0,
    )


def log_mel(wav: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Compute a log-mel spectrogram.

    Args:
        wav: 1-D float32 waveform at ``cfg['sample_rate']``.
        cfg: Flat feature config with ``sample_rate``, ``n_fft``, ``hop_length``,
            ``n_mels``, ``f_min``, ``f_max``.

    Returns:
        2-D float32 array [n_mels, n_frames] in decibels. Silence-safe: the ``amin``
        floor in ``power_to_db`` guards the log of zero.
    """
    mel = _mel_power(wav, cfg)
    log_mel_db = librosa.power_to_db(mel, ref=1.0)  # amin=1e-10 floor -> finite on silence
    return log_mel_db.astype(np.float32)


def linear_spectrogram(wav: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Compute a linear-frequency magnitude spectrogram.

    Args:
        wav: 1-D float32 waveform at ``cfg['sample_rate']``.
        cfg: Flat feature config with ``n_fft`` and ``hop_length``.

    Returns:
        2-D float32 array [n_fft // 2 + 1, n_frames] of STFT magnitudes.
    """
    stft = librosa.stft(
        np.asarray(wav, dtype=np.float32),
        n_fft=cfg["n_fft"],
        hop_length=cfg["hop_length"],
    )
    return np.abs(stft).astype(np.float32)


def pcen(wav: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Compute a PCEN (per-channel energy normalisation) spectrogram.

    PCEN is applied to the mel power spectrogram. The ``eps`` term guards the
    automatic-gain-control division, so silence stays finite.

    Args:
        wav: 1-D float32 waveform at ``cfg['sample_rate']``.
        cfg: Flat feature config with the mel keys plus the PCEN params
            ``time_constant``, ``alpha`` (gain), ``delta`` (bias), ``r`` (power),
            ``eps``.

    Returns:
        2-D float32 array [n_mels, n_frames], non-negative.
    """
    mel = _mel_power(wav, cfg)
    out = librosa.pcen(
        mel,
        sr=cfg["sample_rate"],
        hop_length=cfg["hop_length"],
        gain=cfg["alpha"],
        bias=cfg["delta"],
        power=cfg["r"],
        time_constant=cfg["time_constant"],
        eps=cfg["eps"],
    )
    return out.astype(np.float32)
