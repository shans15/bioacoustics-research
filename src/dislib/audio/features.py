"""Spectrogram features: log-mel, linear, PCEN. Owner implements (section 9).

Parameters come from ``configs/features.yaml``. Perch computes its own spectrogram
from 32 kHz waveform (section 10) — these features are for OUR models only.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def log_mel(wav: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Compute a log-mel spectrogram.

    Args:
        wav: 1-D float32 waveform at ``cfg['sample_rate']``.
        cfg: The ``features.yaml`` config (n_fft, hop_length, n_mels, f_min, f_max).

    Returns:
        2-D float32 array [n_mels, n_frames].

    Raises:
        NotImplementedError: Always — owner implements in stage 2.
    """
    raise NotImplementedError("TODO(stage2): log-mel spectrogram")


def linear_spectrogram(wav: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Compute a linear-frequency magnitude spectrogram.

    Raises:
        NotImplementedError: Always — owner implements in stage 2.
    """
    raise NotImplementedError("TODO(stage2): linear spectrogram")


def pcen(wav: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Compute a PCEN spectrogram.

    Raises:
        NotImplementedError: Always — owner implements in stage 2.
    """
    raise NotImplementedError("TODO(stage2): PCEN spectrogram")
