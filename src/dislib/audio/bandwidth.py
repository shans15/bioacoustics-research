"""Shared low-pass bandwidth limiting. Owner implements (section 9).

Data trap (section 10): some files were low-passed below ~12 kHz, so the shared
bandwidth must be <= the lowest provider cutoff. The chosen cutoff is recorded in
``configs/data.yaml`` (``bandwidth.shared_lowpass_hz``).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt


def lowpass(wav: np.ndarray, sr: int, cutoff_hz: float, order: int = 8) -> np.ndarray:
    """Apply the shared low-pass filter to a waveform.

    Uses a zero-phase Butterworth filter (``sosfiltfilt`` on second-order sections):
    SOS for numerical stability at higher orders, zero-phase so no time shift is
    introduced — call timing in the annotation boxes must be preserved.

    Args:
        wav: 1-D float32 waveform.
        sr: Sample rate (Hz).
        cutoff_hz: Low-pass cutoff; must equal the project-wide shared cutoff.
        order: Butterworth filter order (effective order doubles under filtfilt).

    Returns:
        The band-limited waveform, same shape and float32 dtype as ``wav``.
    """
    nyquist = sr / 2.0
    # A cutoff at/above Nyquist removes nothing and is an invalid Butterworth Wn.
    if cutoff_hz >= nyquist:
        return wav.astype(np.float32, copy=False)

    sos = butter(order, cutoff_hz / nyquist, btype="low", output="sos")
    out = sosfiltfilt(sos, wav)
    return out.astype(np.float32, copy=False)
