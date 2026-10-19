"""Shared low-pass bandwidth limiting. Owner implements (section 9).

Data trap (section 10): some files were low-passed below ~12 kHz, so the shared
bandwidth must be <= the lowest provider cutoff. The chosen cutoff is recorded in
``configs/data.yaml`` (``bandwidth.shared_lowpass_hz``).
"""

from __future__ import annotations

import numpy as np


def lowpass(wav: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """Apply the shared low-pass filter to a waveform.

    Args:
        wav: 1-D float32 waveform.
        sr: Sample rate (Hz).
        cutoff_hz: Low-pass cutoff; must equal the project-wide shared cutoff.

    Returns:
        The band-limited waveform, same shape as ``wav``.

    Raises:
        NotImplementedError: Always — owner implements in stage 2.
    """
    raise NotImplementedError("TODO(stage2): shared low-pass filter")
