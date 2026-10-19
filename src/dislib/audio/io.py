"""Audio loading: read, mono, resample, crop/pad. Owner implements (section 9)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_audio(
    path: str | Path,
    target_sr: int,
    start_s: float = 0.0,
    duration_s: float | None = None,
) -> np.ndarray:
    """Load an audio segment as mono float32 at ``target_sr``.

    Args:
        path: Local audio file path.
        target_sr: Target sample rate (Hz); resample if the source differs.
        start_s: Segment start in seconds.
        duration_s: Segment length in seconds; ``None`` = to end of file.

    Returns:
        1-D float32 array of samples.

    Raises:
        NotImplementedError: Always — owner implements in stage 2.
    """
    raise NotImplementedError("TODO(stage2): load/mono/resample audio segment")


def crop_or_pad(wav: np.ndarray, n_samples: int) -> np.ndarray:
    """Crop or zero-pad a waveform to exactly ``n_samples``.

    Raises:
        NotImplementedError: Always — owner implements in stage 2.
    """
    raise NotImplementedError("TODO(stage2): crop/pad to fixed length")
