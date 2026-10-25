"""Audio loading: read, mono, resample, crop/pad. Owner implements (section 9)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def load_audio(
    path: str | Path,
    target_sr: int,
    start_s: float = 0.0,
    duration_s: float | None = None,
) -> np.ndarray:
    """Load an audio segment as mono float32 at ``target_sr``.

    Only the requested ``[start_s, start_s + duration_s]`` slice is decoded, by
    seeking to the start frame and reading to the stop frame — large multi-hour
    files are never loaded whole (seek-based loading is the main constraint).

    Args:
        path: Local audio file path.
        target_sr: Target sample rate (Hz); resample if the source differs.
        start_s: Segment start in seconds.
        duration_s: Segment length in seconds; ``None`` = to end of file.

    Returns:
        1-D float32 array of samples at ``target_sr``.
    """
    src_sr = sf.info(str(path)).samplerate
    start_frame = int(round(start_s * src_sr))
    stop_frame = None if duration_s is None else start_frame + int(round(duration_s * src_sr))

    # always_2d keeps a channel axis so mono downmix is uniform for 1..N channels.
    wav, _ = sf.read(str(path), start=start_frame, stop=stop_frame,
                     dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)  # channels -> mono

    if src_sr != target_sr:
        # Polyphase resample with the rate ratio reduced to lowest terms. scipy
        # (a core dep) avoids pulling in librosa just to change sample rate.
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(src_sr), int(target_sr))
        wav = resample_poly(wav, up=target_sr // g, down=src_sr // g)

    return wav.astype(np.float32, copy=False)


def crop_or_pad(wav: np.ndarray, n_samples: int) -> np.ndarray:
    """Crop or zero-pad a 1-D waveform to exactly ``n_samples``.

    Longer input is cropped from the front (``wav[:n_samples]``); shorter input
    keeps its samples at the front and is zero-padded at the end — matching the
    end-padding that :mod:`dislib.data.windows` assumes for events running past a
    file's end.
    """
    if len(wav) >= n_samples:
        return wav[:n_samples]
    out = np.zeros(n_samples, dtype=wav.dtype)
    out[: len(wav)] = wav
    return out
