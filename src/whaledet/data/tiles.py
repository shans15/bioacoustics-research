"""Turn audio segments into RGB spectrogram tiles with pixel-space boxes.

A "tile" is a fixed-duration window of audio rendered as a log-magnitude STFT
spectrogram and colour-mapped to an RGB image suitable for off-the-shelf object
detectors (YOLO, Faster R-CNN, RT-DETR, Grounding DINO). Time-frequency
annotation boxes are projected into the tile's pixel coordinate frame.

Conventions:

* The image origin is top-left. The x-axis is time (left = tile start), the
  y-axis is frequency with **high frequency at the top** (y increases downward).
* Spectrogram arrays are ``[H, W]`` with ``H`` frequency bins and ``W`` time
  frames; images are ``[H, W, 3]`` uint8.
* Boxes are ``[x1, y1, x2, y2]`` with ``x1 < x2`` and ``y1 < y2``.
"""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import matplotlib


def audio_to_spectrogram(
    audio_path: str | Path,
    start_s: float,
    duration_s: float,
    sr: int = 2000,
    n_fft: int = 512,
    hop_length: int = 64,
    f_min: float = 0.0,
    f_max: float = 1000.0,
) -> np.ndarray:
    """Compute a normalised log-magnitude STFT for one audio segment.

    Loads ``duration_s`` seconds starting at ``start_s`` from ``audio_path``,
    resampling to ``sr``, pads with zeros if the file is shorter than the
    requested window, computes the magnitude STFT, keeps only the bins between
    ``f_min`` and ``f_max``, converts to decibels and min-max normalises to
    ``[0, 1]``.

    Args:
        audio_path: Path to the source audio file.
        start_s: Segment start time in seconds from the start of the file.
        duration_s: Segment length in seconds.
        sr: Target sample rate; the segment is resampled to this.
        n_fft: FFT window size.
        hop_length: STFT hop length in samples.
        f_min: Lowest frequency (Hz) to keep.
        f_max: Highest frequency (Hz) to keep.

    Returns:
        A ``float32`` array ``[H, W]`` normalised to ``[0, 1]``, with low
        frequencies in the first rows (row 0 == ``f_min``).
    """
    y, _ = librosa.load(
        str(audio_path),
        sr=sr,
        mono=True,
        offset=max(0.0, float(start_s)),
        duration=float(duration_s),
    )

    target_len = int(round(duration_s * sr))
    if y.shape[0] < target_len:
        y = np.pad(y, (0, target_len - y.shape[0]))
    else:
        y = y[:target_len]

    stft = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    mag = np.abs(stft)

    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    keep = (freqs >= f_min) & (freqs <= f_max)
    mag = mag[keep, :]

    spec_db = librosa.amplitude_to_db(mag, ref=np.max)

    lo = float(spec_db.min())
    hi = float(spec_db.max())
    if hi - lo < 1e-8:
        spec = np.zeros_like(spec_db)
    else:
        spec = (spec_db - lo) / (hi - lo)

    return spec.astype(np.float32)


def spec_to_rgb(spec: np.ndarray) -> np.ndarray:
    """Colour-map a ``[0, 1]`` spectrogram to a uint8 RGB image.

    The frequency axis is flipped so that high frequencies appear at the top
    of the image (matching the box projection in :func:`boxes_to_pixels`).

    Args:
        spec: A ``[H, W]`` array normalised to ``[0, 1]`` with low frequencies
            in the first rows.

    Returns:
        A ``[H, W, 3]`` ``uint8`` RGB image (viridis colormap).
    """
    spec = np.clip(spec.astype(np.float32), 0.0, 1.0)
    spec = np.flipud(spec)  # put high frequencies at the top
    rgba = matplotlib.colormaps["viridis"](spec)  # [H, W, 4] float in [0, 1]
    rgb = (rgba[..., :3] * 255.0).round().astype(np.uint8)
    return rgb


def boxes_to_pixels(
    boxes_df: pd.DataFrame,
    tile_start_s: float,
    tile_duration_s: float,
    sr: int,
    n_fft: int,
    hop_length: int,
    f_min: float,
    f_max: float,
    img_height: int,
    img_width: int,
) -> np.ndarray:
    """Project time-frequency boxes into tile pixel coordinates.

    The time axis maps linearly from ``[tile_start_s, tile_start_s +
    tile_duration_s]`` onto ``[0, img_width]``. The frequency axis maps
    linearly from ``[f_min, f_max]`` onto ``[img_height, 0]`` so that high
    frequencies sit at the top of the image. Boxes are clipped to the image
    bounds and any box with zero area after clipping is dropped.

    The ``sr``, ``n_fft`` and ``hop_length`` arguments are accepted so the call
    signature matches the spectrogram parameters; the projection itself is
    purely geometric and does not depend on them.

    Args:
        boxes_df: DataFrame with ``begin_s``, ``end_s``, ``low_hz`` and
            ``high_hz`` columns.
        tile_start_s: Start time of the tile in the source file (seconds).
        tile_duration_s: Tile length in seconds.
        sr: Sample rate (unused; kept for signature symmetry).
        n_fft: FFT size (unused; kept for signature symmetry).
        hop_length: STFT hop (unused; kept for signature symmetry).
        f_min: Lowest frequency (Hz) represented by the image.
        f_max: Highest frequency (Hz) represented by the image.
        img_height: Image height in pixels.
        img_width: Image width in pixels.

    Returns:
        A ``float32`` array ``[N, 4]`` of ``[x1, y1, x2, y2]`` pixel boxes.
        Empty input (or all boxes falling outside the tile) yields a
        ``(0, 4)`` array.
    """
    del sr, n_fft, hop_length  # geometric projection only

    if boxes_df is None or len(boxes_df) == 0:
        return np.zeros((0, 4), dtype=np.float32)

    begin = boxes_df["begin_s"].to_numpy(dtype=np.float64)
    end = boxes_df["end_s"].to_numpy(dtype=np.float64)
    low = boxes_df["low_hz"].to_numpy(dtype=np.float64)
    high = boxes_df["high_hz"].to_numpy(dtype=np.float64)

    dur = max(float(tile_duration_s), 1e-9)
    freq_span = max(float(f_max) - float(f_min), 1e-9)

    x1 = (begin - tile_start_s) / dur * img_width
    x2 = (end - tile_start_s) / dur * img_width
    # High freq -> small y (top); low freq -> large y (bottom).
    y1 = (1.0 - (high - f_min) / freq_span) * img_height
    y2 = (1.0 - (low - f_min) / freq_span) * img_height

    x1, x2 = np.minimum(x1, x2), np.maximum(x1, x2)
    y1, y2 = np.minimum(y1, y2), np.maximum(y1, y2)

    x1 = np.clip(x1, 0.0, img_width)
    x2 = np.clip(x2, 0.0, img_width)
    y1 = np.clip(y1, 0.0, img_height)
    y2 = np.clip(y2, 0.0, img_height)

    boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)

    area_ok = (boxes[:, 2] - boxes[:, 0] > 0.0) & (boxes[:, 3] - boxes[:, 1] > 0.0)
    return boxes[area_ok]


def make_tile(
    audio_path: str | Path,
    boxes_df: pd.DataFrame,
    tile_start_s: float,
    tile_duration_s: float = 10.0,
    sr: int = 2000,
    n_fft: int = 512,
    hop_length: int = 64,
    f_min: float = 0.0,
    f_max: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Render one tile: an RGB spectrogram plus its pixel-space boxes.

    Args:
        audio_path: Path to the source audio file.
        boxes_df: Boxes for this file (``begin_s``/``end_s``/``low_hz``/
            ``high_hz``); may include boxes outside the tile, which are
            dropped during projection.
        tile_start_s: Tile start time in the source file (seconds).
        tile_duration_s: Tile length in seconds.
        sr: Target sample rate.
        n_fft: FFT size.
        hop_length: STFT hop length.
        f_min: Lowest frequency (Hz) kept.
        f_max: Highest frequency (Hz) kept.

    Returns:
        A ``(rgb_image, boxes)`` tuple: ``rgb_image`` is ``[H, W, 3]`` uint8 and
        ``boxes`` is ``[N, 4]`` float32 ``x1y1x2y2`` pixel coordinates aligned
        to that image.
    """
    spec = audio_to_spectrogram(
        audio_path,
        start_s=tile_start_s,
        duration_s=tile_duration_s,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        f_min=f_min,
        f_max=f_max,
    )
    rgb = spec_to_rgb(spec)
    img_height, img_width = rgb.shape[0], rgb.shape[1]

    boxes = boxes_to_pixels(
        boxes_df,
        tile_start_s=tile_start_s,
        tile_duration_s=tile_duration_s,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        f_min=f_min,
        f_max=f_max,
        img_height=img_height,
        img_width=img_width,
    )
    return rgb, boxes
