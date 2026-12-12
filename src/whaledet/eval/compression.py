"""Spectrogram-compression robustness ("video coding for machines" angle).

Compress each spectrogram tile at a range of JPEG/WebP quality levels, re-run
a detector on the decompressed image, and measure how mAP@0.5 degrades as the
compression ratio rises.
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from whaledet.eval.metrics import compute_map  # noqa: E402


def _to_pil(image: np.ndarray) -> Image.Image:
    """Convert an HxWx3 (or HxW) array to an 8-bit RGB PIL image.

    Args:
        image: RGB ``uint8``/float array, or a single-channel array.

    Returns:
        An RGB :class:`PIL.Image.Image`.
    """
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        amin, amax = float(arr.min()), float(arr.max())
        if amax <= 1.0 and amin >= 0.0:
            arr = (arr * 255.0).round().astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return Image.fromarray(arr, mode="RGB")


def _compress_roundtrip(pil_img: Image.Image, fmt: str, quality: int) -> tuple[np.ndarray, int]:
    """Encode then decode a PIL image, returning the array and byte size.

    Args:
        pil_img: Source RGB image.
        fmt: Pillow format name, e.g. ``"JPEG"`` or ``"WEBP"``.
        quality: Encoder quality (1-100).

    Returns:
        Tuple ``(decoded_rgb_uint8, compressed_size_bytes)``.
    """
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt, quality=int(quality))
    size_bytes = buf.tell()
    buf.seek(0)
    decoded = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    return decoded, size_bytes


def compress_and_detect(
    model,
    images: list[np.ndarray],
    targets: list[dict],
    quality_levels: list[int],
    formats: list[str] | None = None,
) -> pd.DataFrame:
    """Measure detector mAP@0.5 as a function of lossy-compression quality.

    For each ``(format, quality)`` combination every image is encoded to the
    chosen codec in memory, decoded back, and fed to ``model.predict``. mAP@0.5
    is computed over the whole set, alongside the mean compressed file size and
    the mean compression ratio relative to the uncompressed RGB byte count.

    Args:
        model: Detector exposing ``predict(image) -> dict``.
        images: Original RGB images (one per tile).
        targets: Ground-truth dicts aligned with ``images``.
        quality_levels: JPEG/WebP quality values to sweep, e.g.
            ``[10, 20, 30, 50, 70, 90, 100]``.
        formats: Codecs to test; defaults to ``["JPEG", "WEBP"]``.

    Returns:
        DataFrame with columns ``format``, ``quality``, ``mAP_50``,
        ``mean_file_size_kb`` and ``compression_ratio``.
    """
    if formats is None:
        formats = ["JPEG", "WEBP"]
    if not images:
        raise ValueError("images must be non-empty")

    pil_images = [_to_pil(img) for img in images]
    # Uncompressed reference size = raw RGB bytes per image.
    raw_sizes = [p.width * p.height * 3 for p in pil_images]
    mean_raw = float(np.mean(raw_sizes))

    rows: list[dict] = []
    for fmt in formats:
        for q in quality_levels:
            predictions: list[dict] = []
            sizes: list[int] = []
            for pil_img in pil_images:
                decoded, size_bytes = _compress_roundtrip(pil_img, fmt, q)
                predictions.append(model.predict(decoded))
                sizes.append(size_bytes)

            metrics = compute_map(predictions, targets, iou_threshold=0.5)
            mean_size = float(np.mean(sizes))
            rows.append(
                {
                    "format": fmt,
                    "quality": int(q),
                    "mAP_50": float(metrics["mAP_50"]),
                    "mean_file_size_kb": mean_size / 1024.0,
                    "compression_ratio": mean_raw / mean_size if mean_size > 0 else float("inf"),
                }
            )

    return pd.DataFrame(rows)


def plot_compression_curve(df: pd.DataFrame, out_path: str | Path) -> None:
    """Plot mAP@0.5 against compression ratio, one line per codec.

    Args:
        df: Output of :func:`compress_and_detect`.
        out_path: Destination image path (parent dirs are created).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    for fmt, sub in df.groupby("format"):
        sub = sub.sort_values("compression_ratio")
        ax.plot(
            sub["compression_ratio"],
            sub["mAP_50"],
            marker="o",
            label=str(fmt),
        )
    ax.set_xlabel("Compression ratio (raw / compressed)")
    ax.set_ylabel("mAP@0.5")
    ax.set_title("Detection robustness vs. spectrogram compression")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
