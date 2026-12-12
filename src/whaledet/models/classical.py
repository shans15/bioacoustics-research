"""Classical (no-learning) spectrogram upcall detector.

Pipeline: grayscale -> Gaussian blur -> ridge filter -> threshold ->
morphological closing -> connected components -> bounding boxes.

This is the no-learning lower bound for the whale-call detector benchmark.
It depends only on numpy, scipy and scikit-image.
"""

from __future__ import annotations

import numpy as np

try:
    from scipy import ndimage as _ndi
    from skimage.filters import sato as _sato
    from skimage.filters import threshold_otsu as _threshold_otsu
    from skimage.measure import label as _label
    from skimage.measure import regionprops as _regionprops
    from skimage.morphology import closing as _closing

    try:
        # scikit-image >= 0.25 renamed square() -> footprint_rectangle().
        from skimage.morphology import footprint_rectangle as _footprint_rectangle

        def _square(size: int):
            return _footprint_rectangle((size, size))
    except Exception:  # pragma: no cover - older scikit-image
        from skimage.morphology import square as _square

    _SKIMAGE_AVAILABLE = True
    _SKIMAGE_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - exercised only when deps missing
    _SKIMAGE_AVAILABLE = False
    _SKIMAGE_IMPORT_ERROR = exc


def _require_skimage() -> None:
    if not _SKIMAGE_AVAILABLE:
        raise ImportError(
            "ClassicalDetector requires scipy and scikit-image. "
            "Install them with: pip install scipy scikit-image"
        ) from _SKIMAGE_IMPORT_ERROR


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Convert an [H, W, 3] uint8/float image to a float32 [H, W] grayscale in [0, 1]."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        gray = arr.astype(np.float32)
    elif arr.ndim == 3 and arr.shape[-1] == 3:
        # Rec. 601 luma weights.
        weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        gray = arr.astype(np.float32) @ weights
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        gray = arr[..., 0].astype(np.float32)
    else:
        raise ValueError(f"Expected [H,W,3] or [H,W] image, got shape {arr.shape}")

    gray = gray - gray.min()
    peak = gray.max()
    if peak > 0:
        gray = gray / peak
    return gray.astype(np.float32)


class ClassicalDetector:
    """Heuristic spectrogram detector (no learning).

    Pipeline:
        1. Convert RGB to grayscale.
        2. Gaussian blur (``sigma`` configurable).
        3. Ridge filter (:func:`skimage.filters.sato`) to enhance elongated
           ridge-like structures (upcalls sweep up in frequency).
        4. Threshold (Otsu or a fixed value).
        5. Morphological closing to merge nearby pixels.
        6. Label connected components.
        7. Convert each component to a bounding box; score is the mean ridge
           response inside the box.

    Args:
        sigma: Gaussian blur sigma. Default 1.0.
        threshold: ``'otsu'`` or a fixed float threshold applied to the
            (0-1 normalised) ridge response. Default ``'otsu'``.
        min_area_px: Minimum connected-component area in pixels to keep.
            Default 50.
        closing_size: Side length of the square structuring element used for
            morphological closing. Default 3.
    """

    def __init__(
        self,
        sigma: float = 1.0,
        threshold: str | float = "otsu",
        min_area_px: int = 50,
        closing_size: int = 3,
    ) -> None:
        _require_skimage()
        self.sigma = float(sigma)
        self.threshold = threshold
        self.min_area_px = int(min_area_px)
        self.closing_size = int(closing_size)

    def predict(self, image: np.ndarray) -> dict:
        """Detect upcalls in a single spectrogram image.

        Args:
            image: ``[H, W, 3]`` uint8 (or ``[H, W]``) spectrogram image.

        Returns:
            Dict with ``boxes`` ``[N, 4]`` float32 (x1, y1, x2, y2 pixels),
            ``scores`` ``[N]`` float32, and ``labels`` ``[N]`` int64 (all 1).
        """
        _require_skimage()
        gray = _to_gray(image)

        blurred = _ndi.gaussian_filter(gray, sigma=self.sigma)

        # Sato ridge filter: responds to bright tubular/ridge structures.
        ridge = _sato(blurred, black_ridges=False)
        ridge = ridge.astype(np.float32)
        rmin, rmax = float(ridge.min()), float(ridge.max())
        if rmax > rmin:
            ridge_norm = (ridge - rmin) / (rmax - rmin)
        else:
            ridge_norm = np.zeros_like(ridge)

        if isinstance(self.threshold, str) and self.threshold.lower() == "otsu":
            if ridge_norm.max() > ridge_norm.min():
                thresh = float(_threshold_otsu(ridge_norm))
            else:
                thresh = 1.0  # all-constant image -> nothing passes
        else:
            thresh = float(self.threshold)

        mask = ridge_norm > thresh
        if self.closing_size > 1:
            mask = _closing(mask, _square(self.closing_size))

        labels = _label(mask)
        boxes: list[list[float]] = []
        scores: list[float] = []
        for region in _regionprops(labels):
            if region.area < self.min_area_px:
                continue
            # skimage bbox: (min_row, min_col, max_row, max_col) == (y1, x1, y2, x2)
            min_row, min_col, max_row, max_col = region.bbox
            x1, y1, x2, y2 = (
                float(min_col),
                float(min_row),
                float(max_col),
                float(max_row),
            )
            region_vals = ridge_norm[min_row:max_row, min_col:max_col]
            region_mask = labels[min_row:max_row, min_col:max_col] == region.label
            if region_mask.any():
                score = float(region_vals[region_mask].mean())
            else:
                score = float(region_vals.mean()) if region_vals.size else 0.0
            boxes.append([x1, y1, x2, y2])
            scores.append(score)

        if boxes:
            boxes_arr = np.asarray(boxes, dtype=np.float32)
            scores_arr = np.asarray(scores, dtype=np.float32)
            labels_arr = np.ones((len(boxes),), dtype=np.int64)
        else:
            boxes_arr = np.zeros((0, 4), dtype=np.float32)
            scores_arr = np.zeros((0,), dtype=np.float32)
            labels_arr = np.zeros((0,), dtype=np.int64)

        return {"boxes": boxes_arr, "scores": scores_arr, "labels": labels_arr}
