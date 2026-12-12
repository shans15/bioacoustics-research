"""Detection metrics for the whale-call benchmark.

Provides mAP (COCO-style, computed without torchmetrics) and inference-latency
measurement. IoU is computed with ``torchvision.ops.box_iou`` only.

All boxes are absolute pixel coordinates in ``[x1, y1, x2, y2]`` order.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from torchvision.ops import box_iou

# Tiles are 10 s of audio; used for the real-time factor.
TILE_DURATION_S: float = 10.0


def _as_tensor(boxes) -> torch.Tensor:
    """Coerce a box array/list/tensor to a float ``[N, 4]`` CPU tensor.

    Args:
        boxes: Array-like of shape ``[N, 4]`` (possibly empty).

    Returns:
        A float32 tensor of shape ``[N, 4]`` on the CPU.
    """
    if isinstance(boxes, torch.Tensor):
        t = boxes.detach().to("cpu", dtype=torch.float32)
    else:
        arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        t = torch.from_numpy(arr)
    if t.numel() == 0:
        return t.reshape(0, 4)
    return t.reshape(-1, 4)


def _ap_11point(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute average precision via 11-point interpolation (PASCAL VOC).

    Args:
        recalls: Recall values at each prediction threshold, ascending.
        precisions: Precision values aligned with ``recalls``.

    Returns:
        The interpolated average precision in ``[0, 1]``.
    """
    ap = 0.0
    for t in np.linspace(0.0, 1.0, 11):
        mask = recalls >= t
        p = precisions[mask].max() if mask.any() else 0.0
        ap += p / 11.0
    return float(ap)


def _match_single_threshold(
    predictions: list[dict],
    targets: list[dict],
    iou_threshold: float,
) -> tuple[float, float, float, float]:
    """Match predictions to GT across all images and build a global PR curve.

    Greedy matching per image: predictions are sorted by descending score and
    each is matched to the highest-IoU unmatched GT box above ``iou_threshold``.

    Args:
        predictions: One dict per image with ``boxes``/``scores`` (``labels``
            optional; a single foreground class is assumed).
        targets: One dict per image with ``boxes`` (``labels`` optional).
        iou_threshold: IoU required for a prediction to count as a true positive.

    Returns:
        Tuple ``(ap, precision, recall, f1)``. ``precision``/``recall``/``f1``
        are computed at the final point of the PR curve (all predictions kept).
    """
    scored: list[tuple[float, bool]] = []  # (score, is_true_positive)
    total_gt = 0

    for pred, tgt in zip(predictions, targets, strict=False):
        gt_boxes = _as_tensor(tgt.get("boxes", []))
        n_gt = gt_boxes.shape[0]
        total_gt += n_gt

        pred_boxes = _as_tensor(pred.get("boxes", []))
        scores = pred.get("scores", None)
        if pred_boxes.shape[0] == 0:
            continue
        if scores is None:
            scores_t = torch.ones(pred_boxes.shape[0], dtype=torch.float32)
        else:
            scores_t = _as_tensor_scores(scores)

        order = torch.argsort(scores_t, descending=True)
        pred_boxes = pred_boxes[order]
        scores_t = scores_t[order]

        if n_gt == 0:
            for s in scores_t.tolist():
                scored.append((float(s), False))
            continue

        ious = box_iou(pred_boxes, gt_boxes)  # [P, G]
        matched = torch.zeros(n_gt, dtype=torch.bool)
        for i in range(pred_boxes.shape[0]):
            row = ious[i].clone()
            row[matched] = -1.0
            best_iou, best_j = torch.max(row, dim=0)
            is_tp = bool(best_iou.item() >= iou_threshold)
            if is_tp:
                matched[best_j] = True
            scored.append((float(scores_t[i].item()), is_tp))

    if not scored:
        return 0.0, 0.0, 0.0, 0.0

    scored.sort(key=lambda x: x[0], reverse=True)
    tp = np.array([1 if is_tp else 0 for _, is_tp in scored], dtype=np.float64)
    fp = 1.0 - tp
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)

    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
    recalls = cum_tp / max(total_gt, 1e-12) if total_gt > 0 else np.zeros_like(cum_tp)

    ap = _ap_11point(recalls, precisions)

    final_precision = float(precisions[-1])
    final_recall = float(recalls[-1]) if total_gt > 0 else 0.0
    denom = final_precision + final_recall
    f1 = (2.0 * final_precision * final_recall / denom) if denom > 0 else 0.0

    return ap, final_precision, final_recall, f1


def _as_tensor_scores(scores) -> torch.Tensor:
    """Coerce a scores array/list/tensor to a float 1-D CPU tensor."""
    if isinstance(scores, torch.Tensor):
        return scores.detach().to("cpu", dtype=torch.float32).reshape(-1)
    return torch.from_numpy(np.asarray(scores, dtype=np.float32).reshape(-1))


def compute_map(
    predictions: list[dict],
    targets: list[dict],
    iou_threshold: float = 0.5,
    iou_thresholds: list[float] | None = None,
) -> dict:
    """Compute mAP for a single foreground class (whale-call upcalls).

    IoU is computed with ``torchvision.ops.box_iou``. Predictions are matched
    to ground-truth boxes greedily in score order, a global precision-recall
    curve is built across all images, and AP is the 11-point interpolated area
    under that curve.

    Args:
        predictions: List of per-image dicts, each with keys ``boxes``
            (``[N, 4]``), ``scores`` (``[N]``) and optionally ``labels``.
        targets: List of per-image dicts, each with ``boxes`` (``[M, 4]``) and
            optionally ``labels``.
        iou_threshold: Primary IoU threshold used for ``mAP`` when
            ``iou_thresholds`` is not given.
        iou_thresholds: If provided, ``mAP`` is the mean AP over these
            thresholds (COCO mAP@[0.5:0.95] when set to ``np.arange(0.5, 1.0,
            0.05)``).

    Returns:
        Dict with ``mAP``, ``mAP_50``, ``mAP_75``, ``precision``, ``recall``
        and ``f1`` (all floats).
    """
    if len(predictions) != len(targets):
        raise ValueError(
            f"predictions ({len(predictions)}) and targets ({len(targets)}) "
            "must have the same length"
        )

    # mAP at the primary threshold (or mean over the sweep).
    if iou_thresholds is not None:
        aps = [_match_single_threshold(predictions, targets, t)[0] for t in iou_thresholds]
        m_ap = float(np.mean(aps)) if aps else 0.0
    else:
        m_ap = _match_single_threshold(predictions, targets, iou_threshold)[0]

    # Always report the standard reference points as well.
    ap50, precision, recall, f1 = _match_single_threshold(predictions, targets, 0.5)
    ap75 = _match_single_threshold(predictions, targets, 0.75)[0]

    return {
        "mAP": m_ap,
        "mAP_50": float(ap50),
        "mAP_75": float(ap75),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def compute_latency(
    model,
    sample_images: list[np.ndarray],
    n_warmup: int = 5,
    n_runs: int = 50,
) -> dict:
    """Measure single-image inference latency for a detector.

    Warms the model up ``n_warmup`` times, then times ``n_runs`` single-image
    ``model.predict`` calls with :func:`time.perf_counter`. When CUDA is
    available the device is synchronised around each timed call so GPU work is
    fully captured.

    Args:
        model: Detector exposing ``predict(image) -> dict``.
        sample_images: Images to cycle through while timing (must be non-empty).
        n_warmup: Number of warm-up iterations (not timed).
        n_runs: Number of timed iterations.

    Returns:
        Dict with ``mean_ms``, ``p50_ms``, ``p95_ms`` and ``real_time_factor``
        (``TILE_DURATION_S`` / mean latency in seconds).
    """
    if not sample_images:
        raise ValueError("sample_images must be non-empty")

    use_cuda = torch.cuda.is_available()

    def _sync() -> None:
        if use_cuda:
            torch.cuda.synchronize()

    # Warm up (JIT, kernel autotune, lazy init).
    for i in range(n_warmup):
        model.predict(sample_images[i % len(sample_images)])
    _sync()

    times_ms: list[float] = []
    for i in range(n_runs):
        img = sample_images[i % len(sample_images)]
        _sync()
        t0 = time.perf_counter()
        model.predict(img)
        _sync()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    real_time_factor = TILE_DURATION_S / (mean_ms / 1000.0) if mean_ms > 0 else float("inf")

    return {
        "mean_ms": mean_ms,
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "real_time_factor": float(real_time_factor),
    }
