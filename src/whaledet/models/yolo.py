"""YOLOv8 wrapper for single-class upcall detection (via ultralytics)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _import_ultralytics():
    try:
        from ultralytics import YOLO  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "YOLODetector requires the 'ultralytics' package. "
            "Install it with: pip install ultralytics"
        ) from exc
    return YOLO


def _to_hwc_uint8(image: np.ndarray) -> np.ndarray:
    """Normalise an input image to an [H, W, 3] uint8 array (RGB)."""
    arr = np.asarray(image)
    # Accept CHW float tensors too.
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected [H,W,3] image, got shape {np.asarray(image).shape}")
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


class YOLODetector:
    """YOLOv8 wrapper for single-class upcall detection.

    Args:
        weights: Path to a ``.pt`` checkpoint, or a pretrained name such as
            ``'yolov8n.pt'`` / ``'yolov8s.pt'``.
        conf_threshold: Confidence threshold. Default 0.25.
        iou_threshold: NMS IoU threshold. Default 0.45.
        device: ``'cuda'``, ``'mps'`` or ``'cpu'``.

    Fine-tuning: call :meth:`train` with a YOLO-format ``dataset.yaml`` to run
    ultralytics training.
    """

    def __init__(
        self,
        weights: str = "yolov8s.pt",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = "cpu",
    ) -> None:
        YOLO = _import_ultralytics()
        self.weights = weights
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.device = device
        self.model = YOLO(weights)

    def predict(self, image: np.ndarray) -> dict:
        """Detect upcalls in a single image.

        Args:
            image: ``[H, W, 3]`` uint8 spectrogram image.

        Returns:
            Dict with ``boxes`` ``[N, 4]`` float32 (x1y1x2y2 pixels),
            ``scores`` ``[N]`` float32, ``labels`` ``[N]`` int64.
        """
        img = _to_hwc_uint8(image)
        results = self.model.predict(
            source=img,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )
        return self._parse_results(results)

    @staticmethod
    def _parse_results(results) -> dict:
        if not results:
            return {
                "boxes": np.zeros((0, 4), dtype=np.float32),
                "scores": np.zeros((0,), dtype=np.float32),
                "labels": np.zeros((0,), dtype=np.int64),
            }
        res = results[0]
        boxes_obj = getattr(res, "boxes", None)
        if boxes_obj is None or len(boxes_obj) == 0:
            return {
                "boxes": np.zeros((0, 4), dtype=np.float32),
                "scores": np.zeros((0,), dtype=np.float32),
                "labels": np.zeros((0,), dtype=np.int64),
            }
        xyxy = boxes_obj.xyxy.detach().cpu().numpy().astype(np.float32)
        conf = boxes_obj.conf.detach().cpu().numpy().astype(np.float32)
        # Report every detection as the single upcall class (label 1), matching
        # the benchmark's class convention regardless of YOLO's internal index.
        labels = np.ones((xyxy.shape[0],), dtype=np.int64)
        return {"boxes": xyxy, "scores": conf, "labels": labels}

    def train(
        self,
        data_yaml: str,
        epochs: int = 50,
        imgsz: int = 512,
        **kwargs,
    ) -> None:
        """Fine-tune on a YOLO-format dataset.

        Args:
            data_yaml: Path to a YOLO ``dataset.yaml`` (defines ``train``,
                ``val`` image dirs and ``names``).
            epochs: Number of training epochs.
            imgsz: Training image size.
            **kwargs: Extra arguments forwarded to ``ultralytics`` ``train()``
                (e.g. ``batch``, ``lr0``, ``project``, ``name``).
        """
        data_path = Path(data_yaml)
        if not data_path.exists():
            raise FileNotFoundError(f"YOLO dataset yaml not found: {data_yaml}")
        self.model.train(
            data=str(data_path),
            epochs=int(epochs),
            imgsz=int(imgsz),
            device=self.device,
            **kwargs,
        )
