"""RT-DETR wrapper: ultralytics first, HuggingFace transformers fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _to_hwc_uint8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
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


class RTDETRDetector:
    """RT-DETR: Real-time Detection Transformer.

    Loads via ultralytics (``rtdetr-l.pt`` etc.) when that backend is available,
    otherwise via HuggingFace ``transformers`` (``PekingU/rtdetr_r50vd``).

    Args:
        weights: ``'rtdetr-l.pt'`` for ultralytics, or an HF model name for the
            transformers backend.
        backend: ``'ultralytics'`` or ``'transformers'``. If ``None`` (default),
            ultralytics is tried first, then transformers.
        conf_threshold: Confidence threshold. Default 0.5.
        device: ``'cuda'``, ``'mps'`` or ``'cpu'``.
    """

    def __init__(
        self,
        weights: str = "rtdetr-l.pt",
        backend: str | None = None,
        conf_threshold: float = 0.5,
        device: str = "cpu",
    ) -> None:
        self.weights = weights
        self.conf_threshold = float(conf_threshold)
        self.device = device
        self.backend = self._select_backend(backend, weights)

        if self.backend == "ultralytics":
            self._init_ultralytics(weights)
        else:
            self._init_transformers(weights)

    # ---- backend selection -------------------------------------------------
    @staticmethod
    def _select_backend(backend: str | None, weights: str) -> str:
        if backend == "ultralytics":
            return "ultralytics"
        if backend == "transformers":
            return "transformers"
        # Auto: prefer ultralytics if installed.
        try:
            import ultralytics  # noqa: F401

            return "ultralytics"
        except Exception:
            try:
                import transformers  # noqa: F401

                return "transformers"
            except Exception as exc:  # pragma: no cover
                raise ImportError(
                    "RTDETRDetector needs either 'ultralytics' or 'transformers'. "
                    "Install one with: pip install ultralytics  (or)  "
                    "pip install transformers torch"
                ) from exc

    # ---- ultralytics backend ----------------------------------------------
    def _init_ultralytics(self, weights: str) -> None:
        try:
            from ultralytics import RTDETR  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "The ultralytics backend requires 'ultralytics'. "
                "Install it with: pip install ultralytics"
            ) from exc
        self.model = RTDETR(weights)

    # ---- transformers backend ---------------------------------------------
    def _init_transformers(self, model_name: str) -> None:
        try:
            import torch  # noqa: F401
            from transformers import (  # type: ignore
                AutoModelForObjectDetection,
                AutoImageProcessor,
            )
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "The transformers backend requires 'transformers' and 'torch'. "
                "Install them with: pip install transformers torch"
            ) from exc
        hf_name = (
            model_name
            if "/" in model_name and not model_name.endswith(".pt")
            else "PekingU/rtdetr_r50vd"
        )
        self.hf_name = hf_name
        self.processor = AutoImageProcessor.from_pretrained(hf_name)
        self.model = AutoModelForObjectDetection.from_pretrained(hf_name)
        self.model.to(self.device)
        self.model.eval()

    # ---- inference ---------------------------------------------------------
    def predict(self, image: np.ndarray) -> dict:
        """Detect upcalls in a single image.

        Args:
            image: ``[H, W, 3]`` uint8 spectrogram image.

        Returns:
            Dict with ``boxes`` ``[N, 4]`` float32 (x1y1x2y2 pixels),
            ``scores`` ``[N]`` float32, ``labels`` ``[N]`` int64.
        """
        img = _to_hwc_uint8(image)
        if self.backend == "ultralytics":
            return self._predict_ultralytics(img)
        return self._predict_transformers(img)

    def _predict_ultralytics(self, img: np.ndarray) -> dict:
        results = self.model.predict(
            source=img, conf=self.conf_threshold, device=self.device, verbose=False
        )
        if not results or getattr(results[0], "boxes", None) is None:
            return self._empty()
        boxes_obj = results[0].boxes
        if len(boxes_obj) == 0:
            return self._empty()
        xyxy = boxes_obj.xyxy.detach().cpu().numpy().astype(np.float32)
        conf = boxes_obj.conf.detach().cpu().numpy().astype(np.float32)
        labels = np.ones((xyxy.shape[0],), dtype=np.int64)
        return {"boxes": xyxy, "scores": conf, "labels": labels}

    def _predict_transformers(self, img: np.ndarray) -> dict:
        import torch

        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        # (height, width) target size for post-processing.
        target_sizes = torch.tensor([[img.shape[0], img.shape[1]]]).to(self.device)
        processed = self.processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=self.conf_threshold
        )[0]
        boxes = processed["boxes"].detach().cpu().numpy().astype(np.float32)
        scores = processed["scores"].detach().cpu().numpy().astype(np.float32)
        if boxes.shape[0] == 0:
            return self._empty()
        labels = np.ones((boxes.shape[0],), dtype=np.int64)
        return {"boxes": boxes, "scores": scores, "labels": labels}

    @staticmethod
    def _empty() -> dict:
        return {
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "labels": np.zeros((0,), dtype=np.int64),
        }

    # ---- training ----------------------------------------------------------
    def train(
        self,
        data_yaml: str,
        epochs: int = 50,
        imgsz: int = 512,
        **kwargs,
    ) -> None:
        """Fine-tune via the ultralytics trainer.

        Only the ultralytics backend supports training here.

        Args:
            data_yaml: Path to a YOLO-format ``dataset.yaml``.
            epochs: Number of epochs.
            imgsz: Training image size.
            **kwargs: Extra ultralytics ``train()`` arguments.
        """
        if self.backend != "ultralytics":
            raise RuntimeError(
                "RTDETRDetector.train is only supported with the ultralytics "
                "backend. Re-instantiate with backend='ultralytics'."
            )
        data_path = Path(data_yaml)
        if not data_path.exists():
            raise FileNotFoundError(f"RT-DETR dataset yaml not found: {data_yaml}")
        self.model.train(
            data=str(data_path),
            epochs=int(epochs),
            imgsz=int(imgsz),
            device=self.device,
            **kwargs,
        )
