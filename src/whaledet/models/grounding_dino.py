"""Grounding DINO: zero-shot, text-prompted open-vocabulary detector (HuggingFace)."""

from __future__ import annotations

import numpy as np

# Default text prompts for right whale upcalls.
DEFAULT_PROMPTS = [
    "north atlantic right whale upcall",
    "whale call",
    "upcall",
]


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


def _nms(
    boxes: np.ndarray, scores: np.ndarray, iou_threshold: float
) -> np.ndarray:
    """Pure-numpy greedy NMS. Returns indices of kept boxes (score-sorted)."""
    if boxes.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0, inter / union, 0.0)
        order = order[1:][iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


class GroundingDINODetector:
    """Grounding DINO: open-vocabulary object detector (zero-shot).

    No fine-tuning needed. Each text prompt is run through the model and the
    per-prompt detections are merged with greedy NMS.

    Args:
        model_name: HF model name. Default ``'IDEA-Research/grounding-dino-base'``.
        prompts: List of text prompts. Default :data:`DEFAULT_PROMPTS`.
        box_threshold: Box confidence threshold. Default 0.3.
        text_threshold: Text confidence threshold. Default 0.25.
        device: ``'cuda'``, ``'mps'`` or ``'cpu'``.
        nms_iou: IoU threshold for merging detections across prompts. Default 0.5.
    """

    def __init__(
        self,
        model_name: str = "IDEA-Research/grounding-dino-base",
        prompts: list[str] | None = None,
        box_threshold: float = 0.3,
        text_threshold: float = 0.25,
        device: str = "cpu",
        nms_iou: float = 0.5,
    ) -> None:
        try:
            import torch  # noqa: F401
            from transformers import (  # type: ignore
                AutoProcessor,
                AutoModelForZeroShotObjectDetection,
            )
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "GroundingDINODetector requires 'transformers' and 'torch'. "
                "Install them with: pip install transformers torch"
            ) from exc

        self.model_name = model_name
        self.prompts = list(prompts) if prompts is not None else list(DEFAULT_PROMPTS)
        self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self.device = device
        self.nms_iou = float(nms_iou)

        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _format_prompt(text: str) -> str:
        """Grounding DINO expects lowercased prompts ending in a period."""
        text = text.strip().lower()
        if not text.endswith("."):
            text = text + "."
        return text

    def _run_one(self, img: np.ndarray, prompt: str):
        """Run inference for a single (image, prompt) pair. Returns (boxes, scores)."""
        import torch
        from PIL import Image

        pil = Image.fromarray(img)
        text = self._format_prompt(prompt)
        inputs = self.processor(images=pil, text=text, return_tensors="pt").to(
            self.device
        )
        with torch.no_grad():
            outputs = self.model(**inputs)
        target_sizes = [(img.shape[0], img.shape[1])]  # (height, width)
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            box_threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=target_sizes,
        )[0]
        boxes = results["boxes"].detach().cpu().numpy().astype(np.float32)
        scores = results["scores"].detach().cpu().numpy().astype(np.float32)
        return boxes, scores

    def predict(self, image: np.ndarray) -> dict:
        """Zero-shot detect upcalls in a single image.

        Runs inference with each prompt in ``self.prompts`` and merges the
        results with NMS.

        Args:
            image: ``[H, W, 3]`` uint8 spectrogram image.

        Returns:
            Dict with ``boxes`` ``[N, 4]`` float32 (x1y1x2y2 pixels),
            ``scores`` ``[N]`` float32, ``labels`` ``[N]`` int64.
        """
        img = _to_hwc_uint8(image)
        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        for prompt in self.prompts:
            boxes, scores = self._run_one(img, prompt)
            if boxes.shape[0] > 0:
                all_boxes.append(boxes)
                all_scores.append(scores)

        if not all_boxes:
            return self._empty()

        boxes = np.concatenate(all_boxes, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        keep = _nms(boxes, scores, self.nms_iou)
        boxes, scores = boxes[keep], scores[keep]
        labels = np.ones((boxes.shape[0],), dtype=np.int64)
        return {"boxes": boxes, "scores": scores, "labels": labels}

    def predict_batch(self, images: list[np.ndarray]) -> list[dict]:
        """Run :meth:`predict` on a list of images.

        Args:
            images: List of ``[H, W, 3]`` uint8 spectrogram images.

        Returns:
            List of result dicts, one per image.
        """
        return [self.predict(img) for img in images]

    @staticmethod
    def _empty() -> dict:
        return {
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "labels": np.zeros((0,), dtype=np.int64),
        }
