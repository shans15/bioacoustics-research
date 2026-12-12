"""Faster R-CNN (ResNet-50 FPN) fine-tuned for single-class upcall detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import torch
    from torch.utils.data import DataLoader  # noqa: F401 (type hint only)

    _TORCH_AVAILABLE = True
    _TORCH_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover
    _TORCH_AVAILABLE = False
    _TORCH_IMPORT_ERROR = exc


# Background + upcall.
NUM_CLASSES = 2
UPCALL_LABEL = 1


def _require_torch() -> None:
    if not _TORCH_AVAILABLE:
        raise ImportError(
            "FasterRCNNDetector requires 'torch' and 'torchvision'. "
            "Install them with: pip install torch torchvision"
        ) from _TORCH_IMPORT_ERROR


def _build_model(num_classes: int = NUM_CLASSES):
    _require_torch()
    try:
        from torchvision.models.detection import fasterrcnn_resnet50_fpn
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "FasterRCNNDetector requires 'torchvision'. "
            "Install it with: pip install torchvision"
        ) from exc

    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def _image_to_tensor(image: np.ndarray):
    """Convert an [H, W, 3] uint8 (or CHW/float) image to a float32 CHW tensor in [0, 1]."""
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        chw = arr.astype(np.float32)
    elif arr.ndim == 2:
        chw = np.stack([arr] * 3, axis=0).astype(np.float32)
    elif arr.ndim == 3 and arr.shape[-1] == 3:
        chw = np.transpose(arr, (2, 0, 1)).astype(np.float32)
    else:
        raise ValueError(f"Expected [H,W,3] image, got shape {arr.shape}")
    if chw.max() > 1.0:
        chw = chw / 255.0
    return torch.from_numpy(np.ascontiguousarray(chw))


class FasterRCNNDetector:
    """Faster R-CNN with a ResNet-50 FPN backbone, fine-tuned for 1 class + background.

    Uses ``torchvision.models.detection.fasterrcnn_resnet50_fpn(weights='DEFAULT')``
    and replaces the box predictor head for ``num_classes=2`` (background + upcall).

    Args:
        weights_path: Optional path to a fine-tuned checkpoint to load.
        score_threshold: Minimum score to keep a detection. Default 0.5.
        device: ``'cuda'``, ``'mps'`` or ``'cpu'``.
    """

    def __init__(
        self,
        weights_path: str | Path | None = None,
        score_threshold: float = 0.5,
        device: str = "cpu",
    ) -> None:
        _require_torch()
        self.score_threshold = float(score_threshold)
        self.device = torch.device(device)
        self.model = _build_model(NUM_CLASSES).to(self.device)
        if weights_path is not None:
            self.load(weights_path)

    def predict(self, image: np.ndarray) -> dict:
        """Detect upcalls in a single image.

        Args:
            image: ``[H, W, 3]`` uint8 spectrogram image.

        Returns:
            Dict with ``boxes`` ``[N, 4]`` float32 (x1y1x2y2 pixels),
            ``scores`` ``[N]`` float32, ``labels`` ``[N]`` int64.
        """
        self.model.eval()
        tensor = _image_to_tensor(image).to(self.device)
        with torch.no_grad():
            outputs = self.model([tensor])
        out = outputs[0]
        boxes = out["boxes"].detach().cpu().numpy().astype(np.float32)
        scores = out["scores"].detach().cpu().numpy().astype(np.float32)
        labels = out["labels"].detach().cpu().numpy().astype(np.int64)

        keep = scores >= self.score_threshold
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        if boxes.shape[0] == 0:
            boxes = np.zeros((0, 4), dtype=np.float32)
            scores = np.zeros((0,), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)
        return {"boxes": boxes, "scores": scores, "labels": labels}

    def train(
        self,
        dataloader_train,
        dataloader_val=None,
        epochs: int = 10,
        lr: float = 0.005,
    ) -> None:
        """Fine-tune the detector, keeping the best checkpoint by val mAP.

        The dataloaders must yield ``(images, targets)`` where ``images`` is a
        list of CHW float tensors and ``targets`` is a list of dicts with
        ``boxes`` ``[N,4]`` (x1y1x2y2) and ``labels`` ``[N]`` tensors — the
        standard torchvision detection format.

        Args:
            dataloader_train: Training ``DataLoader``.
            dataloader_val: Optional validation ``DataLoader`` for mAP tracking.
            epochs: Number of epochs.
            lr: SGD learning rate.
        """
        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)
        lr_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, epochs // 3), gamma=0.1
        )

        best_map = -1.0
        self._best_state = None

        for epoch in range(epochs):
            self.model.train()
            running = 0.0
            n_batches = 0
            for images, targets in dataloader_train:
                images = [img.to(self.device) for img in images]
                targets = [
                    {k: v.to(self.device) for k, v in t.items()} for t in targets
                ]
                loss_dict = self.model(images, targets)
                loss = sum(loss_dict.values())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                running += float(loss.detach().cpu())
                n_batches += 1
            lr_scheduler.step()
            avg_loss = running / max(1, n_batches)

            if dataloader_val is not None:
                val_map = self._evaluate_map(dataloader_val)
                print(
                    f"[faster-rcnn] epoch {epoch + 1}/{epochs} "
                    f"loss={avg_loss:.4f} val_mAP={val_map:.4f}"
                )
                if val_map > best_map:
                    best_map = val_map
                    self._best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in self.model.state_dict().items()
                    }
            else:
                print(
                    f"[faster-rcnn] epoch {epoch + 1}/{epochs} loss={avg_loss:.4f}"
                )

        # Restore the best weights if we tracked validation mAP.
        if self._best_state is not None:
            self.model.load_state_dict(self._best_state)

    @torch.no_grad()
    def _evaluate_map(self, dataloader) -> float:
        """Compute a simple mean IoU-based proxy mAP@0.5 over the val set.

        Uses torchmetrics if available for a proper COCO mAP; otherwise falls
        back to a mean best-IoU proxy so training can still select a checkpoint.
        """
        self.model.eval()
        try:
            from torchmetrics.detection.mean_ap import MeanAveragePrecision

            metric = MeanAveragePrecision(box_format="xyxy")
            for images, targets in dataloader:
                images = [img.to(self.device) for img in images]
                outputs = self.model(images)
                preds = [
                    {
                        "boxes": o["boxes"].detach().cpu(),
                        "scores": o["scores"].detach().cpu(),
                        "labels": o["labels"].detach().cpu(),
                    }
                    for o in outputs
                ]
                gts = [
                    {
                        "boxes": t["boxes"].detach().cpu(),
                        "labels": t["labels"].detach().cpu(),
                    }
                    for t in targets
                ]
                metric.update(preds, gts)
            result = metric.compute()
            return float(result["map"])
        except Exception:
            return self._iou_proxy(dataloader)

    @torch.no_grad()
    def _iou_proxy(self, dataloader) -> float:
        from torchvision.ops import box_iou

        ious: list[float] = []
        self.model.eval()
        for images, targets in dataloader:
            images = [img.to(self.device) for img in images]
            outputs = self.model(images)
            for out, tgt in zip(outputs, targets):
                pred_boxes = out["boxes"].detach().cpu()
                gt_boxes = tgt["boxes"].detach().cpu()
                if len(gt_boxes) == 0:
                    continue
                if len(pred_boxes) == 0:
                    ious.append(0.0)
                    continue
                iou = box_iou(gt_boxes, pred_boxes)
                ious.append(float(iou.max(dim=1).values.mean()))
        return float(np.mean(ious)) if ious else 0.0

    def save(self, path: str | Path) -> None:
        """Save model weights to ``path``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), str(path))

    def load(self, path: str | Path) -> None:
        """Load model weights from ``path``."""
        state = torch.load(str(path), map_location=self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device)
