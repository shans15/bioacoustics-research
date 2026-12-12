r"""Zero-shot Grounding DINO evaluation on whale-call test tiles.

Runs the open-vocabulary Grounding DINO detector (text-prompted, no training)
over all test tiles, computes mAP@0.5, prints the result, and saves a one-row
CSV. Runs on CPU/MPS — no GPU required for the zero-shot baseline.

Example:
    python scripts/cv_grounding_dino_zero_shot.py \\
        --data-dir data/cv/test \\
        --output outputs/cv/grounding_dino_zero_shot.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from whaledet.eval.metrics import compute_map

# Default text prompts for the open-vocabulary detector.
_DEFAULT_PROMPTS = [
    "north atlantic right whale upcall",
    "whale call",
    "upcall",
]


def _load_test_tiles(test_dir: Path) -> tuple[list[np.ndarray], list[dict]]:
    """Load test tiles and ground-truth boxes from a test directory.

    Args:
        test_dir: Directory of test tiles (passed to ``WhaleCallDataset``).

    Returns:
        Tuple ``(images, targets)``.
    """
    from whaledet.data.dataset import WhaleCallDataset

    dataset = WhaleCallDataset(test_dir, split="test")
    images: list[np.ndarray] = []
    targets: list[dict] = []
    for item in dataset:
        if isinstance(item, tuple):
            image, target = item[0], item[1]
        else:
            image, target = item["image"], item
        images.append(np.asarray(image))
        tgt = {"boxes": np.asarray(target["boxes"], dtype=np.float32).reshape(-1, 4)}
        if target.get("labels", None) is not None:
            tgt["labels"] = np.asarray(target["labels"]).reshape(-1)
        targets.append(tgt)
    return images, targets


def main() -> None:
    """Parse args, run zero-shot Grounding DINO, and report mAP@0.5."""
    parser = argparse.ArgumentParser(description="Grounding DINO zero-shot eval")
    parser.add_argument("--data-dir", type=Path, default=Path("data/cv/test"))
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/cv/grounding_dino_zero_shot.csv")
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=_DEFAULT_PROMPTS,
        help="Text prompts for the open-vocabulary detector.",
    )
    parser.add_argument("--box-threshold", type=float, default=0.25)
    args = parser.parse_args()

    try:
        from whaledet.models.grounding_dino import GroundingDINODetector
    except Exception as exc:  # noqa: BLE001
        print(f"[error] could not import Grounding DINO: {exc}")
        sys.exit(1)

    print(f"[info] loading test tiles from {args.data_dir}")
    images, targets = _load_test_tiles(args.data_dir)
    print(f"[info] loaded {len(images)} test tiles")
    if not images:
        print("[error] no test tiles found; aborting")
        sys.exit(1)

    try:
        model = GroundingDINODetector(
            prompts=args.prompts, box_threshold=args.box_threshold
        )
    except TypeError:
        model = GroundingDINODetector()

    print("[info] running zero-shot inference...")
    predictions = [model.predict(img) for img in images]
    metrics = compute_map(predictions, targets, iou_threshold=0.5)

    map50 = metrics["mAP_50"]
    print(f"\n[result] Grounding DINO zero-shot mAP@0.5 = {map50:.4f}")
    print(
        f"[result] precision={metrics['precision']:.4f} "
        f"recall={metrics['recall']:.4f} f1={metrics['f1']:.4f}"
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "model": "grounding_dino_zero_shot",
        "prompts": " | ".join(args.prompts),
        "box_threshold": args.box_threshold,
        "n_tiles": len(images),
        "mAP_50": map50,
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
    }
    pd.DataFrame([row]).to_csv(args.output, index=False)
    print(f"[info] saved {args.output}")


if __name__ == "__main__":
    main()
