r"""Full whale-call detection benchmark (CAP 6415).

Loads test tiles, runs each requested detector, and reports mAP, latency and
real-time factor. For the best-mAP model it additionally sweeps spectrogram
compression. Results are written to ``outputs/cv/results.csv`` (and appended to
``outputs/cv/summary.md``) and the markdown table is printed.

Example:
    python scripts/cv_benchmark.py \\
        --data-dir data/cv \\
        --models classical yolo fasterrcnn rtdetr grounding_dino \\
        --skip-train \\
        --output-dir outputs/cv

Each model's dependencies are imported lazily; a model whose deps are missing is
skipped with a warning rather than aborting the whole run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from whaledet.eval.compression import compress_and_detect, plot_compression_curve
from whaledet.eval.metrics import compute_latency, compute_map
from whaledet.eval.report import _to_markdown, make_results_table, plot_latency_vs_map

# Map CLI model name -> (module path, class name). Imported lazily so a missing
# optional dependency only skips that one model.
_MODEL_REGISTRY: dict[str, tuple[str, str]] = {
    "classical": ("whaledet.models.classical", "ClassicalDetector"),
    "yolo": ("whaledet.models.yolo", "YOLODetector"),
    "fasterrcnn": ("whaledet.models.fasterrcnn", "FasterRCNNDetector"),
    "rtdetr": ("whaledet.models.rtdetr", "RTDETRDetector"),
    "grounding_dino": ("whaledet.models.grounding_dino", "GroundingDINODetector"),
}

_QUALITY_LEVELS = [10, 20, 30, 50, 70, 90, 100]


def _load_test_tiles(data_dir: Path) -> tuple[list[np.ndarray], list[dict]]:
    """Load test-split tiles and their ground-truth boxes.

    Uses :class:`whaledet.data.dataset.WhaleCallDataset` over ``data_dir/test``.
    Each dataset item is expected to yield an image and a target dict with
    ``boxes`` (and optionally ``labels``).

    Args:
        data_dir: Benchmark data root (``data/cv``); test tiles live under
            ``data_dir/test``.

    Returns:
        Tuple ``(images, targets)`` where ``images`` are HxWx3 arrays and
        ``targets`` are ``{'boxes': [M,4], 'labels': [M]}`` dicts.
    """
    from whaledet.data.dataset import WhaleCallDataset

    test_root = data_dir / "test"
    dataset = WhaleCallDataset(test_root, split="test")

    images: list[np.ndarray] = []
    targets: list[dict] = []
    for item in dataset:
        # Support both (image, target) tuples and dict-style items.
        if isinstance(item, tuple):
            image, target = item[0], item[1]
        else:
            image, target = item["image"], item
        images.append(np.asarray(image))
        boxes = target["boxes"]
        labels = target.get("labels", None)
        tgt = {"boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 4)}
        if labels is not None:
            tgt["labels"] = np.asarray(labels).reshape(-1)
        targets.append(tgt)

    return images, targets


def _init_model(name: str, data_dir: Path, skip_train: bool):
    """Instantiate a detector by name, or ``None`` if its deps are missing.

    Args:
        name: Registry key (e.g. ``"yolo"``).
        data_dir: Benchmark data root, forwarded to the model constructor.
        skip_train: When True, load an existing checkpoint instead of training.

    Returns:
        The model instance, or ``None`` if import/initialisation failed.
    """
    module_path, cls_name = _MODEL_REGISTRY[name]
    try:
        import importlib

        module = importlib.import_module(module_path)
        cls = getattr(module, cls_name)
    except Exception as exc:  # noqa: BLE001 - deliberately broad: skip on any import error
        print(f"[warn] skipping '{name}': could not import {module_path} ({exc})")
        return None

    try:
        return cls(data_dir=data_dir, skip_train=skip_train)
    except TypeError:
        # Model constructor may not accept these kwargs; fall back to no-arg.
        try:
            return cls()
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] skipping '{name}': could not initialise ({exc})")
            return None
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] skipping '{name}': could not initialise ({exc})")
        return None


def _evaluate_model(model, images: list[np.ndarray], targets: list[dict]) -> dict:
    """Run a detector over all test images and compute metrics.

    Args:
        model: Detector exposing ``predict(image) -> dict``.
        images: Test images.
        targets: Aligned ground-truth dicts.

    Returns:
        Merged metrics dict (mAP block + latency block).
    """
    predictions = [model.predict(img) for img in images]
    map_metrics = compute_map(
        predictions,
        targets,
        iou_thresholds=list(np.arange(0.5, 1.0, 0.05)),
    )
    latency = compute_latency(model, images, n_warmup=5, n_runs=min(50, len(images)))
    return {**map_metrics, **latency}


def main() -> None:
    """Parse args, run the benchmark, and report results."""
    parser = argparse.ArgumentParser(description="Whale-call detection benchmark")
    parser.add_argument("--data-dir", type=Path, default=Path("data/cv"))
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(_MODEL_REGISTRY.keys()),
        choices=list(_MODEL_REGISTRY.keys()),
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Use existing checkpoints instead of training.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cv"))
    parser.add_argument(
        "--no-compression",
        action="store_true",
        help="Skip the compression-robustness sweep.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[info] loading test tiles from {args.data_dir / 'test'}")
    images, targets = _load_test_tiles(args.data_dir)
    print(f"[info] loaded {len(images)} test tiles")
    if not images:
        print("[error] no test tiles found; aborting")
        sys.exit(1)

    results: dict[str, dict] = {}
    models: dict[str, object] = {}
    for name in args.models:
        print(f"[info] === {name} ===")
        model = _init_model(name, args.data_dir, args.skip_train)
        if model is None:
            continue
        models[name] = model
        try:
            results[name] = _evaluate_model(model, images, targets)
            m = results[name]
            print(
                f"[info] {name}: mAP@0.5={m['mAP_50']:.4f} "
                f"mAP@[.5:.95]={m['mAP']:.4f} mean={m['mean_ms']:.1f}ms "
                f"RTF={m['real_time_factor']:.1f}x"
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] evaluation failed for '{name}': {exc}")

    if not results:
        print("[error] no models produced results; aborting")
        sys.exit(1)

    # Compression sweep on the best-mAP model.
    if not args.no_compression:
        best_name = max(results, key=lambda k: results[k].get("mAP_50", 0.0))
        print(f"[info] compression sweep on best model: {best_name}")
        try:
            df_comp = compress_and_detect(
                models[best_name], images, targets, _QUALITY_LEVELS
            )
            comp_csv = args.output_dir / f"compression_{best_name}.csv"
            df_comp.to_csv(comp_csv, index=False)
            plot_compression_curve(
                df_comp, args.output_dir / f"compression_{best_name}.png"
            )
            print(f"[info] wrote {comp_csv}")
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] compression sweep failed: {exc}")

    df = make_results_table(
        results,
        results_csv=args.output_dir / "results.csv",
        summary_md=args.output_dir / "summary.md",
    )
    try:
        plot_latency_vs_map(df, args.output_dir / "latency_vs_map.png")
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] latency-vs-map plot failed: {exc}")

    print("\n=== Benchmark results ===")
    print(_to_markdown(df.round(4)))
    print(f"\n[info] results written to {args.output_dir / 'results.csv'}")


if __name__ == "__main__":
    main()
