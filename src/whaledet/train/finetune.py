"""Dataset preparation for fine-tuning the learned detectors.

Converts audio files + Raven-derived bounding boxes into the on-disk formats
the detector trainers expect:

* YOLO  — one ``.jpg`` + one ``.txt`` (``class cx cy w h`` normalised) per tile,
  plus a ``dataset.yaml``.
* COCO  — a single annotations JSON (images / annotations / categories),
  used by Faster R-CNN and RT-DETR.

Both share one tiling pass over each audio file. Tiling and box projection are
delegated to the data layer (:mod:`whaledet.data.tiles`).

``boxes_df`` is expected to carry (at minimum) these columns, as produced by
:func:`whaledet.data.raven.load_raven_boxes`:

    audio_file : str   source audio path/stem the box belongs to
    begin_s    : float event start time (seconds, within the file)
    end_s      : float event end time (seconds)
    low_hz     : float lower frequency bound
    high_hz    : float upper frequency bound

A single foreground category, ``"upcall"`` (class id 0), is assumed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from whaledet.data.tiles import boxes_to_pixels, make_tile

# Single foreground class for right-whale upcalls.
_CLASS_ID = 0
_CLASS_NAME = "upcall"


def _file_key(path: Path) -> str:
    """Return the stem used to join an audio file to ``boxes_df.audio_file``."""
    return Path(path).stem


def _tile_starts(duration_s: float, tile_duration_s: float, tile_stride_s: float) -> list[float]:
    """Compute sliding-window tile start times covering ``[0, duration_s]``.

    Args:
        duration_s: Length of the audio file in seconds.
        tile_duration_s: Tile length in seconds.
        tile_stride_s: Hop between consecutive tile starts in seconds.

    Returns:
        Ascending list of start times. Always includes ``0.0``; a final partial
        tile is included so the end of the file is covered.
    """
    if duration_s <= tile_duration_s:
        return [0.0]
    starts: list[float] = []
    t = 0.0
    while t + tile_duration_s <= duration_s + 1e-6:
        starts.append(round(t, 6))
        t += tile_stride_s
    # Ensure the tail is covered by a final flush-right tile.
    last = round(duration_s - tile_duration_s, 6)
    if starts and last > starts[-1] + 1e-6:
        starts.append(last)
    return starts


def _boxes_for_file(boxes_df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Select rows of ``boxes_df`` belonging to a given audio-file key."""
    if "audio_file" not in boxes_df.columns:
        raise KeyError("boxes_df must contain an 'audio_file' column")
    col = boxes_df["audio_file"].map(lambda v: Path(str(v)).stem)
    return boxes_df[col == key]


def _iter_tiles(
    audio_files: list[Path],
    boxes_df: pd.DataFrame,
    tile_duration_s: float,
    tile_stride_s: float,
):
    """Yield ``(tile_index, image_uint8, pixel_boxes)`` for every tile.

    ``image_uint8`` is an ``HxWx3`` ``uint8`` spectrogram image. ``pixel_boxes``
    is an ``[N, 4]`` float array in ``[x1, y1, x2, y2]`` pixel coordinates (may
    be empty for background tiles).

    Yields:
        Tuples ``(idx, image, boxes_px, audio_path, start_s)``.
    """
    idx = 0
    for audio_path in audio_files:
        key = _file_key(audio_path)
        file_boxes = _boxes_for_file(boxes_df, key)

        # make_tile returns (image, meta) where meta carries tile geometry and
        # total duration. We probe duration from the first tile at t=0.
        first_image, first_meta = make_tile(
            audio_path, start_s=0.0, duration_s=tile_duration_s
        )
        duration_s = float(first_meta.get("file_duration_s", tile_duration_s))

        for start_s in _tile_starts(duration_s, tile_duration_s, tile_stride_s):
            if start_s == 0.0:
                image, meta = first_image, first_meta
            else:
                image, meta = make_tile(
                    audio_path, start_s=start_s, duration_s=tile_duration_s
                )

            tile_end = start_s + tile_duration_s
            in_tile = file_boxes[
                (file_boxes["end_s"] > start_s) & (file_boxes["begin_s"] < tile_end)
            ]
            boxes_px = boxes_to_pixels(in_tile, meta)
            boxes_px = np.asarray(boxes_px, dtype=np.float32).reshape(-1, 4)

            yield idx, np.asarray(image), boxes_px, audio_path, start_s
            idx += 1


def _save_image(image: np.ndarray, path: Path) -> tuple[int, int]:
    """Save an array as a JPEG and return ``(width, height)``."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    pil = Image.fromarray(arr, mode="RGB")
    path.parent.mkdir(parents=True, exist_ok=True)
    pil.save(path, format="JPEG", quality=95)
    return pil.width, pil.height


def prepare_yolo_dataset(
    audio_files: list[Path],
    boxes_df: pd.DataFrame,
    out_dir: Path,
    split: str = "train",
    tile_duration_s: float = 10.0,
    tile_stride_s: float = 5.0,
) -> str:
    """Write a YOLO-format dataset under ``out_dir``.

    Produces ``out_dir/images/<split>/*.jpg`` and
    ``out_dir/labels/<split>/*.txt`` (one label file per image, YOLO
    ``class cx cy w h`` with all values normalised to ``[0, 1]``), plus an
    ``out_dir/dataset.yaml`` describing the single ``upcall`` class.

    Args:
        audio_files: Audio files to tile.
        boxes_df: Bounding boxes (see module docstring for the schema).
        out_dir: Dataset root directory.
        split: ``"train"`` or ``"val"``.
        tile_duration_s: Tile length in seconds.
        tile_stride_s: Hop between tiles in seconds.

    Returns:
        Path (as a string) to the written ``dataset.yaml``.
    """
    out_dir = Path(out_dir)
    img_dir = out_dir / "images" / split
    lbl_dir = out_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    for _idx, image, boxes_px, audio_path, start_s in _iter_tiles(
        audio_files, boxes_df, tile_duration_s, tile_stride_s
    ):
        stem = f"{_file_key(audio_path)}_{int(round(start_s * 1000)):08d}"
        img_path = img_dir / f"{stem}.jpg"
        w, h = _save_image(image, img_path)

        lines: list[str] = []
        for x1, y1, x2, y2 in boxes_px:
            cx = ((x1 + x2) / 2.0) / w
            cy = ((y1 + y2) / 2.0) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            # Clamp to the valid normalised range.
            cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
            bw, bh = min(max(bw, 0.0), 1.0), min(max(bh, 0.0), 1.0)
            lines.append(f"{_CLASS_ID} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    yaml_path = out_dir / "dataset.yaml"
    yaml_text = (
        f"path: {out_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        f"names: ['{_CLASS_NAME}']\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return str(yaml_path)


def prepare_coco_dataset(
    audio_files: list[Path],
    boxes_df: pd.DataFrame,
    out_dir: Path,
    split: str = "train",
    tile_duration_s: float = 10.0,
    tile_stride_s: float = 5.0,
) -> dict:
    """Write a COCO-format dataset under ``out_dir`` and return the dict.

    Produces ``out_dir/images/<split>/*.jpg`` and
    ``out_dir/annotations/instances_<split>.json`` (standard COCO layout with a
    single ``upcall`` category). Boxes are stored as COCO ``[x, y, w, h]``.

    Args:
        audio_files: Audio files to tile.
        boxes_df: Bounding boxes (see module docstring for the schema).
        out_dir: Dataset root directory.
        split: ``"train"`` or ``"val"``.
        tile_duration_s: Tile length in seconds.
        tile_stride_s: Hop between tiles in seconds.

    Returns:
        The COCO annotations dict that was serialised to JSON.
    """
    out_dir = Path(out_dir)
    img_dir = out_dir / "images" / split
    ann_dir = out_dir / "annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    images: list[dict] = []
    annotations: list[dict] = []
    ann_id = 1

    for idx, image, boxes_px, audio_path, start_s in _iter_tiles(
        audio_files, boxes_df, tile_duration_s, tile_stride_s
    ):
        stem = f"{_file_key(audio_path)}_{int(round(start_s * 1000)):08d}"
        file_name = f"{stem}.jpg"
        w, h = _save_image(image, img_dir / file_name)

        image_id = idx + 1
        images.append(
            {
                "id": image_id,
                "file_name": file_name,
                "width": int(w),
                "height": int(h),
            }
        )

        for x1, y1, x2, y2 in boxes_px:
            bw = float(max(x2 - x1, 0.0))
            bh = float(max(y2 - y1, 0.0))
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": _CLASS_ID + 1,  # COCO category ids are 1-based.
                    "bbox": [float(x1), float(y1), bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco = {
        "info": {"description": "DCLDE 2013 right-whale upcalls", "split": split},
        "images": images,
        "annotations": annotations,
        "categories": [{"id": _CLASS_ID + 1, "name": _CLASS_NAME, "supercategory": "call"}],
    }

    ann_path = ann_dir / f"instances_{split}.json"
    ann_path.write_text(json.dumps(coco), encoding="utf-8")
    return coco
