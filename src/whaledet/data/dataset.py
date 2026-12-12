"""Torch Dataset serving spectrogram tiles with detection targets.

Each item is an RGB spectrogram tile (rendered on the fly from audio) paired
with a torchvision-style target dict holding pixel-space boxes and labels. The
dataset builds a tile index up front by sliding a fixed-duration window over
every audio file; tiles containing at least one annotation box are always
kept, and background (box-free) tiles are subsampled at a configurable ratio.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from whaledet.data.raven import boxes_for_file
from whaledet.data.tiles import make_tile

# Single foreground class label (upcall). Detectors reserve 0 for background.
_UPCALL_LABEL = 1


class WhaleCallDataset(Dataset):
    """Spectrogram-tile detection dataset for right-whale upcalls.

    Args:
        audio_files: Paths to the source audio files.
        boxes_df: Combined box DataFrame (e.g. from
            :func:`whaledet.data.raven.load_raven_boxes`), with columns
            ``begin_s``, ``end_s``, ``low_hz``, ``high_hz`` and ``file_path``.
        tile_duration_s: Seconds of audio per tile.
        tile_stride_s: Stride in seconds between consecutive tile starts
            (``< tile_duration_s`` gives overlapping tiles).
        sr: Target sample rate for spectrogram rendering.
        n_fft: FFT size.
        hop_length: STFT hop length.
        f_min: Lowest frequency (Hz) kept.
        f_max: Highest frequency (Hz) kept.
        bg_ratio: Fraction of background (box-free) tiles to retain, relative
            to the number of positive tiles. ``0.0`` keeps none; ``1.0`` keeps
            up to as many background tiles as positive tiles.
        transforms: Optional callable applied to the ``[3, H, W]`` image tensor.
        seed: RNG seed for background-tile sampling.

    Note:
        Audio durations are probed with ``librosa.get_duration`` at
        construction time, so the audio files must be readable then.
    """

    def __init__(
        self,
        audio_files: list[str | Path],
        boxes_df: pd.DataFrame,
        tile_duration_s: float = 10.0,
        tile_stride_s: float = 5.0,
        sr: int = 2000,
        n_fft: int = 512,
        hop_length: int = 64,
        f_min: float = 0.0,
        f_max: float = 1000.0,
        bg_ratio: float = 0.2,
        transforms: Callable[[torch.Tensor], torch.Tensor] | None = None,
        seed: int = 0,
    ) -> None:
        self.audio_files = [Path(p) for p in audio_files]
        self.boxes_df = boxes_df
        self.tile_duration_s = float(tile_duration_s)
        self.tile_stride_s = float(tile_stride_s)
        self.sr = int(sr)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.f_min = float(f_min)
        self.f_max = float(f_max)
        self.bg_ratio = float(bg_ratio)
        self.transforms = transforms
        self.seed = int(seed)

        self._file_boxes: dict[str, pd.DataFrame] = {}
        self.tiles: list[dict] = self._build_index()

    def _boxes(self, audio_file: Path) -> pd.DataFrame:
        """Return (and cache) the boxes belonging to one audio file."""
        key = audio_file.name
        if key not in self._file_boxes:
            self._file_boxes[key] = boxes_for_file(self.boxes_df, str(audio_file))
        return self._file_boxes[key]

    def _build_index(self) -> list[dict]:
        """Build the tile index over all files.

        For each file, slides a window of ``tile_duration_s`` at
        ``tile_stride_s`` across the full duration. A tile is "positive" if any
        box overlaps its time span. All positive tiles are kept; background
        tiles are shuffled and truncated to ``bg_ratio * n_positive``.

        Returns:
            A list of tile descriptors, each a dict with ``audio_path`` (Path)
            and ``start_s`` (float).
        """
        positives: list[dict] = []
        backgrounds: list[dict] = []

        for audio_file in self.audio_files:
            try:
                total_s = float(librosa.get_duration(path=str(audio_file)))
            except Exception:
                continue
            if total_s <= 0.0:
                continue

            fboxes = self._boxes(audio_file)
            begins = fboxes["begin_s"].to_numpy(dtype=np.float64) if len(fboxes) else np.empty(0)
            ends = fboxes["end_s"].to_numpy(dtype=np.float64) if len(fboxes) else np.empty(0)

            start = 0.0
            while start < total_s:
                tile_end = start + self.tile_duration_s
                has_box = bool(np.any((begins < tile_end) & (ends > start)))
                entry = {"audio_path": audio_file, "start_s": float(start)}
                (positives if has_box else backgrounds).append(entry)
                start += self.tile_stride_s

        rng = random.Random(self.seed)
        rng.shuffle(backgrounds)
        n_bg = int(round(self.bg_ratio * len(positives)))
        kept_bg = backgrounds[:n_bg]

        index = positives + kept_bg
        rng.shuffle(index)
        return index

    def __len__(self) -> int:
        """Number of tiles in the dataset."""
        return len(self.tiles)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        """Render one tile and return ``(image_tensor, target)``.

        Args:
            idx: Tile index.

        Returns:
            A tuple of a ``[3, H, W]`` ``float32`` image tensor in ``[0, 1]``
            and a target dict with keys ``boxes`` (``FloatTensor [N, 4]``),
            ``labels`` (``LongTensor [N]``, all ``1``) and ``image_id`` (int).
        """
        tile = self.tiles[idx]
        audio_path: Path = tile["audio_path"]
        start_s: float = tile["start_s"]

        rgb, boxes = make_tile(
            audio_path,
            self._boxes(audio_path),
            tile_start_s=start_s,
            tile_duration_s=self.tile_duration_s,
            sr=self.sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            f_min=self.f_min,
            f_max=self.f_max,
        )

        image = torch.from_numpy(rgb).permute(2, 0, 1).to(torch.float32) / 255.0
        if self.transforms is not None:
            image = self.transforms(image)

        boxes_t = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels_t = torch.full((boxes_t.shape[0],), _UPCALL_LABEL, dtype=torch.long)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": int(idx),
        }
        return image, target
