"""Stage 4: train the supervised sanity-check encoder.

Loads pre-computed spectrograms from sharded .npz caches, trains a ResNet18
encoder + linear probe with cross-entropy, and writes a checkpoint under
outputs/runs/<timestamp>_supervised/.

Gate: sane macro-F1 on the validation split (run evaluate.py afterwards).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from dislib.config import load_config
from dislib.models.heads import LinearProbe
from dislib.models.resnet import ResNetEncoder
from dislib.paths import get_paths
from dislib.train.loop import train
from dislib.utils.logging import get_logger
from dislib.utils.run_dir import create_run_dir
from dislib.utils.seed import seed_everything

log = get_logger("s4_supervised")


# ── Shard loading ─────────────────────────────────────────────────────────────

class ShardIndex:
    """window_id → array, backed by a directory of .npz shards.

    Caches the last-opened shard so consecutive accesses in shard-sorted order
    decompress each file at most once. Not thread-safe — use num_workers=0.
    """

    def __init__(self, shard_dir: Path, array_key: str = "spectrogram") -> None:
        self._key = array_key
        self._path_of: list[Path] = []
        self._idx_of: list[int] = []
        self._shard_num: list[int] = []
        self._wid_to_pos: dict[str, int] = {}

        s_num = -1
        for s_num, sp in enumerate(sorted(shard_dir.glob("*.npz"))):
            with np.load(sp, allow_pickle=False) as f:
                ids = list(f["window_id"])
            for i, wid in enumerate(ids):
                pos = len(self._path_of)
                self._wid_to_pos[str(wid)] = pos
                self._path_of.append(sp)
                self._idx_of.append(i)
                self._shard_num.append(s_num)

        self._n_shards = s_num + 1 if s_num >= 0 else 0
        log.info("ShardIndex: %d windows across %d shards in %s",
                 len(self._path_of), self._n_shards, shard_dir)
        self._cache_path: Path | None = None
        self._cache_arr: np.ndarray | None = None  # decompressed float32 array

    def __len__(self) -> int:
        return len(self._path_of)

    def get(self, wid: str) -> np.ndarray:
        pos = self._wid_to_pos[wid]
        path = self._path_of[pos]
        if path is not self._cache_path:
            # Decompress once per shard; store the array so subsequent accesses are O(1)
            with np.load(path, allow_pickle=False) as f:
                self._cache_arr = f[self._key].astype(np.float32)
            self._cache_path = path
        return self._cache_arr[self._idx_of[pos]]  # type: ignore[index]


class ShardSortedSampler(Sampler):
    """Yield indices grouped by shard; shuffle shard and within-shard order.

    With num_workers=0 each shard is decompressed exactly once per epoch
    because consecutive requests land in the same file.
    """

    def __init__(
        self,
        shard_assignments: list[int],
        shuffle: bool = True,
        seed: int = 0,
    ) -> None:
        self._sa = shard_assignments
        self._shuffle = shuffle
        self._seed = seed
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __len__(self) -> int:
        return len(self._sa)

    def __iter__(self):
        rng = np.random.default_rng(self._seed + self._epoch)
        groups: dict[int, list[int]] = {}
        for i, s in enumerate(self._sa):
            groups.setdefault(s, []).append(i)
        shards = list(groups.keys())
        if self._shuffle:
            rng.shuffle(shards)
        result: list[int] = []
        for s in shards:
            g = list(groups[s])
            if self._shuffle:
                rng.shuffle(g)
            result.extend(g)
        return iter(result)


# ── Dataset ───────────────────────────────────────────────────────────────────

class SpectrogramDataset(Dataset):
    """Pre-computed spectrograms + optional SpecAugment for supervised training."""

    def __init__(
        self,
        windows: pd.DataFrame,
        index: ShardIndex,
        split: str,
        class_to_idx: dict[str, int],
        augment_cfg: dict[str, Any] | None = None,
    ) -> None:
        if split == "train":
            assert not windows["is_hidden"].any(), "hidden rows leaked into train"
            assert not windows["is_heldout_provider"].any(), "held-out provider in train"
        self._df = windows.reset_index(drop=True)
        self._index = index
        self._split = split
        self._c2i = class_to_idx
        self._aug = augment_cfg or {}

    def __len__(self) -> int:
        return len(self._df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self._df.iloc[idx]
        spec = self._index.get(row["window_id"])  # [F, T] float32

        if self._split == "train" and (
            self._aug.get("specaugment_time_masks", 0)
            or self._aug.get("specaugment_freq_masks", 0)
        ):
            from dislib.audio.augment import spec_augment
            spec = spec_augment(spec, self._aug, np.random.default_rng())

        return torch.as_tensor(spec).unsqueeze(0), int(self._c2i[row["label"]])


# ── Model ─────────────────────────────────────────────────────────────────────

class SupervisedModel(nn.Module):
    """ResNet18 encoder + linear classification head."""

    def __init__(self, cfg: dict[str, Any], n_classes: int) -> None:
        super().__init__()
        self.encoder = ResNetEncoder(cfg)
        self.probe = LinearProbe(cfg["embedding_dim"], n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.probe(self.encoder(x))


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="configs/train/supervised.yaml")
    ap.add_argument("--data-root", default=None, help="override DIS_DATA_ROOT")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 0))
    run_dir = create_run_dir("supervised", cfg)
    log.info("run dir: %s", run_dir)

    paths = get_paths(args.data_root)
    spec_dir = paths.features / "spectrograms"
    win_path = paths.processed / "windows.parquet"

    log.info("Building shard index ...")
    index = ShardIndex(spec_dir)

    df = pd.read_parquet(win_path)
    present = set(index._wid_to_pos)
    train_df = df[
        (df["split"] == "train") & ~df["is_hidden"] & ~df["is_heldout_provider"]
        & df["window_id"].isin(present)
    ].copy()
    val_df = df[
        (df["split"] == "val") & ~df["is_hidden"] & ~df["is_heldout_provider"]
        & df["window_id"].isin(present)
    ].copy()
    log.info("train: %d windows | val: %d windows", len(train_df), len(val_df))

    # Label vocab over non-hidden classes only
    all_labels = sorted(df[~df["is_hidden"]]["label"].unique())
    class_to_idx = {lbl: i for i, lbl in enumerate(all_labels)}
    log.info("%d classes: %s", len(class_to_idx), all_labels)

    aug_cfg = cfg.get("augment", {})
    train_ds = SpectrogramDataset(train_df, index, "train", class_to_idx, aug_cfg)
    val_ds   = SpectrogramDataset(val_df,   index, "val",   class_to_idx)

    def _shard_assignments(wids: "pd.Series") -> list[int]:
        return [index._shard_num[index._wid_to_pos[w]] for w in wids]

    train_sampler = ShardSortedSampler(
        _shard_assignments(train_df["window_id"]),
        shuffle=True,
        seed=cfg.get("seed", 0),
    )
    val_sampler = ShardSortedSampler(
        _shard_assignments(val_df["window_id"]),
        shuffle=False,
        seed=0,
    )

    bs = cfg.get("batch_size", 128)
    train_loader = DataLoader(
        train_ds, batch_size=bs, sampler=train_sampler,
        num_workers=0, pin_memory=False, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs * 2, sampler=val_sampler,
        num_workers=0, pin_memory=False,
    )

    n_classes = len(class_to_idx)
    model = SupervisedModel(cfg, n_classes)
    log.info("ResNet18 encoder (dim=%d) + LinearProbe (%d classes)",
             cfg["embedding_dim"], n_classes)

    # loss_fn with periodic logging
    _step = [0]
    _run_loss = [0.0]
    _log_every = 50

    def loss_fn(m: nn.Module, batch: Any) -> torch.Tensor:
        spec, label = batch
        loss = F.cross_entropy(m(spec), label)
        _run_loss[0] += loss.item()
        _step[0] += 1
        if _step[0] % _log_every == 0:
            log.info("step %5d | loss %.4f", _step[0], _run_loss[0] / _log_every)
            _run_loss[0] = 0.0
        return loss

    log.info("Training for %d epochs on device=auto ...", cfg["epochs"])
    best_ckpt = train(model, train_loader, val_loader, loss_fn, cfg, run_dir)
    log.info("Done. Best checkpoint: %s", best_ckpt)


if __name__ == "__main__":
    main()
