"""Stage 5: train the plain single-embedding SimCLR baseline.

Loads pre-computed log-mel spectrograms (dB), applies two independent
spec-domain views per window, trains ResNet18 + ProjectionHead with NT-Xent.

Gate: kNN monitor rises over epochs; provider leakage checked afterwards via
evaluate.py.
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

from dislib.audio.augment import spec_augment
from dislib.config import load_config
from dislib.losses.ntxent import nt_xent
from dislib.models.heads import ProjectionHead
from dislib.models.resnet import ResNetEncoder
from dislib.paths import get_paths
from dislib.train.monitors import alignment_uniformity, knn_monitor, per_dim_std
from dislib.utils.logging import get_logger
from dislib.utils.run_dir import create_run_dir
from dislib.utils.seed import seed_everything

log = get_logger("s5_simclr")


# ── Shard loading (identical to s4) ──────────────────────────────────────────

class ShardIndex:
    """window_id → array, backed by sharded .npz files.

    Caches the last-opened shard so shard-sorted access decompresses each file
    at most once per pass. Not thread-safe — use num_workers=0.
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
        self._cache_arr: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._path_of)

    def get(self, wid: str) -> np.ndarray:
        pos = self._wid_to_pos[wid]
        path = self._path_of[pos]
        if path is not self._cache_path:
            with np.load(path, allow_pickle=False) as f:
                self._cache_arr = f[self._key].astype(np.float32)
            self._cache_path = path
        return self._cache_arr[self._idx_of[pos]]  # type: ignore[index]


class ShardSortedSampler(Sampler):
    """Yield indices grouped by shard; optionally shuffle shards + within-shard."""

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


# ── Spectrogram-domain augmentation ──────────────────────────────────────────

def _augment_spec(
    spec: np.ndarray,
    aug_cfg: dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply gain + per-band EQ + SpecAugment to a dB-scale log-mel spectrogram.

    All operations are purely additive in log/dB space — frequency content is
    never moved, so the no-pitch-shift invariant (CLAUDE.md §10) holds.
    """
    spec = spec.copy()
    # Per-mel-bin gain: each frequency band gets an independent amplitude shift.
    # A scalar offset produces a uniform DC lift that downstream normalization trivially
    # removes; a per-bin draw injects spatially-varying channel signal that survives
    # all subsequent convolutions and normalizations intact.
    gain_db = float(aug_cfg.get("gain_db", 0.0))
    if gain_db > 0.0:
        spec += rng.uniform(-gain_db, gain_db, size=(spec.shape[0], 1))
    # EQ: smooth per-mel-bin offset interpolated from n_points control points
    eq_db = float(aug_cfg.get("eq_db", 0.0))
    if aug_cfg.get("random_eq", False) and eq_db > 0.0:
        n_mels = spec.shape[0]
        n_pts = 5
        ctrl_db = rng.uniform(-eq_db, eq_db, size=n_pts)
        eq_curve = np.interp(
            np.arange(n_mels),
            np.linspace(0.0, n_mels - 1, n_pts),
            ctrl_db,
        )
        spec = spec + eq_curve[:, None]
    return spec_augment(spec, aug_cfg, rng)


# ── Dataset ───────────────────────────────────────────────────────────────────

class SimCLRDataset(Dataset):
    """Returns two independently augmented views of each pre-computed spectrogram."""

    def __init__(
        self,
        windows: pd.DataFrame,
        index: ShardIndex,
        split: str,
        aug_cfg: dict[str, Any],
        seed: int = 0,
    ) -> None:
        if split == "train":
            assert not windows["is_hidden"].any(), "hidden rows leaked into train"
            assert not windows["is_heldout_provider"].any(), "held-out provider in train"
        self._df = windows.reset_index(drop=True)
        self._index = index
        self._aug = aug_cfg
        self._seed = seed
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Update epoch so __getitem__ generates fresh augmentation seeds each epoch."""
        self._epoch = epoch

    def __len__(self) -> int:
        return len(self._df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        wid = self._df.iloc[idx]["window_id"]
        spec = self._index.get(wid)  # [F, T] float32, dB scale
        rng_a = np.random.default_rng((self._seed, self._epoch, idx, 0))
        rng_b = np.random.default_rng((self._seed, self._epoch, idx, 1))
        view_a = torch.as_tensor(_augment_spec(spec, self._aug, rng_a)).unsqueeze(0)
        view_b = torch.as_tensor(_augment_spec(spec, self._aug, rng_b)).unsqueeze(0)
        return view_a, view_b


class EncodeDataset(Dataset):
    """Single (unaug) spectrogram per item — used to build kNN monitor embeddings."""

    def __init__(self, windows: pd.DataFrame, index: ShardIndex) -> None:
        self._df = windows.reset_index(drop=True)
        self._index = index

    def __len__(self) -> int:
        return len(self._df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        row = self._df.iloc[idx]
        spec = self._index.get(row["window_id"])
        return torch.as_tensor(spec).unsqueeze(0), int(row["_label_idx"]), row["window_id"]


# ── Model ─────────────────────────────────────────────────────────────────────

class SimCLRModel(nn.Module):
    """ResNet18 encoder + projection head for SimCLR.

    ``forward`` returns projected embeddings (used for NT-Xent loss).
    ``encode`` returns encoder embeddings (used for kNN monitor and downstream eval).
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.encoder = ResNetEncoder(cfg)
        proj_cfg = cfg.get("projector", {})
        self.projector = ProjectionHead(
            in_dim=cfg["embedding_dim"],
            hidden_dim=int(proj_cfg.get("hidden_dim", 512)),
            out_dim=int(proj_cfg.get("out_dim", 128)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(self.encoder(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


# ── kNN monitor helper ────────────────────────────────────────────────────────

@torch.no_grad()
def _run_knn_monitor(
    model: SimCLRModel,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    index: ShardIndex,
    class_to_idx: dict[str, int],
    cfg: dict[str, Any],
    device: torch.device,
    epoch: int,
) -> None:
    """Encode train/val windows and report kNN accuracy + embedding health."""
    model.eval()
    k = cfg.get("knn_k", 20)
    bs = cfg.get("batch_size", 256)

    def _embed(df: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        ds = EncodeDataset(df, index)
        sa = ShardSortedSampler(
            [index._shard_num[index._wid_to_pos[w]] for w in df["window_id"]],
            shuffle=False,
        )
        loader = DataLoader(ds, batch_size=bs * 2, sampler=sa, num_workers=0)
        embs, labs = [], []
        for spec, lbl, _ in loader:
            embs.append(model.encode(spec.to(device)).cpu())
            labs.append(lbl)
        return torch.cat(embs), torch.cat(labs)

    train_e, train_l = _embed(train_df)
    val_e, val_l = _embed(val_df)

    acc = knn_monitor(train_e, train_l, val_e, val_l, k=k)
    std = per_dim_std(train_e)
    collapsed = int((std < 0.01).sum())
    align, unif = alignment_uniformity(
        F.normalize(train_e[:1024], dim=1),
        F.normalize(val_e[:1024], dim=1),
    )
    log.info(
        "epoch %3d | kNN acc %.4f | collapse %d/%d dims | align %.4f | unif %.4f",
        epoch, acc, collapsed, train_e.shape[1], align, unif,
    )
    model.train()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="configs/train/simclr.yaml")
    ap.add_argument("--data-root", default=None, help="override DIS_DATA_ROOT")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--resume", metavar="CKPT", default=None,
                    help="Path to last.pt to resume from (Spot VM restart / Kaggle timeout)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 0))
    run_dir = create_run_dir("simclr", cfg)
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

    # Label vocab for kNN monitor
    all_labels = sorted(df[~df["is_hidden"]]["label"].unique())
    class_to_idx = {lbl: i for i, lbl in enumerate(all_labels)}
    train_df["_label_idx"] = train_df["label"].map(class_to_idx)
    val_df["_label_idx"] = val_df["label"].map(class_to_idx)

    aug_cfg = cfg.get("augment", {})
    train_ds = SimCLRDataset(train_df, index, "train", aug_cfg, seed=cfg.get("seed", 0))
    val_ds   = SimCLRDataset(val_df,   index, "val",   aug_cfg, seed=cfg.get("seed", 0) + 1)

    def _shard_assignments(wids: "pd.Series") -> list[int]:
        return [index._shard_num[index._wid_to_pos[w]] for w in wids]

    train_sampler = ShardSortedSampler(
        _shard_assignments(train_df["window_id"]), shuffle=True, seed=cfg.get("seed", 0)
    )
    val_sampler = ShardSortedSampler(
        _shard_assignments(val_df["window_id"]), shuffle=False
    )

    bs = cfg.get("batch_size", 256)
    train_loader = DataLoader(
        train_ds, batch_size=bs, sampler=train_sampler,
        num_workers=0, pin_memory=False, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs * 2, sampler=val_sampler,
        num_workers=0, pin_memory=False,
    )

    model = SimCLRModel(cfg)
    log.info("SimCLR: ResNet18 (dim=%d) + ProjectionHead → %d",
             cfg["embedding_dim"], cfg.get("projector", {}).get("out_dim", 128))

    temperature = cfg.get("ntxent", {}).get("temperature", 0.2)
    monitor_every = cfg.get("knn_monitor_every", 5)

    _device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    _step = [0]
    _run_loss = [0.0]

    def loss_fn(m: nn.Module, batch: Any) -> torch.Tensor:
        view_a, view_b = batch
        z_a = m(view_a)
        z_b = m(view_b)
        loss = nt_xent(z_a, z_b, temperature)
        _run_loss[0] += loss.item()
        _step[0] += 1
        if _step[0] % 50 == 0:
            log.info("step %5d | loss %.4f", _step[0], _run_loss[0] / 50)
            _run_loss[0] = 0.0
        return loss

    # Patch train() to run kNN monitor at epoch boundaries
    # We call train() from loop.py but intercept via a wrapper
    best_ckpt = _train_with_monitor(
        model, train_loader, val_loader, loss_fn, cfg, run_dir,
        index=index, train_df=train_df, val_df=val_df,
        class_to_idx=class_to_idx, monitor_every=monitor_every,
        train_sampler=train_sampler, train_ds=train_ds,
        resume=Path(args.resume) if args.resume else None,
    )
    log.info("Done. Best checkpoint: %s", best_ckpt)


def _train_with_monitor(
    model: SimCLRModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: Any,
    cfg: dict[str, Any],
    run_dir: Path,
    *,
    index: ShardIndex,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    class_to_idx: dict[str, int],
    monitor_every: int,
    train_sampler: ShardSortedSampler,
    train_ds: "SimCLRDataset",
    resume: "Path | None" = None,
) -> Path:
    """Train loop with periodic kNN monitor injected between epochs."""
    import math

    from dislib.train.schedules import build_scheduler

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    model = model.to(device)

    optimizer = _build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=len(train_loader))

    use_amp = cfg.get("amp", False) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    best_val_loss = math.inf
    start_epoch = 0
    best_ckpt = run_dir / "best.pt"
    last_ckpt = run_dir / "last.pt"

    if resume is not None and Path(resume).exists():
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt.get("best_val_loss", math.inf)
        log.info("Resumed from %s — continuing from epoch %d/%d",
                 resume, start_epoch, cfg["epochs"])
        if start_epoch >= cfg["epochs"]:
            log.info("Already completed %d epochs — nothing to do.", cfg["epochs"])
            return best_ckpt if best_ckpt.exists() else Path(resume)

    for epoch in range(start_epoch, cfg["epochs"]):
        train_sampler.set_epoch(epoch)
        train_ds.set_epoch(epoch)
        model.train()
        for batch in train_loader:
            batch = _to_device(batch, device)
            optimizer.zero_grad()
            with torch.amp.autocast(device.type, enabled=use_amp):
                loss = loss_fn(model, batch)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        # Free MPS memory before val to avoid accumulation-driven slowdown
        if device.type == "mps":
            torch.mps.empty_cache()

        # Validation loss for checkpointing
        val_loss = _eval_loss(model, val_loader, loss_fn, device, use_amp)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {"model_state_dict": model.state_dict(),
                 "optimizer_state_dict": optimizer.state_dict(),
                 "scheduler_state_dict": scheduler.state_dict(),
                 "scaler_state_dict": scaler.state_dict(),
                 "epoch": epoch, "val_loss": val_loss,
                 "best_val_loss": best_val_loss},
                best_ckpt,
            )

        # kNN monitor (expensive — run less frequently)
        if (epoch + 1) % monitor_every == 0:
            _run_knn_monitor(
                model, train_df, val_df, index, class_to_idx, cfg, device, epoch + 1
            )

        # Save last.pt every epoch for Spot-VM / Kaggle resume
        torch.save(
            {"model_state_dict": model.state_dict(),
             "optimizer_state_dict": optimizer.state_dict(),
             "scheduler_state_dict": scheduler.state_dict(),
             "scaler_state_dict": scaler.state_dict(),
             "epoch": epoch, "val_loss": val_loss,
             "best_val_loss": best_val_loss},
            last_ckpt,
        )

    # Final save already written above in the per-epoch loop
    return best_ckpt if best_ckpt.exists() else last_ckpt


def _build_optimizer(model: nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    name = cfg.get("optimizer", "adamw").lower()
    lr = cfg["lr"]
    wd = cfg.get("weight_decay", 0.0)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=0.9)
    raise ValueError(f"Unknown optimizer: {name!r}")


def _to_device(batch: Any, device: torch.device) -> Any:
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, (list, tuple)):
        converted = [_to_device(b, device) for b in batch]
        return type(batch)(converted)
    return batch


def _eval_loss(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: Any,
    device: torch.device,
    use_amp: bool,
) -> float:
    model.eval()
    total = 0.0
    with torch.no_grad():
        for batch in loader:
            batch = _to_device(batch, device)
            with torch.amp.autocast(device.type, enabled=use_amp):
                total += loss_fn(model, batch).item()
    return total / max(len(loader), 1)


if __name__ == "__main__":
    main()
