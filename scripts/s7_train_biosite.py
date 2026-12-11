"""Stage 7: train the disentangled two-head encoder (h_bio / h_site).

Each batch step:
  * bio loss  — NT-Xent on z_bio for two independently augmented views of the
    SAME window (same-window, independent channel augments → CDPAM content head).
  * site loss — NT-Xent on z_site for two views of DIFFERENT windows sharing
    the SAME synthetic channel augmentation (within-batch deployment partners;
    fallback: any other batch item).
  * decorrelation penalty (optional) — cross-covariance(h_bio, h_site).

Site positives are matched within each batch (no cross-shard access).  With
batch_size=256 and 390 deployments across the training set, ~65 % of windows
find a genuine deployment partner; the rest use the synthetic fallback.

Gate: all leakage checks pass; full comparison table produced.
"""

from __future__ import annotations

import argparse
import math
import zlib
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
from dislib.losses.decorrelation import cross_covariance_penalty
from dislib.losses.ntxent import nt_xent
from dislib.models.biosite import BioSiteModel
from dislib.models.heads import ProjectionHead
from dislib.models.resnet import ResNetEncoder
from dislib.paths import get_paths
from dislib.train.monitors import alignment_uniformity, knn_monitor, per_dim_std
from dislib.train.schedules import build_scheduler
from dislib.utils.logging import get_logger
from dislib.utils.run_dir import create_run_dir
from dislib.utils.seed import seed_everything

log = get_logger("s7_biosite")


# ── Shard loading (identical to s4/s5) ───────────────────────────────────────

class ShardIndex:
    """window_id → array, backed by sharded .npz files. Caches last-opened shard."""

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
    """Apply per-bin gain + per-band EQ + SpecAugment to a dB-scale log-mel spectrogram."""
    # NOTE: foreign_noise_mix is not supported here — this function operates on
    # pre-cached log-mel spectrograms. Noise mixing is waveform-domain and must
    # happen before caching. aug_cfg["foreign_noise_mix"] is intentionally ignored.
    spec = spec.copy()
    # Per-mel-bin gain: each frequency band gets an independent amplitude shift.
    # A scalar offset produces a uniform DC lift that downstream normalization trivially
    # removes; a per-bin draw injects spatially-varying channel signal that survives
    # all subsequent convolutions and normalizations intact.
    gain_db = float(aug_cfg.get("gain_db", 0.0))
    if gain_db > 0.0:
        spec += rng.uniform(-gain_db, gain_db, size=(spec.shape[0], 1))
    eq_db = float(aug_cfg.get("eq_db", 0.0))
    if aug_cfg.get("random_eq", False) and eq_db > 0.0:
        n_mels = spec.shape[0]
        ctrl_db = rng.uniform(-eq_db, eq_db, size=5)
        eq_curve = np.interp(
            np.arange(n_mels), np.linspace(0.0, n_mels - 1, 5), ctrl_db
        )
        spec = spec + eq_curve[:, None]
    return spec_augment(spec, aug_cfg, rng)


# ── Dataset and collate ───────────────────────────────────────────────────────

class RawSpecDataset(Dataset):
    """Returns (spec_tensor, window_id, deployment) — no augmentation."""

    def __init__(self, windows: pd.DataFrame, index: ShardIndex, split: str) -> None:
        if split == "train":
            assert not windows["is_hidden"].any(), "hidden rows leaked into train"
            assert not windows["is_heldout_provider"].any(), "held-out in train"
        self._df = windows.reset_index(drop=True)
        self._index = index

    def __len__(self) -> int:
        return len(self._df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str, str]:
        row = self._df.iloc[idx]
        spec = self._index.get(row["window_id"])  # [F, T]
        return torch.as_tensor(spec), row["window_id"], row["deployment"]


def make_biosite_collate(aug_cfg: dict[str, Any], seed: int, epoch_ctr: list[int]):
    """Factory: returns a collate_fn that constructs bio + site pair tensors.

    For each batch item i:
      * bio_a[i], bio_b[i] — same spec, two INDEPENDENT augments.
      * site_a[i], site_b[j] — anchor i and deployment-partner j (within batch
        or synthetic fallback), SHARED channel augment seed.

    ``epoch_ctr`` is a one-element list shared with the training loop; the loop
    writes the current epoch into it so augmentation seeds vary each epoch.

    Returns: ``(bio_a, bio_b, site_a, site_b)`` — each ``[B, 1, F, T]``.
    """
    _aug = aug_cfg
    _seed = seed
    _epoch_ctr = epoch_ctr  # shared mutable ref; loop writes _epoch_ctr[0] = epoch

    def _collate(batch: list[tuple[torch.Tensor, str, str]]) -> tuple[torch.Tensor, ...]:
        specs = np.stack([item[0].numpy() for item in batch])  # [B, F, T]
        wids = [item[1] for item in batch]
        deps = [item[2] for item in batch]
        B = len(batch)
        ep = _epoch_ctr[0]

        # ── Bio: same spec, two independent augments ──────────────────────────
        # Seeds keyed on window_id (via CRC32) so each window gets unique aug
        # parameters regardless of its batch position.
        bio_a_list, bio_b_list = [], []
        for i in range(B):
            wid_hash = zlib.crc32(wids[i].encode())
            rng_a = np.random.default_rng((_seed + ep, wid_hash, 0))
            rng_b = np.random.default_rng((_seed + ep, wid_hash, 1))
            bio_a_list.append(_augment_spec(specs[i], _aug, rng_a))
            bio_b_list.append(_augment_spec(specs[i], _aug, rng_b))

        # ── Site: within-batch deployment partner, shared channel aug ─────────
        # Build deployment index within the batch
        dep_to_idxs: dict[str, list[int]] = {}
        for i, dep in enumerate(deps):
            dep_to_idxs.setdefault(dep, []).append(i)

        site_a_idxs: list[int] = list(range(B))
        site_b_idxs: list[int] = []
        for i, dep in enumerate(deps):
            candidates = [j for j in dep_to_idxs[dep] if j != i]
            if candidates:
                rng_pick = np.random.default_rng((_seed + ep, zlib.crc32(wids[i].encode()), 2))
                j = int(rng_pick.choice(candidates))
            else:
                # Synthetic fallback: any other batch item
                j = (i + 1) % B
            site_b_idxs.append(j)

        site_a_list, site_b_list = [], []
        for i, j in zip(site_a_idxs, site_b_idxs):
            # Same channel seed for both → shared recording conditions
            chan_rng = np.random.default_rng((_seed + ep, zlib.crc32(wids[i].encode()), 3))
            chan_seed_int = int(chan_rng.integers(1 << 31))
            # For site_a: anchor spec + shared channel aug (SpecAugment independent)
            rng_sa_a = np.random.default_rng((_seed + ep, zlib.crc32(wids[i].encode()), 4))
            rng_sa_b = np.random.default_rng((_seed + ep, zlib.crc32(wids[j].encode()), 5))
            # Apply shared gain + EQ (channel-only), then independent SpecAugment
            rng_chan = np.random.default_rng(chan_seed_int)
            spec_a_chan = _apply_channel_only(specs[i], _aug, rng_chan)
            rng_chan2 = np.random.default_rng(chan_seed_int)
            spec_b_chan = _apply_channel_only(specs[j], _aug, rng_chan2)
            # SpecAugment independently for each view
            site_a_list.append(spec_augment(spec_a_chan, _aug, rng_sa_a))
            site_b_list.append(spec_augment(spec_b_chan, _aug, rng_sa_b))

        def _to_tensor(lst):
            return torch.as_tensor(np.stack(lst), dtype=torch.float32).unsqueeze(1)

        return (
            _to_tensor(bio_a_list),   # [B, 1, F, T]
            _to_tensor(bio_b_list),   # [B, 1, F, T]
            _to_tensor(site_a_list),  # [B, 1, F, T]
            _to_tensor(site_b_list),  # [B, 1, F, T]
        )

    return _collate


def _apply_channel_only(
    spec: np.ndarray,
    aug_cfg: dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply per-bin gain + EQ only (no SpecAugment) — the shared 'channel' component."""
    spec = spec.copy()
    # Per-mel-bin gain — same logic as _augment_spec; a per-bin draw injects
    # spatially-varying channel signal that survives downstream normalization.
    # Both site views use the same RNG seed (chan_seed_int) so they draw identical
    # gain vectors — the shared recording-condition signature the site head must learn.
    gain_db = float(aug_cfg.get("gain_db", 0.0))
    if gain_db > 0.0:
        spec += rng.uniform(-gain_db, gain_db, size=(spec.shape[0], 1))
    eq_db = float(aug_cfg.get("eq_db", 0.0))
    if aug_cfg.get("random_eq", False) and eq_db > 0.0:
        n_mels = spec.shape[0]
        ctrl_db = rng.uniform(-eq_db, eq_db, size=5)
        eq_curve = np.interp(
            np.arange(n_mels), np.linspace(0.0, n_mels - 1, 5), ctrl_db
        )
        spec = spec + eq_curve[:, None]
    return spec


# ── Loss helpers ─────────────────────────────────────────────────────────────

def _vicreg_std_loss(z: torch.Tensor, epsilon: float = 1e-4) -> torch.Tensor:
    """VICReg variance term: penalise dimensions with std < 1 across the batch."""
    std = torch.sqrt(z.var(dim=0) + epsilon)
    return torch.mean(torch.relu(1.0 - std))


# ── Model ─────────────────────────────────────────────────────────────────────

def _build_model(cfg: dict[str, Any]) -> BioSiteModel:
    """Build BioSiteModel from config."""
    encoder = ResNetEncoder(cfg)
    return BioSiteModel(encoder, cfg)


# ── kNN monitor helper ────────────────────────────────────────────────────────

class EncodeDataset(Dataset):
    """Single (unaug) spectrogram per item for embedding extraction."""

    def __init__(self, windows: pd.DataFrame, index: ShardIndex) -> None:
        self._df = windows.reset_index(drop=True)
        self._index = index

    def __len__(self) -> int:
        return len(self._df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self._df.iloc[idx]
        spec = self._index.get(row["window_id"])
        return torch.as_tensor(spec).unsqueeze(0), int(row["_label_idx"])


@torch.no_grad()
def _run_knn_monitor(
    model: BioSiteModel,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    index: ShardIndex,
    cfg: dict[str, Any],
    device: torch.device,
    epoch: int,
) -> None:
    """kNN accuracy on h_bio (biology should cluster); log collapse + alignment."""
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
        bios, labs = [], []
        for spec, lbl in loader:
            out = model.forward(spec.to(device))
            bios.append(out["h_bio"].cpu())
            labs.append(lbl)
        return torch.cat(bios), torch.cat(labs)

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
        "epoch %3d | bio kNN acc %.4f | collapse %d/%d dims | align %.4f | unif %.4f",
        epoch, acc, collapsed, train_e.shape[1], align, unif,
    )
    model.train()


# ── Training loop ─────────────────────────────────────────────────────────────

def _train_biosite(
    model: BioSiteModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: dict[str, Any],
    run_dir: Path,
    *,
    index: ShardIndex,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    monitor_every: int,
    train_sampler: ShardSortedSampler,
    epoch_ctr: list[int],
    resume: "Path | None" = None,
) -> Path:
    """Bio/site training loop with kNN monitor."""
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg.get("weight_decay", 1e-6),
    )
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=len(train_loader))

    heads_cfg = cfg.get("heads", {})
    temp_bio = float(heads_cfg.get("bio", {}).get("temperature", 0.2))
    temp_site = float(heads_cfg.get("site", {}).get("temperature", 0.2))
    w_bio = float(heads_cfg.get("bio", {}).get("loss_weight", 1.0))
    w_site = float(heads_cfg.get("site", {}).get("loss_weight", 1.0))

    decor_cfg = cfg.get("decorrelation", {})
    use_decor = bool(decor_cfg.get("enabled", False))
    lambda_decor = float(decor_cfg.get("weight", 0.01))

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
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt.get("best_val_loss", math.inf)
        log.info("Resumed from %s — continuing from epoch %d/%d",
                 resume, start_epoch, cfg["epochs"])
        if start_epoch >= cfg["epochs"]:
            log.info("Already completed %d epochs — nothing to do.", cfg["epochs"])
            return best_ckpt if best_ckpt.exists() else Path(resume)

    _step = [0]
    _run_bio = [0.0]; _run_site = [0.0]; _run_total = [0.0]; _run_var = [0.0]

    for epoch in range(start_epoch, cfg["epochs"]):
        train_sampler.set_epoch(epoch)
        epoch_ctr[0] = epoch
        model.train()
        for batch in train_loader:
            bio_a, bio_b, site_a, site_b = [b.to(device) for b in batch]

            # Two forward passes: combine bio_a + site_a, then bio_b + site_b
            B = bio_a.shape[0]
            view_1 = torch.cat([bio_a, site_a], dim=0)   # [2B, 1, F, T]
            view_2 = torch.cat([bio_b, site_b], dim=0)   # [2B, 1, F, T]

            out_1 = model.forward(view_1)
            out_2 = model.forward(view_2)

            z_bio_a = out_1["z_bio"][:B]
            z_bio_b = out_2["z_bio"][:B]
            z_site_a = out_1["z_site"][B:]
            z_site_b = out_2["z_site"][B:]
            # h embeddings used for metrics — VICReg must act here, not just on z.
            # Bio rows are at :B in view_1/view_2; site rows are at B: in view_1/view_2.
            h_bio_a = out_1["h_bio"][:B]
            h_bio_b = out_2["h_bio"][:B]
            h_site_a = out_1["h_site"][B:]
            h_site_b = out_2["h_site"][B:]
            # For decorrelation: use h_bio and h_site from the same (bio) rows so that
            # cross-covariance measures whether both heads encode the same content.
            h_bio_for_decor = h_bio_a
            h_site_for_decor = out_1["h_site"][:B]

            loss_bio = nt_xent(z_bio_a, z_bio_b, temp_bio)
            loss_site = nt_xent(z_site_a, z_site_b, temp_site)
            vicreg_weight = float(cfg.get("vicreg_weight", 1.0))
            # VICReg on both z (projections) and h (pre-projection embeddings used at eval).
            # z-VICReg prevents projector collapse; h-VICReg prevents the collapse that
            # actually hurts novelty AUROC since h is what kNN operates on.
            loss_var = (
                _vicreg_std_loss(z_bio_a) + _vicreg_std_loss(z_bio_b)
                + _vicreg_std_loss(z_site_a) + _vicreg_std_loss(z_site_b)
                + _vicreg_std_loss(h_bio_a) + _vicreg_std_loss(h_bio_b)
                + _vicreg_std_loss(h_site_a) + _vicreg_std_loss(h_site_b)
            )
            loss = w_bio * loss_bio + w_site * loss_site + vicreg_weight * loss_var

            if use_decor and B >= 2:
                loss = loss + lambda_decor * cross_covariance_penalty(h_bio_for_decor, h_site_for_decor)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            _run_bio[0] += loss_bio.item()
            _run_site[0] += loss_site.item()
            _run_var[0] += loss_var.item()
            _run_total[0] += loss.item()
            _step[0] += 1
            if _step[0] % 50 == 0:
                log.info(
                    "step %5d | total %.4f | bio %.4f | site %.4f | var %.4f",
                    _step[0],
                    _run_total[0] / 50, _run_bio[0] / 50, _run_site[0] / 50,
                    _run_var[0] / 50,
                )
                _run_bio[0] = _run_site[0] = _run_total[0] = _run_var[0] = 0.0

        if device.type == "mps":
            torch.mps.empty_cache()

        # Val loss for checkpointing (compute bio + site)
        val_loss = _eval_val(model, val_loader, temp_bio, temp_site, w_bio, w_site,
                             use_decor, lambda_decor, device, cfg)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {"model_state_dict": model.state_dict(),
                 "optimizer_state_dict": optimizer.state_dict(),
                 "scheduler_state_dict": scheduler.state_dict(),
                 "epoch": epoch, "val_loss": val_loss,
                 "best_val_loss": best_val_loss},
                best_ckpt,
            )

        if (epoch + 1) % monitor_every == 0:
            _run_knn_monitor(model, train_df, val_df, index, cfg, device, epoch + 1)

        # Save last.pt every epoch for Spot-VM / Kaggle resume
        torch.save(
            {"model_state_dict": model.state_dict(),
             "optimizer_state_dict": optimizer.state_dict(),
             "scheduler_state_dict": scheduler.state_dict(),
             "epoch": epoch, "val_loss": val_loss,
             "best_val_loss": best_val_loss},
            last_ckpt,
        )

    return best_ckpt if best_ckpt.exists() else last_ckpt


@torch.no_grad()
def _eval_val(
    model: BioSiteModel,
    val_loader: DataLoader,
    temp_bio: float,
    temp_site: float,
    w_bio: float,
    w_site: float,
    use_decor: bool,
    lambda_decor: float,
    device: torch.device,
    cfg: dict[str, Any],
) -> float:
    model.eval()
    vicreg_weight = float(cfg.get("vicreg_weight", 1.0))
    total = 0.0
    n = 0
    for batch in val_loader:
        bio_a, bio_b, site_a, site_b = [b.to(device) for b in batch]
        B = bio_a.shape[0]
        view_1 = torch.cat([bio_a, site_a], dim=0)
        view_2 = torch.cat([bio_b, site_b], dim=0)
        out_1 = model.forward(view_1)
        out_2 = model.forward(view_2)
        lb = nt_xent(out_1["z_bio"][:B], out_2["z_bio"][:B], temp_bio)
        ls = nt_xent(out_1["z_site"][B:], out_2["z_site"][B:], temp_site)
        loss_var = (
            _vicreg_std_loss(out_1["z_bio"][:B]) + _vicreg_std_loss(out_2["z_bio"][:B])
            + _vicreg_std_loss(out_1["z_site"][B:]) + _vicreg_std_loss(out_2["z_site"][B:])
        )
        loss = w_bio * lb + w_site * ls + vicreg_weight * loss_var
        if use_decor and B >= 2:
            loss = loss + lambda_decor * cross_covariance_penalty(
                out_1["h_bio"][:B], out_1["h_site"][:B]
            )
        total += loss.item()
        n += 1
    return total / max(n, 1)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="configs/train/biosite.yaml")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--resume", metavar="CKPT", default=None,
                    help="Path to last.pt to resume from (Spot VM restart / Kaggle timeout)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 0))
    run_dir = create_run_dir("biosite", cfg)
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
    seed = cfg.get("seed", 0)
    _epoch_ctr: list[int] = [0]
    collate_fn = make_biosite_collate(aug_cfg, seed, _epoch_ctr)

    train_ds = RawSpecDataset(train_df, index, "train")
    val_ds   = RawSpecDataset(val_df,   index, "val")

    def _shard_assignments(wids: "pd.Series") -> list[int]:
        return [index._shard_num[index._wid_to_pos[w]] for w in wids]

    train_sampler = ShardSortedSampler(
        _shard_assignments(train_df["window_id"]), shuffle=True, seed=seed
    )
    val_sampler = ShardSortedSampler(
        _shard_assignments(val_df["window_id"]), shuffle=False
    )

    bs = cfg.get("batch_size", 256)
    # num_workers > 0 requires Linux (fork semantics) so epoch_ctr propagates to workers.
    # epoch_ctr[0] is set before each iter(train_loader) call; with fork workers inherit it.
    # On macOS (spawn), use num_workers=0 to avoid frozen augmentation seeds.
    _nw = cfg.get("num_workers", 0)
    _pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=bs, sampler=train_sampler, collate_fn=collate_fn,
        num_workers=_nw, pin_memory=_pin, drop_last=True, persistent_workers=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs * 2, sampler=val_sampler, collate_fn=collate_fn,
        num_workers=_nw, pin_memory=_pin, persistent_workers=False,
    )

    model = _build_model(cfg)
    bio_dim = cfg["split"]["bio_dim"]
    site_dim = cfg["split"]["site_dim"]
    proj_out = cfg.get("projector", {}).get("out_dim", 128)
    log.info(
        "BioSiteModel: ResNet18 (512) → h_bio %d + h_site %d → proj %d each",
        bio_dim, site_dim, proj_out,
    )

    best_ckpt = _train_biosite(
        model, train_loader, val_loader, cfg, run_dir,
        index=index, train_df=train_df, val_df=val_df,
        monitor_every=cfg.get("knn_monitor_every", 5),
        train_sampler=train_sampler,
        epoch_ctr=_epoch_ctr,
        resume=Path(args.resume) if args.resume else None,
    )
    log.info("Done. Best checkpoint: %s", best_ckpt)


if __name__ == "__main__":
    main()
