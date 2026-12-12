"""Embed any trained checkpoint → an aligned embeddings file.

Loads pre-computed spectrograms (ShardIndex), runs the encoder forward pass for
every window in ``windows.parquet``, and writes an aligned ``data/embeddings/<name>.npz``.

Windows whose spectrograms are not in the cache get zero embeddings (documented in
the meta). Bio/site checkpoints write two files: ``<name>_bio.npz`` and
``<name>_site.npz``.

Supported model types (auto-detected from the resolved config):
  - ``supervised``: ResNet18 encoder + LinearProbe; encoder output is used.
  - ``simclr``:     ResNet18 encoder + ProjectionHead; encoder output is used.
  - ``biosite``:    BioSiteModel; encoder split → h_bio / h_site (two files).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from dislib.config import load_config
from dislib.eval.embeddings import check_alignment, write_embeddings
from dislib.models.resnet import ResNetEncoder
from dislib.paths import get_paths
from dislib.utils.logging import get_logger

log = get_logger("embed")


# ── Shard loading ─────────────────────────────────────────────────────────────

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

    def get(self, wid: str) -> np.ndarray | None:
        """Return the spectrogram for ``wid``, or None if not cached."""
        pos = self._wid_to_pos.get(wid)
        if pos is None:
            return None
        path = self._path_of[pos]
        if path is not self._cache_path:
            with np.load(path, allow_pickle=False) as f:
                self._cache_arr = f[self._key].astype(np.float32)
            self._cache_path = path
        return self._cache_arr[self._idx_of[pos]]  # type: ignore[index]


class ShardSortedSampler(Sampler):
    """Yield indices in shard-sorted order (sequential read, no re-open)."""

    def __init__(self, shard_assignments: list[int]) -> None:
        self._sa = shard_assignments

    def __len__(self) -> int:
        return len(self._sa)

    def __iter__(self):
        groups: dict[int, list[int]] = {}
        for i, s in enumerate(self._sa):
            groups.setdefault(s, []).append(i)
        result: list[int] = []
        for s in sorted(groups.keys()):
            result.extend(groups[s])
        return iter(result)


class WindowDataset(Dataset):
    """All windows in parquet order; returns (spec_tensor, window_id, row_idx).

    Windows not in the ShardIndex return a zero tensor of shape ``[1, F, T]``
    with the same spatial dims as the first cached window (looked up at init).
    """

    def __init__(self, windows: pd.DataFrame, index: ShardIndex) -> None:
        self._df = windows.reset_index(drop=True)
        self._index = index
        # Determine spec shape from any cached window
        for wid in windows["window_id"]:
            s = index.get(str(wid))
            if s is not None:
                self._spec_shape = s.shape  # (F, T)
                break
        else:
            raise RuntimeError("No cached windows found in ShardIndex")

    def __len__(self) -> int:
        return len(self._df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        wid = str(self._df.iloc[idx]["window_id"])
        s = self._index.get(wid)
        if s is None:
            s = np.zeros(self._spec_shape, dtype=np.float32)
        return torch.as_tensor(s).unsqueeze(0), wid  # [1, F, T], str


# ── Model loading ─────────────────────────────────────────────────────────────

def _detect_model_type(cfg: dict[str, Any]) -> str:
    """Infer model type from resolved config keys."""
    if "split" in cfg:
        return "biosite"
    if "projector" in cfg:
        return "simclr"
    return "supervised"


def _load_encoder(checkpoint_path: Path, cfg: dict[str, Any]) -> nn.Module:
    """Load a ResNetEncoder from a supervised or simclr checkpoint.

    The checkpoint state_dict has keys like ``encoder.<key>`` — we strip the
    prefix so only encoder weights are loaded.
    """
    encoder = ResNetEncoder(cfg)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = ckpt["model_state_dict"]
    enc_state = {k[len("encoder."):]: v for k, v in state.items()
                 if k.startswith("encoder.")}
    encoder.load_state_dict(enc_state)
    log.info("Loaded encoder weights (%d keys) from %s", len(enc_state), checkpoint_path)
    return encoder


def _load_biosite_encoder(checkpoint_path: Path, cfg: dict[str, Any]):
    """Load BioSiteModel from checkpoint, return the model for dual embedding."""
    from dislib.models.biosite import BioSiteModel
    encoder = ResNetEncoder(cfg)
    model = BioSiteModel(encoder, cfg)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if missing:
        # Checkpoint predates bn layer — expected when model changed after training.
        log.warning("BioSiteModel: missing keys in checkpoint (not in ckpt): %s", missing)
    if unexpected:
        log.warning("BioSiteModel: unexpected keys in checkpoint: %s", unexpected)
    log.info("Loaded BioSiteModel from %s", checkpoint_path)
    return model


# ── Embedding extraction ───────────────────────────────────────────────────────

@torch.no_grad()
def _extract_embeddings(
    model: nn.Module,
    windows: pd.DataFrame,
    index: ShardIndex,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run encoder forward for all windows; return (window_id_arr, emb_arr)."""
    model = model.to(device).eval()
    ds = WindowDataset(windows, index)

    # Only use shard-sorted sampler for cached windows; uncached are zeros anyway
    shard_assignments: list[int] = []
    for wid in windows["window_id"]:
        pos = index._wid_to_pos.get(str(wid))
        shard_assignments.append(index._shard_num[pos] if pos is not None else -1)

    # -1 → sort to front (they'll all be served as zeros, any order is fine)
    min_shard = min(s for s in shard_assignments if s >= 0) if any(s >= 0 for s in shard_assignments) else 0
    shard_assignments = [s if s >= 0 else min_shard - 1 for s in shard_assignments]
    sampler = ShardSortedSampler(shard_assignments)

    loader = DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=0)

    wid_list: list[str] = []
    emb_list: list[np.ndarray] = []
    n_zero = 0

    for specs, wids in loader:
        specs = specs.to(device)
        embs = model(specs).cpu().numpy()
        wid_list.extend(list(wids))
        emb_list.append(embs)
        # Count zero-spec windows (uncached)
        n_zero += int((specs.abs().sum(dim=(1, 2, 3)) == 0).sum().item())

    if n_zero:
        log.warning("%d / %d windows had no cached spectrogram (zero embedding)",
                    n_zero, len(windows))

    # Build output in windows.parquet order (sampler reorders; re-sort)
    wid_to_emb = dict(zip(wid_list, np.concatenate(emb_list, axis=0)))
    ordered_wids = windows["window_id"].to_numpy().astype(str)
    ordered_embs = np.stack([wid_to_emb[w] for w in ordered_wids])
    return ordered_wids, ordered_embs.astype(np.float32)


@torch.no_grad()
def _extract_biosite_embeddings(
    model: Any,
    windows: pd.DataFrame,
    index: ShardIndex,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (window_ids, bio_embs, site_embs)."""
    model = model.to(device).eval()
    ds = WindowDataset(windows, index)
    loader = DataLoader(ds, batch_size=batch_size, sampler=ShardSortedSampler(
        [index._shard_num[index._wid_to_pos[str(w)]] if str(w) in index._wid_to_pos else -1  # type: ignore
         for w in windows["window_id"]]
    ), num_workers=0)

    wid_list: list[str] = []
    bio_list: list[np.ndarray] = []
    site_list: list[np.ndarray] = []

    for specs, wids in loader:
        specs = specs.to(device)
        out = model.forward(specs)
        wid_list.extend(list(wids))
        bio_list.append(out["h_bio"].cpu().numpy())
        site_list.append(out["h_site"].cpu().numpy())

    wid_to_bio = dict(zip(wid_list, np.concatenate(bio_list, axis=0)))
    wid_to_site = dict(zip(wid_list, np.concatenate(site_list, axis=0)))
    ordered_wids = windows["window_id"].to_numpy().astype(str)
    ordered_bio = np.stack([wid_to_bio[w] for w in ordered_wids])
    ordered_site = np.stack([wid_to_site[w] for w in ordered_wids])
    return ordered_wids, ordered_bio.astype(np.float32), ordered_site.astype(np.float32)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, help="path to best.pt or last.pt")
    ap.add_argument("--config", required=True,
                    help="resolved config yaml (config.resolved.yaml in the run dir)")
    ap.add_argument("--name", required=True, help="output name, e.g. supervised_stage4")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default=None,
                    help="force device (cuda/mps/cpu); default=auto")
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = get_paths(args.data_root)
    paths.ensure()

    checkpoint_path = Path(args.checkpoint)
    model_type = _detect_model_type(cfg)
    log.info("model type: %s", model_type)

    device = torch.device(
        args.device if args.device
        else ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available()
              else "cpu")
    )
    log.info("device: %s", device)

    # Shard index
    index = ShardIndex(paths.spectrograms)

    windows = pd.read_parquet(paths.windows_parquet)
    log.info("window table: %d rows", len(windows))

    # Git commit for meta
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        git_commit = "unknown"

    if model_type == "biosite":
        bio_path = paths.embeddings / f"{args.name}_bio.npz"
        site_path = paths.embeddings / f"{args.name}_site.npz"
        if not args.force and bio_path.exists() and site_path.exists():
            log.info("embeddings already exist; use --force to overwrite")
            return

        model = _load_biosite_encoder(checkpoint_path, cfg)
        wids, bio_embs, site_embs = _extract_biosite_embeddings(
            model, windows, index, device, args.batch_size
        )
        meta = {"model_type": "biosite", "checkpoint": str(checkpoint_path),
                "git_commit": git_commit}
        write_embeddings(bio_path, wids, bio_embs, {**meta, "head": "bio"})
        write_embeddings(site_path, wids, site_embs, {**meta, "head": "site"})
        check_alignment(wids, windows)
        log.info("wrote %s and %s", bio_path, site_path)

    else:
        out_path = paths.embeddings / f"{args.name}.npz"
        if not args.force and out_path.exists():
            log.info("embeddings already exist; use --force to overwrite")
            return

        encoder = _load_encoder(checkpoint_path, cfg)
        wids, embs = _extract_embeddings(encoder, windows, index, device, args.batch_size)
        meta = {"model_type": model_type, "checkpoint": str(checkpoint_path),
                "git_commit": git_commit}
        write_embeddings(out_path, wids, embs, meta)
        check_alignment(wids, windows)
        log.info("wrote %s  (shape %s)", out_path, embs.shape)


if __name__ == "__main__":
    main()
