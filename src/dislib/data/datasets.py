"""Torch datasets over the frozen window table.

The owner implements these (CLAUDE.md section 9). ``PairDataset`` encodes the
positive-pair rules that define each training objective.

Positive-pair rules (CLAUDE.md section 1):
    * ``simclr`` — two independent channel augmentations of the SAME window.
    * ``bio``    — same event, two INDEPENDENT channel augmentations -> h_bio.
    * ``site``   — two DIFFERENT events sharing a channel (same deployment, or the
                   same synthetic EQ+noise applied to both) -> h_site.
    * ``cola``   — temporal-proximity positives. OUT OF SCOPE for now; leave stubbed.

Across modes the ONLY differences are (a) which window indices form the pair and
(b) whether the channel augmentation is SHARED between the two views (site) or drawn
independently (simclr/bio). SpecAugment is always independent per view.

Hidden-class and held-out-provider rows must never be returned for training
(section 2.3) — enforced with assertions in the loaders.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from dislib.audio.augment import foreign_noise_mix, random_eq, random_gain, spec_augment
from dislib.audio.features import log_mel

PairMode = Literal["simclr", "cola", "bio", "site"]

WaveformLoader = Callable[[str], np.ndarray]

_TRAIN_SPLITS = {"train"}

# Default channel-augmentation strengths; override via ``augment_cfg``. In the real
# pipeline these come from configs/train/*.yaml.
_DEFAULT_AUGMENT_CFG: dict[str, Any] = {
    "gain_db": 6.0,
    "eq_db": 6.0,
    "noise_snr_db": 10.0,
    "specaugment_time_masks": 2,
    "specaugment_freq_masks": 1,
}


def _assert_no_leakage(windows: pd.DataFrame, split: str) -> None:
    """Hidden-class / held-out-provider rows must never enter a training split."""
    if split in _TRAIN_SPLITS:
        if bool(windows["is_hidden"].any()):
            raise ValueError("hidden-class rows present in a training split")
        if bool(windows["is_heldout_provider"].any()):
            raise ValueError("held-out-provider rows present in a training split")


class SupervisedDataset(Dataset):
    """Single labelled spectrogram per item (stage 4).

    Args:
        windows: The frozen window table (filtered to the desired split).
        split: Which split this dataset serves; used to assert no hidden/held-out
            rows leak into a training split.
        waveform_loader: ``window_id -> 1-D float32 waveform`` at ``feature_cfg``'s
            sample rate. Injected so the dataset is testable without disk/network.
        feature_cfg: Flat feature config for :func:`dislib.audio.features.log_mel`.
        class_to_idx: Optional fixed label->index map; by default built from the
            sorted unique labels in ``windows``.
    """

    def __init__(
        self,
        windows: pd.DataFrame,
        split: str,
        *,
        waveform_loader: WaveformLoader | None = None,
        feature_cfg: dict[str, Any] | None = None,
        class_to_idx: dict[str, int] | None = None,
    ) -> None:
        """Validate the split, store the loader/config and build the label vocab."""
        _assert_no_leakage(windows, split)
        self.windows = windows.reset_index(drop=True)
        self.split = split
        self._loader = waveform_loader
        self.feature_cfg = feature_cfg
        self.class_to_idx = class_to_idx or {
            label: i for i, label in enumerate(sorted(self.windows["label"].unique()))
        }

    def __len__(self) -> int:
        """Number of windows."""
        return len(self.windows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """Return ``(log-mel spectrogram tensor, label index)`` for window ``idx``."""
        if self._loader is None or self.feature_cfg is None:
            raise RuntimeError("SupervisedDataset needs a waveform_loader and feature_cfg")
        row = self.windows.iloc[idx]
        wav = np.asarray(self._loader(row["window_id"]), dtype=np.float32)
        spec = log_mel(wav, self.feature_cfg)
        label = self.class_to_idx[row["label"]]
        return torch.as_tensor(spec, dtype=torch.float32), int(label)


class PairDataset(Dataset):
    """Positive-pair dataset; behaviour selected by ``mode``.

    Args:
        windows: The frozen window table (training rows only — hidden/held-out rows
            are rejected for a training split).
        mode: One of ``simclr`` | ``cola`` | ``bio`` | ``site``.
        split: Split name, for leakage assertions.
        waveform_loader: ``window_id -> 1-D float32 waveform``; injected for testing.
        feature_cfg: Flat feature config for :func:`dislib.audio.features.log_mel`.
        augment_cfg: Channel-augmentation strengths (see ``_DEFAULT_AUGMENT_CFG``).
        seed: Base RNG seed; per-item generators are derived from it so pairing and
            augmentation are reproducible.
    """

    def __init__(
        self,
        windows: pd.DataFrame,
        mode: PairMode,
        split: str = "train",
        *,
        waveform_loader: WaveformLoader | None = None,
        feature_cfg: dict[str, Any] | None = None,
        augment_cfg: dict[str, Any] | None = None,
        seed: int = 0,
    ) -> None:
        """Validate the mode/split and precompute the event and deployment index maps."""
        if mode == "cola":
            # Out of scope for now (CLAUDE.md section 9) — keep the mode as a stub.
            raise NotImplementedError("TODO(later): COLA-style temporal positives")
        if mode not in ("simclr", "bio", "site"):
            raise ValueError(f"unknown pair mode: {mode!r}")

        _assert_no_leakage(windows, split)
        self.windows = windows.reset_index(drop=True)
        self.mode = mode
        self.split = split
        self._loader = waveform_loader
        self.feature_cfg = feature_cfg
        self.aug = {**_DEFAULT_AUGMENT_CFG, **(augment_cfg or {})}
        self.seed = seed
        self._n = len(self.windows)

        # Per-window event key: background (null event_id) becomes a unique per-row
        # sentinel so background windows are never treated as one shared event.
        self._event_of: list[str] = [
            ev if pd.notna(ev) else f"__bg_{i}"
            for i, ev in enumerate(self.windows["event_id"])
        ]
        self._dep_of: list[str] = list(self.windows["deployment"])

        self._event_to_indices: dict[str, list[int]] = {}
        self._dep_to_indices: dict[str, list[int]] = {}
        for i in range(self._n):
            self._event_to_indices.setdefault(self._event_of[i], []).append(i)
            self._dep_to_indices.setdefault(self._dep_of[i], []).append(i)

    def __len__(self) -> int:
        """Number of windows (one positive pair is drawn per window)."""
        return self._n

    def _rng(self, idx: int, salt: int) -> np.random.Generator:
        """A reproducible generator keyed by (base seed, item index, salt)."""
        return np.random.default_rng((self.seed, idx, salt))

    def _pair_indices(self, idx: int) -> tuple[int, int]:
        """The (view_a, view_b) window indices for ``idx`` under the mode's rule."""
        if self.mode == "simclr":
            return idx, idx

        if self.mode == "bio":
            # Same event: a different window of the event if one exists, else itself.
            mates = [j for j in self._event_to_indices[self._event_of[idx]] if j != idx]
            if not mates:
                return idx, idx
            return idx, int(self._rng(idx, 1).choice(mates))

        # site: a different event sharing the deployment; else synthetic fallback.
        ev = self._event_of[idx]
        same_dep = [
            j for j in self._dep_to_indices[self._dep_of[idx]]
            if j != idx and self._event_of[j] != ev
        ]
        if same_dep:
            return idx, int(self._rng(idx, 2).choice(same_dep))
        others = [j for j in range(self._n) if j != idx]
        if not others:
            return idx, idx
        return idx, int(self._rng(idx, 3).choice(others))

    def _view(self, i: int, chan_seed: int, sa_rng: np.random.Generator) -> torch.Tensor:
        """Load window ``i``, apply the channel augmentation then features + SpecAugment.

        The channel augmentation (gain, EQ, foreign noise) is driven by a generator
        seeded with ``chan_seed`` — passing the SAME seed to both views yields an
        identical ("shared") channel, which is how ``site`` positives share a channel.
        """
        if self._loader is None or self.feature_cfg is None:
            raise RuntimeError("PairDataset needs a waveform_loader and feature_cfg")

        chan = np.random.default_rng(chan_seed)
        wav = np.asarray(self._loader(self.windows["window_id"].iloc[i]), dtype=np.float32)
        wav = random_gain(wav, self.aug["gain_db"], chan)
        wav = random_eq(wav, self.feature_cfg["sample_rate"], chan, max_db=self.aug["eq_db"])
        if self.aug.get("noise_snr_db") is not None:
            noise_i = int(chan.integers(self._n))
            noise = np.asarray(
                self._loader(self.windows["window_id"].iloc[noise_i]), dtype=np.float32
            )
            wav = foreign_noise_mix(wav, noise, self.aug["noise_snr_db"], chan)

        spec = log_mel(wav, self.feature_cfg)
        spec = spec_augment(spec, self.aug, sa_rng)
        return torch.as_tensor(spec, dtype=torch.float32)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the two augmented spectrogram views forming the positive pair."""
        ia, ib = self._pair_indices(idx)
        if self.mode == "site":
            seed_a = seed_b = int(self._rng(idx, 10).integers(1 << 31))  # shared channel
        else:
            seed_a = int(self._rng(idx, 11).integers(1 << 31))
            seed_b = int(self._rng(idx, 12).integers(1 << 31))
        view_a = self._view(ia, seed_a, self._rng(idx, 20))
        view_b = self._view(ib, seed_b, self._rng(idx, 21))
        return view_a, view_b
