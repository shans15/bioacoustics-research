"""Torch datasets over the frozen window table.

The owner implements these (CLAUDE.md section 9). ``PairDataset`` encodes the
positive-pair rules that define each training objective.

Positive-pair rules (CLAUDE.md section 1):
    * ``simclr`` — two independent channel augmentations of the SAME window.
    * ``bio``    — same event, two INDEPENDENT channel augmentations -> h_bio.
    * ``site``   — two DIFFERENT events sharing a channel (same deployment, or the
                   same synthetic EQ+noise applied to both) -> h_site.
    * ``cola``   — temporal-proximity positives. OUT OF SCOPE for now; leave stubbed.

Hidden-class and held-out-provider rows must never be returned for training
(section 2.3) — enforce with assertions in the loaders.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd
from torch.utils.data import Dataset

PairMode = Literal["simclr", "cola", "bio", "site"]


class SupervisedDataset(Dataset):
    """Single labelled spectrogram per item (stage 4).

    Args:
        windows: The frozen window table (filtered to the desired split).
        split: Which split this dataset serves; used to assert no hidden/held-out
            rows leak into a training split.
    """

    def __init__(self, windows: pd.DataFrame, split: str) -> None:
        raise NotImplementedError("TODO(stage4): SupervisedDataset")

    def __len__(self) -> int:  # pragma: no cover - stub
        raise NotImplementedError("TODO(stage4): SupervisedDataset.__len__")

    def __getitem__(self, idx: int):  # pragma: no cover - stub
        raise NotImplementedError("TODO(stage4): SupervisedDataset.__getitem__")


class PairDataset(Dataset):
    """Positive-pair dataset; behaviour selected by ``mode``.

    Args:
        windows: The frozen window table (training rows only — assert no hidden or
            held-out rows are present).
        mode: One of ``simclr`` | ``cola`` | ``bio`` | ``site``.
        split: Split name, for leakage assertions.
    """

    def __init__(self, windows: pd.DataFrame, mode: PairMode, split: str = "train") -> None:
        if mode == "cola":
            # Out of scope for now (CLAUDE.md section 9) — keep the mode as a stub.
            raise NotImplementedError("TODO(later): COLA-style temporal positives")
        raise NotImplementedError(f"TODO(stage5/stage7): PairDataset(mode={mode!r})")

    def __len__(self) -> int:  # pragma: no cover - stub
        raise NotImplementedError("TODO(stage5/stage7): PairDataset.__len__")

    def __getitem__(self, idx: int):  # pragma: no cover - stub
        raise NotImplementedError("TODO(stage5/stage7): PairDataset.__getitem__")
