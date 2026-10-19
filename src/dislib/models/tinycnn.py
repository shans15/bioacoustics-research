"""TinyCNN spectrogram encoder (fast local/debug). Owner implements (section 9)."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class TinyCNN(nn.Module):
    """Small conv encoder: spectrogram [B, 1, F, T] -> embedding [B, D].

    Args:
        cfg: The ``configs/model/tinycnn.yaml`` config.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        raise NotImplementedError("TODO(stage4): TinyCNN architecture")

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - stub
        """Return the embedding ``h`` for a batch of spectrograms."""
        raise NotImplementedError("TODO(stage4): TinyCNN.forward")
