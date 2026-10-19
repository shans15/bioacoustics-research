"""ResNet encoder via timm (main GPU model). Owner implements (section 9)."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class ResNetEncoder(nn.Module):
    """timm ResNet adapted to single-channel spectrograms.

    Spectrogram [B, 1, F, T] -> embedding [B, D]. ``in_channels`` is forced to 1 and
    the classifier head is removed; the pooled feature is the embedding ``h``.

    Args:
        cfg: The ``configs/model/resnet18.yaml`` config.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        raise NotImplementedError("TODO(stage4): build timm resnet, 1-channel, no classifier")

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - stub
        """Return the embedding ``h`` for a batch of spectrograms."""
        raise NotImplementedError("TODO(stage4): ResNetEncoder.forward")
