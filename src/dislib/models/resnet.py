"""ResNet encoder via timm (main GPU model)."""

from __future__ import annotations

from typing import Any

import timm
import torch
from torch import nn


class ResNetEncoder(nn.Module):
    """timm ResNet adapted to single-channel spectrograms.

    Spectrogram [B, 1, F, T] -> embedding [B, D].  ``in_channels`` is forced
    to 1 and the classifier head is removed (``num_classes=0``); the global-
    pooled feature vector is the embedding ``h``.  If timm's feature dim
    differs from ``cfg["embedding_dim"]`` a linear projection is added.

    Args:
        cfg: The ``configs/model/resnet18.yaml`` config dict.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            cfg["timm_model"],
            pretrained=cfg.get("pretrained", False),
            in_chans=cfg["in_channels"],
            num_classes=0,  # remove classifier; output = pooled feature vector
        )
        backbone_dim: int = self.backbone.num_features
        emb_dim: int = cfg["embedding_dim"]
        self.dropout = nn.Dropout(cfg.get("dropout", 0.0))
        self.proj = nn.Linear(backbone_dim, emb_dim) if backbone_dim != emb_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the embedding ``h`` for a batch of spectrograms."""
        return self.proj(self.dropout(self.backbone(x)))
