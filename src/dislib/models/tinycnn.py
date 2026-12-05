"""TinyCNN spectrogram encoder (fast local/debug)."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class TinyCNN(nn.Module):
    """Small conv encoder: spectrogram [B, 1, F, T] -> embedding [B, D].

    Stacks Conv2d+BN+ReLU+MaxPool2d blocks, then global average pools and
    projects to ``embedding_dim``.  Global pooling makes the encoder
    input-resolution-agnostic.

    Args:
        cfg: The ``configs/model/tinycnn.yaml`` config dict.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        channels: list[int] = cfg["channels"]
        k: int = cfg["kernel_size"]
        in_ch: int = cfg["in_channels"]

        blocks: list[nn.Module] = []
        for out_ch in channels:
            blocks += [
                nn.Conv2d(in_ch, out_ch, k, padding=k // 2, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            in_ch = out_ch

        self.conv = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(cfg.get("dropout", 0.0))
        self.fc = nn.Linear(in_ch, cfg["embedding_dim"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the embedding ``h`` for a batch of spectrograms."""
        x = self.pool(self.conv(x))
        return self.fc(self.dropout(x.flatten(1)))
