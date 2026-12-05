"""Projection head and linear probe."""

from __future__ import annotations

import torch
from torch import nn


class ProjectionHead(nn.Module):
    """Two-layer MLP projection head used during contrastive training (discarded after).

    Architecture: Linear → BN → ReLU → Linear (no activation on output).
    Follows SimCLR (Chen et al., 2020).

    Args:
        in_dim: Input embedding dim.
        hidden_dim: Hidden layer width.
        out_dim: Projected output dim.
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project an embedding into the contrastive space."""
        return self.net(x)


class LinearProbe(nn.Module):
    """Single linear layer for frozen-embedding probing (eval only).

    Args:
        in_dim: Embedding dim.
        n_classes: Number of target classes.
    """

    def __init__(self, in_dim: int, n_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits for an embedding batch."""
        return self.fc(x)
