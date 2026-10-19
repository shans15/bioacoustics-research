"""Projection head and linear probe. Owner implements (section 9)."""

from __future__ import annotations

import torch
from torch import nn


class ProjectionHead(nn.Module):
    """MLP projection head used during contrastive training (discarded after).

    Args:
        in_dim: Input embedding dim.
        hidden_dim: Hidden layer width.
        out_dim: Projected output dim.
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        raise NotImplementedError("TODO(stage5): ProjectionHead MLP")

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - stub
        """Project an embedding into the contrastive space."""
        raise NotImplementedError("TODO(stage5): ProjectionHead.forward")


class LinearProbe(nn.Module):
    """Single linear layer for frozen-embedding probing (eval only).

    Args:
        in_dim: Embedding dim.
        n_classes: Number of target classes.
    """

    def __init__(self, in_dim: int, n_classes: int) -> None:
        super().__init__()
        raise NotImplementedError("TODO(stage4): LinearProbe")

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - stub
        """Return class logits for an embedding batch."""
        raise NotImplementedError("TODO(stage4): LinearProbe.forward")
