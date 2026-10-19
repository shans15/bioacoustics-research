"""Disentangled two-head model: shared encoder -> h_bio / h_site. Owner implements.

Core idea (CLAUDE.md section 1, after CDPAM): one shared encoder whose output ``h`` is
split into two embeddings, each with its own projector and its own contrastive
positive-pair rule:

    * ``h_bio``  — "what made the sound": same event, independent channel augmentations.
    * ``h_site`` — "how it was recorded": different events sharing a channel.

The split dims come from ``configs/train/biosite.yaml`` (``split.bio_dim`` +
``split.site_dim`` must equal the encoder's ``embedding_dim``).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class BioSiteModel(nn.Module):
    """Shared encoder + split embedding + two projection heads.

    Args:
        encoder: A spectrogram encoder returning ``h`` of dim ``bio_dim + site_dim``.
        cfg: The ``configs/train/biosite.yaml`` config (split dims, projector sizes).
    """

    def __init__(self, encoder: nn.Module, cfg: dict[str, Any]) -> None:
        super().__init__()
        raise NotImplementedError("TODO(stage7): split h into h_bio/h_site + two projectors")

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:  # pragma: no cover - stub
        """Return a dict with ``h_bio``, ``h_site`` and their projections.

        Keys: ``h_bio``, ``h_site`` (embeddings) and ``z_bio``, ``z_site``
        (projections used by the contrastive losses).
        """
        raise NotImplementedError("TODO(stage7): BioSiteModel.forward")
