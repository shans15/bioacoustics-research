"""Disentangled two-head model: shared encoder -> h_bio / h_site. Owner implements.

Core idea (CLAUDE.md section 1, after CDPAM): one shared encoder whose output ``h`` is
split into two embeddings, each with its own projector and its own contrastive
positive-pair rule:

    * ``h_bio``  -- "what made the sound": same event, independent channel augmentations.
    * ``h_site`` -- "how it was recorded": different events sharing a channel.

The split dims come from ``configs/train/biosite.yaml`` (``split.bio_dim`` +
``split.site_dim`` must equal the encoder's ``embedding_dim``).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from dislib.models.heads import ProjectionHead


class BioSiteModel(nn.Module):
    """Shared encoder + split embedding + two projection heads.

    The encoder's output ``h`` (dim = ``bio_dim + site_dim``) is sliced along
    dim=1: the first ``bio_dim`` dims become ``h_bio`` (what made the sound)
    and the last ``site_dim`` dims become ``h_site`` (how it was recorded).
    Each half is then passed through its own independent
    :class:`~dislib.models.heads.ProjectionHead` to produce ``z_bio`` /
    ``z_site`` used by the contrastive losses during training.

    Args:
        encoder: A spectrogram encoder returning ``h`` of shape
            ``[B, bio_dim + site_dim]``.  If the encoder exposes its output
            dimension via a final ``nn.Linear`` layer at ``encoder.fc``, the
            dimension is validated against ``bio_dim + site_dim`` at
            construction time.  Otherwise the mismatch is caught on the first
            forward pass via a shape error from ``ProjectionHead``.
        cfg: Config dict containing:

            * ``cfg["split"]["bio_dim"]``      -- first N dims -> biology head.
            * ``cfg["split"]["site_dim"]``     -- last M dims -> site head.
            * ``cfg["projector"]["hidden_dim"]`` -- hidden width of each MLP head.
            * ``cfg["projector"]["out_dim"]``    -- projected output dim.

    Raises:
        ValueError: If the encoder exposes ``encoder.fc.out_features`` and it
            does not equal ``bio_dim + site_dim``.
    """

    def __init__(self, encoder: nn.Module, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.encoder = encoder

        split_cfg: dict[str, int] = cfg["split"]
        proj_cfg: dict[str, int] = cfg["projector"]

        self.bio_dim: int = split_cfg["bio_dim"]
        self.site_dim: int = split_cfg["site_dim"]
        hidden_dim: int = proj_cfg["hidden_dim"]
        out_dim: int = proj_cfg["out_dim"]

        # Early dim-mismatch check: TinyCNN and ResNet both expose their output
        # dimension via encoder.fc (an nn.Linear).  If present, validate now so
        # the error is surfaced at construction time with a clear message.
        fc = getattr(encoder, "fc", None)
        if isinstance(fc, nn.Linear):
            encoder_dim = fc.out_features
            if encoder_dim != self.bio_dim + self.site_dim:
                raise ValueError(
                    f"bio_dim ({self.bio_dim}) + site_dim ({self.site_dim}) = "
                    f"{self.bio_dim + self.site_dim} does not match the encoder's "
                    f"output dimension ({encoder_dim}).  Update configs/train/biosite.yaml "
                    f"so that split.bio_dim + split.site_dim == model embedding_dim."
                )

        self.proj_bio = ProjectionHead(self.bio_dim, hidden_dim, out_dim)
        self.proj_site = ProjectionHead(self.site_dim, hidden_dim, out_dim)
        self.bn = nn.BatchNorm1d(self.bio_dim + self.site_dim)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encode ``x`` and return the split embeddings plus their projections.

        Args:
            x: Spectrogram batch ``[B, 1, F, T]``.

        Returns:
            A dict with four keys:

            * ``h_bio``  -- first ``bio_dim`` dims of ``h``, shape ``[B, bio_dim]``.
            * ``h_site`` -- last ``site_dim`` dims of ``h``, shape ``[B, site_dim]``.
            * ``z_bio``  -- ``ProjectionHead(h_bio)``, shape ``[B, out_dim]``.
            * ``z_site`` -- ``ProjectionHead(h_site)``, shape ``[B, out_dim]``.
        """
        h: torch.Tensor = self.encoder(x)  # [B, bio_dim + site_dim]
        h = self.bn(h)                      # normalise before split to prevent collapse
        h_bio = h[:, : self.bio_dim]        # [B, bio_dim]
        h_site = h[:, self.bio_dim :]       # [B, site_dim]
        z_bio = self.proj_bio(h_bio)        # [B, out_dim]
        z_site = self.proj_site(h_site)     # [B, out_dim]
        return {"h_bio": h_bio, "h_site": h_site, "z_bio": z_bio, "z_site": z_site}
