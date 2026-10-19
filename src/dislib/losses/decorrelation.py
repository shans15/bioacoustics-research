"""Optional cross-covariance decorrelation between h_bio and h_site.

Owner implements (section 9). Penalises shared information between the two heads so
h_bio carries biology and h_site carries channel/site. Enabled via
``decorrelation.enabled`` in ``configs/train/biosite.yaml``.
"""

from __future__ import annotations

import torch


def cross_covariance_penalty(h_bio: torch.Tensor, h_site: torch.Tensor) -> torch.Tensor:
    """Penalise cross-covariance between the two embeddings.

    Args:
        h_bio: Biology embeddings, [B, D_bio].
        h_site: Site embeddings, [B, D_site].

    Returns:
        Scalar penalty tensor (e.g. sum of squared off-diagonal cross-covariance).

    Raises:
        NotImplementedError: Always — owner implements in stage 7.
    """
    raise NotImplementedError("TODO(stage7): cross-covariance decorrelation penalty")
