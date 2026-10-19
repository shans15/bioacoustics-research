"""NT-Xent contrastive loss (SimCLR). Owner implements (section 9)."""

from __future__ import annotations

import torch


def nt_xent(z_i: torch.Tensor, z_j: torch.Tensor, temperature: float) -> torch.Tensor:
    """Normalised temperature-scaled cross-entropy loss over positive pairs.

    Args:
        z_i: Projections of the first view, [B, D].
        z_j: Projections of the second view, [B, D]; row k is the positive of
            ``z_i[k]``.
        temperature: Softmax temperature.

    Returns:
        Scalar loss tensor.

    Raises:
        NotImplementedError: Always — owner implements in stage 5.
    """
    raise NotImplementedError("TODO(stage5): NT-Xent loss")
