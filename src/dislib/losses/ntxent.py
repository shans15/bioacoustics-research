"""NT-Xent contrastive loss (SimCLR, Chen et al. 2020)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def nt_xent(z_i: torch.Tensor, z_j: torch.Tensor, temperature: float) -> torch.Tensor:
    """Normalised temperature-scaled cross-entropy loss over positive pairs.

    Concatenates both views into a 2B × D matrix, L2-normalises, computes
    all-pairs cosine similarity, masks self-similarity off the diagonal, then
    optimises each row's positive-pair logit via cross-entropy.  The loss is
    symmetric: nt_xent(z_i, z_j, τ) == nt_xent(z_j, z_i, τ).

    Args:
        z_i: Projections of the first view, shape [B, D].
        z_j: Projections of the second view, shape [B, D]; row k is the
            positive of ``z_i[k]``.
        temperature: Softmax temperature τ > 0.

    Returns:
        Scalar loss tensor (mean over all 2B terms).
    """
    B = z_i.shape[0]
    z = F.normalize(torch.cat([z_i, z_j], dim=0), dim=1)  # [2B, D]

    sim = torch.mm(z, z.T) / temperature  # [2B, 2B]

    # Mask out the diagonal (self-similarity is not a valid negative)
    mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, float("-inf"))

    # Positive indices: row i → i+B, row i+B → i
    targets = torch.cat([
        torch.arange(B, 2 * B, device=z.device),
        torch.arange(0, B, device=z.device),
    ])

    return F.cross_entropy(sim, targets)
