"""Optional cross-covariance decorrelation between h_bio and h_site.

Penalises shared information between the two heads so h_bio carries biology
and h_site carries channel/site. Enabled via ``decorrelation.enabled`` in
``configs/train/biosite.yaml``.

The penalty is the mean-squared element of the cross-covariance matrix between
h_bio and h_site.  Because h_bio and h_site share *no* dimensions, every
element of the ``[D_bio x D_site]`` matrix is "off-diagonal" in the cross
sense -- there is no auto-covariance to exclude.

**Formula and scale invariance.**  The unbiased cross-covariance is::

    C = (h_bio_c.T @ h_site_c) / (B - 1)   # shape [D_bio, D_site]

and the penalty is::

    penalty = (C ** 2).sum() / (D_bio * D_site)

Normalising by ``D_bio * D_site`` (the total number of cross-covariance
elements) makes the penalty a *mean* squared element rather than a sum.  This
keeps the scale independent of both batch size and embedding dimension, so
``lambda_decorr`` in ``biosite.yaml`` can be treated as a fixed hyperparameter
regardless of batch size.

**Relationship to VICReg / Barlow Twins.**  VICReg's off-diagonal covariance
penalty is defined on the *auto*-covariance of a single head (Bardes et al.,
2022). Barlow Twins normalises per dimension by standard deviation before
computing cross-correlation (Zbontar et al., 2021).  Neither applies a second
``/ B`` after forming the covariance, and neither operates on a cross-covariance
between two separate heads.  This function is a simpler formulation tuned for
the two-head CDPAM architecture; it is *not* a direct port of either paper.
"""

from __future__ import annotations

import torch


def cross_covariance_penalty(h_bio: torch.Tensor, h_site: torch.Tensor) -> torch.Tensor:
    """Penalise cross-covariance between the two embeddings.

    Algorithm:
        1. Mean-centre each matrix along the batch dimension.
        2. Compute the unbiased cross-covariance matrix
           ``C = (h_bio_c.T @ h_site_c) / (B - 1)``  -- shape ``[D_bio, D_site]``.
        3. Return ``(C ** 2).sum() / (D_bio * D_site)`` -- a non-negative scalar
           that is zero iff h_bio and h_site are batch-mean-uncorrelated, and
           whose scale is independent of batch size and embedding dimension.

    Args:
        h_bio: Biology embeddings, ``[B, D_bio]``.  B must be >= 2.
        h_site: Site embeddings, ``[B, D_site]``.  Must share the same B.

    Returns:
        Non-negative scalar penalty tensor.  Zero when the two embedding
        matrices are perfectly uncorrelated; positive otherwise.

    Raises:
        ValueError: If ``B < 2`` (unbiased covariance is undefined for a single
            sample).
    """
    b = h_bio.shape[0]
    if b < 2:
        raise ValueError(
            f"cross_covariance_penalty requires B >= 2 for an unbiased estimate, "
            f"got B={b}."
        )

    d_bio = h_bio.shape[1]
    d_site = h_site.shape[1]

    # Mean-centre along batch dimension.
    h_bio_c = h_bio - h_bio.mean(dim=0, keepdim=True)   # [B, D_bio]
    h_site_c = h_site - h_site.mean(dim=0, keepdim=True)  # [B, D_site]

    # Unbiased cross-covariance matrix: [D_bio, D_site].
    c = (h_bio_c.T @ h_site_c) / (b - 1)

    # Mean squared element: scale-invariant w.r.t. both B and embedding dims.
    return (c ** 2).sum() / (d_bio * d_site)
