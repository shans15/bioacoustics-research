"""Linear probes: species F1, provider-ID leakage, species-from-site.

Owner implements (section 9). Lower provider_leakage is better for h_bio; lower
species_from_site is better for h_site.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def species_probe_f1(
    train_emb: np.ndarray,
    train_labels: np.ndarray,
    seen_test_emb: np.ndarray,
    seen_test_labels: np.ndarray,
    heldout_test_emb: np.ndarray,
    heldout_test_labels: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, float]:
    """Train a species probe on train rows; macro-F1 on seen vs held-out provider.

    Raises:
        NotImplementedError: Always — owner implements.
    """
    raise NotImplementedError("TODO(eval): species linear probe (seen vs held-out provider)")


def provider_leakage(
    emb: np.ndarray,
    provider_labels: np.ndarray,
    cfg: dict[str, Any],
) -> float:
    """Probe accuracy predicting provider from the embedding (lower better for h_bio).

    Raises:
        NotImplementedError: Always — owner implements.
    """
    raise NotImplementedError("TODO(eval): provider-ID leakage probe")


def species_from_site(
    site_emb: np.ndarray,
    species_labels: np.ndarray,
    cfg: dict[str, Any],
) -> float:
    """Probe accuracy predicting species from h_site (lower better).

    Raises:
        NotImplementedError: Always — owner implements.
    """
    raise NotImplementedError("TODO(eval): species-from-site probe")
