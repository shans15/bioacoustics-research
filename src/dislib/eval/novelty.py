"""Novelty scores: kNN distance, max-softmax. Owner implements (section 9).

Later (out of scope now): Mahalanobis, relative Mahalanobis.
"""

from __future__ import annotations

import numpy as np


def knn_distance_scores(
    train_known_emb: np.ndarray,
    test_emb: np.ndarray,
    k: int,
) -> np.ndarray:
    """Mean distance from each test row to its ``k`` nearest train known-class rows.

    Higher = more novel.

    Raises:
        NotImplementedError: Always — owner implements.
    """
    raise NotImplementedError("TODO(eval): kNN distance novelty score")


def max_softmax_scores(logits: np.ndarray) -> np.ndarray:
    """Max-softmax novelty score (1 - max softmax probability).

    Raises:
        NotImplementedError: Always — owner implements.
    """
    raise NotImplementedError("TODO(eval): max-softmax novelty score")
