"""Novelty scores: kNN distance, max-softmax.

Later (out of scope now): Mahalanobis, relative Mahalanobis.
"""

from __future__ import annotations

import numpy as np


def knn_distance_scores(
    train_known_emb: np.ndarray,
    test_emb: np.ndarray,
    k: int,
) -> np.ndarray:
    """Mean Euclidean distance from each test row to its k nearest train rows.

    Higher score = more novel.

    Args:
        train_known_emb: Known-class training embeddings, shape ``[N_train, D]``.
        test_emb: Test embeddings to score, shape ``[N_test, D]``.
        k: Number of nearest neighbours.

    Returns:
        Novelty scores, shape ``[N_test]``.
    """
    from sklearn.neighbors import NearestNeighbors

    k = min(k, len(train_known_emb))
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean", algorithm="auto")
    nn.fit(train_known_emb)
    distances, _ = nn.kneighbors(test_emb)
    return distances.mean(axis=1)


def max_softmax_scores(logits: np.ndarray) -> np.ndarray:
    """Max-softmax novelty score (1 - max softmax probability).

    Raises:
        NotImplementedError: Always — owner implements.
    """
    raise NotImplementedError("TODO(eval): max-softmax novelty score")
