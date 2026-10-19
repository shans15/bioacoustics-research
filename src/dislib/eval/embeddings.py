"""Embedding-file read/write + alignment check against the window table.

Owner implements (section 9). Embedding files are ``data/embeddings/<name>.npz`` with
keys (CLAUDE.md section 6.3): ``window_id`` (str array), ``emb`` (float32 [N, D]),
``meta`` (json string: encoder name, checkpoint, config hash, git commit).

CONTRACT: :func:`check_alignment` must be called before any metric runs — embedding
rows must align with the window table by ``window_id`` (section 2.2, 6.3).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def write_embeddings(
    path: str | Path,
    window_id: np.ndarray,
    emb: np.ndarray,
    meta: dict[str, Any],
) -> Path:
    """Write an embedding file (``window_id``, ``emb``, ``meta``) as ``.npz``.

    Raises:
        NotImplementedError: Always — owner implements in stage 3.
    """
    raise NotImplementedError("TODO(stage3): write embeddings npz")


def read_embeddings(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Read an embedding file.

    Returns:
        ``(window_id, emb, meta)``.

    Raises:
        NotImplementedError: Always — owner implements in stage 3.
    """
    raise NotImplementedError("TODO(stage3): read embeddings npz")


def check_alignment(window_id: np.ndarray, windows: pd.DataFrame) -> None:
    """Assert embedding rows align with the window table by ``window_id``.

    Must run before any metric. Raises on any missing/extra/reordered id.

    Raises:
        NotImplementedError: Always — owner implements in stage 3.
    """
    raise NotImplementedError("TODO(stage3): window_id alignment check")
