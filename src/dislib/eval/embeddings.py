"""Embedding-file read/write + alignment check against the window table.

Embedding files are ``data/embeddings/<name>.npz`` with keys (CLAUDE.md section 6.3):
``window_id`` (str array), ``emb`` (float32 [N, D]), ``meta`` (JSON string).

CONTRACT: :func:`check_alignment` must be called before any metric runs — embedding
rows must align with the window table by ``window_id`` (section 2.2, 6.3).
"""

from __future__ import annotations

import json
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

    Args:
        path: Destination path (must end in ``.npz`` or one will be appended).
        window_id: String array of window ids, shape ``[N]``.
        emb: Float32 embeddings, shape ``[N, D]``.
        meta: Metadata dict (encoder name, checkpoint, config hash, git commit).

    Returns:
        Resolved path to the written file.
    """
    path = Path(path)
    np.savez(
        path,
        window_id=np.asarray(window_id, dtype=str),
        emb=emb.astype(np.float32),
        meta=json.dumps(meta),
    )
    # np.savez appends .npz if missing
    return path if path.suffix == ".npz" else path.with_suffix(path.suffix + ".npz")


def read_embeddings(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Read an embedding file.

    Args:
        path: Path to a ``.npz`` file written by :func:`write_embeddings`.

    Returns:
        ``(window_id, emb, meta)`` — str array, float32 array, metadata dict.
    """
    data = np.load(Path(path), allow_pickle=False)
    window_id = data["window_id"].astype(str)
    emb = data["emb"].astype(np.float32)
    meta: dict[str, Any] = json.loads(data["meta"].item())
    return window_id, emb, meta


def check_alignment(window_id: np.ndarray, windows: pd.DataFrame) -> None:
    """Assert embedding rows align with the window table by ``window_id``.

    Order is significant: row i of the embedding must correspond to row i of
    the window table. Raises on length mismatch or any id difference.

    Args:
        window_id: String array from the embedding file.
        windows: The frozen window table (``windows.parquet``).

    Raises:
        ValueError: If lengths differ or any id is out of order / missing.
    """
    expected = windows["window_id"].to_numpy().astype(str)
    if len(window_id) != len(expected):
        raise ValueError(
            f"embedding has {len(window_id)} rows but window table has {len(expected)}"
        )
    if not np.array_equal(window_id, expected):
        raise ValueError(
            "window_id arrays do not match element-wise — reordered or missing ids"
        )
