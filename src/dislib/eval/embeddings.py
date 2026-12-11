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


def check_alignment(
    window_id: np.ndarray,
    windows: pd.DataFrame,
    allow_subset: bool = True,
) -> np.ndarray:
    """Check embedding rows align with the window table; return a row-index mapping.

    When ``allow_subset=True`` (default), the embeddings file may cover fewer rows
    than the window table — useful for encoders that cannot process every audio file
    (e.g. Perch when source files are absent from the public GCS bucket). Every id
    in ``window_id`` must still exist in the table; unknown ids are always an error.

    When ``allow_subset=False``, strict full-coverage equality is required.

    Args:
        window_id: String array from the embedding file, shape ``[K]``.
        windows: The frozen window table (``windows.parquet``).
        allow_subset: If True, allow K < N (default True).

    Returns:
        Integer array of shape ``[K]`` where ``result[i]`` is the row index in
        ``windows`` that corresponds to ``window_id[i]``. Use as:
        ``windows.iloc[result].reset_index(drop=True)`` to get the aligned subset.

    Raises:
        ValueError: If any embedding window_id is absent from the table, or if
            ``allow_subset=False`` and coverage is incomplete.
    """
    window_id = np.asarray(window_id, dtype=str)
    table_wids = windows["window_id"].to_numpy().astype(str)

    table_lookup: dict[str, int] = {wid: i for i, wid in enumerate(table_wids)}

    unknown = [w for w in window_id if w not in table_lookup]
    if unknown:
        raise ValueError(
            f"{len(unknown)} embedding window_ids not found in window table "
            f"(first 3: {unknown[:3]})"
        )

    if not allow_subset and len(window_id) < len(table_wids):
        raise ValueError(
            f"embeddings cover {len(window_id)}/{len(table_wids)} rows "
            f"({len(table_wids) - len(window_id)} missing); "
            f"pass allow_subset=True to permit subsets"
        )

    return np.array([table_lookup[w] for w in window_id], dtype=np.intp)
