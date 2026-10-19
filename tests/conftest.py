"""Shared test fixtures: a tiny synthetic window table, random embeddings, audio.

These are deliberately minimal and self-contained — no network, no real data. The
window table is built to SATISFY ``dis.data.schema.validate`` so tests can start from
a known-good table and introduce specific violations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _make_window_row(
    window_id: str,
    label: str,
    provider: str,
    deployment: str,
    split: str,
    strength: str,
    is_hidden: bool,
    is_heldout: bool,
) -> dict:
    return {
        "window_id": window_id,
        "gcs_key": f"dclde/2027/{provider}/{deployment}.wav",
        "start_s": 0.0,
        "end_s": 5.0,
        "label": label,
        "event_id": f"evt_{window_id}" if label != "background" else None,
        "provider": provider,
        "deployment": deployment,
        "orig_sr": 96000,
        "annotation_strength": strength,
        "split": split,
        "is_hidden": is_hidden,
        "is_heldout_provider": is_heldout,
    }


@pytest.fixture
def synthetic_windows() -> pd.DataFrame:
    """A small schema-valid window table.

    Covers: one deployment per split (no deployment crosses splits), a hidden-class
    row and a held-out-provider row both kept OUT of train, and background rows only
    from a strong provider.
    """
    rows = [
        # train: strong provider, seen classes + background
        _make_window_row("w0", "resident_killer_whale", "pA", "depA1", "train", "strong", False, False),
        _make_window_row("w1", "humpback", "pA", "depA1", "train", "strong", False, False),
        _make_window_row("w2", "background", "pA", "depA1", "train", "strong", False, False),
        # val: different deployment
        _make_window_row("w3", "resident_killer_whale", "pA", "depA2", "val", "strong", False, False),
        # test: seen + hidden class (hidden must not be train)
        _make_window_row("w4", "humpback", "pB", "depB1", "test", "strong", False, False),
        _make_window_row("w5", "offshore_killer_whale", "pB", "depB1", "test", "strong", True, False),
        # test: held-out provider rows (must not be train)
        _make_window_row("w6", "humpback", "pHELD", "depH1", "test", "strong", False, True),
    ]
    df = pd.DataFrame(rows)
    # dtypes matching schema.empty_frame()
    df["start_s"] = df["start_s"].astype("float64")
    df["end_s"] = df["end_s"].astype("float64")
    df["orig_sr"] = df["orig_sr"].astype("int64")
    df["is_hidden"] = df["is_hidden"].astype(bool)
    df["is_heldout_provider"] = df["is_heldout_provider"].astype(bool)
    return df


@pytest.fixture
def random_embeddings(synthetic_windows: pd.DataFrame):
    """Random embeddings aligned row-for-row with ``synthetic_windows``.

    Returns:
        ``(window_id: np.ndarray[str], emb: np.ndarray[float32, [N, D]])``.
    """
    rng = np.random.default_rng(0)
    window_id = synthetic_windows["window_id"].to_numpy().astype(str)
    emb = rng.standard_normal((len(window_id), 16)).astype(np.float32)
    return window_id, emb


@pytest.fixture
def synthetic_audio():
    """A 5 s mono float32 waveform at 32 kHz (a quiet tone + noise)."""
    sr = 32000
    n = sr * 5
    rng = np.random.default_rng(1)
    t = np.arange(n) / sr
    wav = 0.1 * np.sin(2 * np.pi * 2000 * t) + 0.01 * rng.standard_normal(n)
    return wav.astype(np.float32), sr
