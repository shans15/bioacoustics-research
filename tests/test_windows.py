"""Contracts for event -> 5 s window building (CLAUDE.md stage 2).

``build_event_windows`` is a stub, so these are expected to FAIL until implemented
(TDD red -> green). They pin the centering, clamping, dedup and tiling rules.
"""

from __future__ import annotations

import pandas as pd
import pytest

from dislib.data.windows import build_event_windows

pytestmark = pytest.mark.stage2


def event(
    start: float,
    end: float,
    label: str = "KW_SRKW",
    soundfile: str = "f1.flac",
    provider: str = "pA",
    event_id: str | None = None,
) -> dict:
    """One event row, matching merge_events output columns."""
    return {
        "event_id": event_id or f"{soundfile}_{label}_{int(start * 1000)}",
        "gcs_key": f"prefix/{provider}/{soundfile}",
        "soundfile": soundfile,
        "provider": provider,
        "deployment": f"{provider}/dep1",
        "label": label,
        "start_s": start,
        "end_s": end,
        "f_min_hz": 1000.0,
        "f_max_hz": 2000.0,
        "orig_sr": 96000,
        "annotation_strength": "weak",
    }


def win(rows: list[dict], L: float = 5.0) -> pd.DataFrame:
    return build_event_windows(pd.DataFrame(rows), window_length_s=L)


def spans(w: pd.DataFrame) -> set[tuple[float, float]]:
    return {(round(s, 3), round(e, 3)) for s, e in zip(w["start_s"], w["end_s"])}


def test_single_event_centered():
    """A short event -> one 5 s window centred on it."""
    w = win([event(2.5, 3.5)])  # centre = 3.0
    assert len(w) == 1
    assert spans(w) == {(0.5, 5.5)}


def test_window_clamped_at_file_start():
    """An event near t=0 -> window clamped to [0, 5], not negative."""
    w = win([event(0.5, 1.0)])  # centre = 0.75 -> would start at -1.75
    assert spans(w) == {(0.0, 5.0)}


def test_all_windows_are_window_length():
    """Every window is exactly window_length_s long."""
    w = win([event(2.5, 3.5), event(100.0, 100.4)])
    assert ((w["end_s"] - w["start_s"]).round(3) == 5.0).all()


def test_close_events_dedup_to_one_window():
    """Two same-label events within a window -> a single window."""
    w = win([event(2.5, 3.5), event(3.5, 4.5)])  # centres 3.0 and 4.0
    assert len(w) == 1


def test_far_events_two_windows():
    """Two same-label events far apart -> two windows."""
    w = win([event(2.5, 3.5), event(19.5, 20.5)])  # centres 3.0 and 20.0
    assert len(w) == 2


def test_different_labels_separate_windows():
    """Overlapping events of different labels -> separate windows."""
    w = win([event(2.5, 3.5, label="KW_SRKW"), event(2.6, 3.6, label="HW")])
    assert len(w) == 2


def test_long_event_is_tiled():
    """An event longer than the window -> multiple tiled windows covering it."""
    w = win([event(10.0, 18.0)])  # 8 s span -> [10,15], [15,20]
    assert len(w) == 2
    assert spans(w) == {(10.0, 15.0), (15.0, 20.0)}


def test_window_id_unique_and_carries_event_id():
    w = win([event(2.5, 3.5), event(50.0, 50.4), event(2.6, 2.8, label="HW")])
    assert w["window_id"].is_unique
    assert w["event_id"].notna().all()
    assert set(["window_id", "gcs_key", "start_s", "end_s", "label", "event_id",
                "provider", "deployment", "orig_sr", "annotation_strength"]).issubset(w.columns)
