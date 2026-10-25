"""Contracts for event -> 5 s window building (CLAUDE.md stage 2).

``build_event_windows`` is a stub, so these are expected to FAIL until implemented
(TDD red -> green). They pin the centering, clamping, dedup and tiling rules.
"""

from __future__ import annotations

import pandas as pd
import pytest

from dislib.data.windows import build_event_windows, sample_background_windows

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


# --------------------------------------------------------------------------- #
# sample_background_windows — stub, expected to FAIL until implemented.
# Rule: non-overlapping 5 s windows tiled into free gaps (incl. [0, first_event])
# of STRONG-provider files only; never overlapping a real event; after the last
# event is excluded (file duration unknown). See CLAUDE.md §10 background trap.
# --------------------------------------------------------------------------- #
STRONG = ["SIMRES"]


def bg(rows: list[dict], strong=STRONG, n=100, L=5.0, seed=0) -> pd.DataFrame:
    return sample_background_windows(
        pd.DataFrame(rows), strong_providers=strong, n_per_provider=n,
        window_length_s=L, seed=seed,
    )


def _overlaps_any_event(w: pd.DataFrame, events: list[tuple[float, float]]) -> bool:
    for s, e in zip(w["start_s"], w["end_s"]):
        for es, ee in events:
            if s < ee and es < e:  # strict interval overlap
                return True
    return False


def test_background_only_from_strong_providers():
    """Background is sampled only from strong providers; weak providers ignored."""
    rows = [
        event(10.0, 11.0, soundfile="s.flac", provider="SIMRES"),
        event(30.0, 31.0, soundfile="s.flac", provider="SIMRES"),
        event(10.0, 11.0, soundfile="w.flac", provider="DFO_CRP"),  # weak -> ignored
        event(30.0, 31.0, soundfile="w.flac", provider="DFO_CRP"),
    ]
    b = bg(rows)
    assert len(b) > 0
    assert set(b["provider"]) == {"SIMRES"}


def test_background_windows_land_in_gaps_only():
    """Every background window is 5 s, labelled background, and avoids real events."""
    evs = [(10.0, 11.0), (30.0, 31.0)]
    rows = [event(s, e, soundfile="s.flac", provider="SIMRES") for s, e in evs]
    b = bg(rows)
    assert (b["label"] == "background").all()
    assert ((b["end_s"] - b["start_s"]).round(3) == 5.0).all()
    assert not _overlaps_any_event(b, evs)


def test_background_tiles_expected_spans():
    """Gaps [0,10] and [11,30] with L=5 -> [0,5],[5,10],[11,16],[16,21],[21,26]."""
    rows = [
        event(10.0, 11.0, soundfile="s.flac", provider="SIMRES"),
        event(30.0, 31.0, soundfile="s.flac", provider="SIMRES"),
    ]
    b = bg(rows)
    assert spans(b) == {(0.0, 5.0), (5.0, 10.0), (11.0, 16.0), (16.0, 21.0), (21.0, 26.0)}


def test_background_capped_at_n_per_provider():
    """No more than n_per_provider windows per provider."""
    rows = [
        event(10.0, 11.0, soundfile="s.flac", provider="SIMRES"),
        event(30.0, 31.0, soundfile="s.flac", provider="SIMRES"),
    ]
    b = bg(rows, n=2)
    assert len(b) == 2
    assert set(b["provider"]) == {"SIMRES"}


def test_background_rows_have_no_event_id_and_unique_ids():
    rows = [
        event(10.0, 11.0, soundfile="s.flac", provider="SIMRES"),
        event(30.0, 31.0, soundfile="s.flac", provider="SIMRES"),
    ]
    b = bg(rows)
    assert b["event_id"].isna().all()
    assert b["window_id"].is_unique
    assert set(["window_id", "gcs_key", "start_s", "end_s", "label", "event_id",
                "provider", "deployment", "orig_sr", "annotation_strength"]).issubset(b.columns)
