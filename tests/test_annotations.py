"""Contracts for annotation loading + event merging (CLAUDE.md stage 2).

``load_annotations`` is implemented, so those tests should PASS now.
``merge_events`` is still a stub, so its tests are expected to FAIL until the owner
implements it (TDD red -> green). They encode the exact behaviour to build toward.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dislib.data.annotations import load_annotations, merge_events

pytestmark = pytest.mark.stage2


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def box(
    start: float,
    end: float,
    label: str = "KW_SRKW",
    soundfile: str = "f1.flac",
    provider: str = "pA",
    f_min: float = 1000.0,
    f_max: float = 2000.0,
) -> dict:
    """One normalised box row, matching ``load_annotations`` output columns."""
    return {
        "gcs_key": f"prefix/{provider}/{soundfile}",
        "soundfile": soundfile,
        "provider": provider,
        "deployment": f"{provider}/dep1",
        "label": label,
        "start_s": start,
        "end_s": end,
        "f_min_hz": f_min,
        "f_max_hz": f_max,
        "orig_sr": 96000,
        "annotation_strength": "weak",
        "annotation_level": "Call",
        "kw_certain": 1.0,
    }


def events_from(rows: list[dict]) -> pd.DataFrame:
    """Run merge_events on a hand-built box table."""
    return merge_events(pd.DataFrame(rows))


def spans(ev: pd.DataFrame) -> set[tuple[float, float]]:
    """The set of (start_s, end_s) spans in an events frame, rounded for comparison."""
    return {(round(s, 3), round(e, 3)) for s, e in zip(ev["start_s"], ev["end_s"])}


# --------------------------------------------------------------------------- #
# load_annotations — implemented, should PASS
# --------------------------------------------------------------------------- #
def _raw_csv(tmp_path):
    """Write a tiny raw-schema CSV covering the label/strength/freq edge cases."""
    rows = [
        # bare KW (no ecotype) -> label "KW"
        dict(Soundfile="a.flac", Dataset="d1", LowFreqHz=500, HighFreqHz=3000,
             FileEndSec=2.0, UTC="2020", FileBeginSec=1.0, ClassSpecies="KW", KW=1,
             KW_certain=np.nan, Ecotype=np.nan, Provider="DFO_CRP",
             AnnotationLevel="Call", FilePath="x", FileOk=True),
        # KW + ecotype -> label "KW_SRKW"
        dict(Soundfile="b.flac", Dataset="d2", LowFreqHz=800, HighFreqHz=4000,
             FileEndSec=3.0, UTC="2020", FileBeginSec=2.5, ClassSpecies="KW", KW=1,
             KW_certain=1.0, Ecotype="SRKW", Provider="JASCO_VFPA",
             AnnotationLevel="Call", FilePath="x", FileOk=True),
        # OrcaSound with missing freq bounds -> kept (NaN), strength weak
        dict(Soundfile="c.flac", Dataset="d3", LowFreqHz=np.nan, HighFreqHz=np.nan,
             FileEndSec=4.0, UTC="2020", FileBeginSec=3.0, ClassSpecies="AB", KW=0,
             KW_certain=np.nan, Ecotype=np.nan, Provider="OrcaSound",
             AnnotationLevel="Detection", FilePath="x", FileOk=True),
        # SIMRES -> strength strong
        dict(Soundfile="e.flac", Dataset="d4", LowFreqHz=100, HighFreqHz=500,
             FileEndSec=6.0, UTC="2020", FileBeginSec=5.0, ClassSpecies="HW", KW=0,
             KW_certain=np.nan, Ecotype=np.nan, Provider="SIMRES",
             AnnotationLevel="Call", FilePath="x", FileOk=True),
    ]
    p = tmp_path / "ann.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def test_label_bare_kw_is_generic(tmp_path):
    df = load_annotations(_raw_csv(tmp_path))
    assert df.loc[df["soundfile"] == "a.flac", "label"].iloc[0] == "KW"


def test_label_kw_with_ecotype(tmp_path):
    df = load_annotations(_raw_csv(tmp_path))
    assert df.loc[df["soundfile"] == "b.flac", "label"].iloc[0] == "KW_SRKW"


def test_missing_freq_bounds_kept(tmp_path):
    df = load_annotations(_raw_csv(tmp_path))
    row = df.loc[df["soundfile"] == "c.flac"].iloc[0]
    assert pd.isna(row["f_min_hz"]) and pd.isna(row["f_max_hz"])


def test_annotation_strength_strong_only_simres(tmp_path):
    df = load_annotations(_raw_csv(tmp_path))
    strong = set(df.loc[df["annotation_strength"] == "strong", "provider"])
    assert strong == {"SIMRES"}


# --------------------------------------------------------------------------- #
# merge_events — stub, expected to FAIL until implemented (threshold default 0.5)
# --------------------------------------------------------------------------- #
def test_merge_identical_spans():
    """Case 1: two identical boxes -> one event, same span."""
    ev = events_from([box(2.0, 3.0), box(2.0, 3.0)])
    assert len(ev) == 1
    assert spans(ev) == {(2.0, 3.0)}


def test_merge_nested_harmonic():
    """Case 2: nested [2,3] & [2.2,2.8] -> IoU 0.6 >= 0.5 -> one event, outer span."""
    ev = events_from([box(2.0, 3.0), box(2.2, 2.8)])
    assert len(ev) == 1
    assert spans(ev) == {(2.0, 3.0)}


def test_barely_touching_not_merged():
    """Case 3: [2,3] & [2.9,4] -> IoU ~0.05 < 0.5 -> two separate events."""
    ev = events_from([box(2.0, 3.0), box(2.9, 4.0)])
    assert len(ev) == 2
    assert spans(ev) == {(2.0, 3.0), (2.9, 4.0)}


def test_chain_merges_transitively():
    """Case 4: A-B-C chain, each adjacent pair IoU>=0.5 -> one event spanning all."""
    ev = events_from([box(2.0, 3.0), box(2.2, 3.2), box(2.4, 3.4)])
    assert len(ev) == 1
    assert spans(ev) == {(2.0, 3.4)}


def test_different_labels_never_merge():
    """Case 5: overlapping boxes of DIFFERENT labels stay separate."""
    ev = events_from([box(2.0, 3.0, label="KW_SRKW"), box(2.1, 3.1, label="HW")])
    assert len(ev) == 2


def test_event_id_is_unique():
    """Every emitted event carries a unique, non-null event_id."""
    ev = events_from([box(2.0, 3.0), box(10.0, 11.0), box(2.2, 2.8)])
    assert ev["event_id"].notna().all()
    assert ev["event_id"].is_unique
