"""Load and normalise the collated annotation CSV into events.

Stage 2 logic. The owner implements this (CLAUDE.md section 9).

Data trap (section 10): some subsets annotate each harmonic separately — merge
overlapping/harmonic boxes into single events before counting.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# --- Lookup tables. These MIRROR configs/data.yaml; keep them in sync. ---
# (A §2-pure version would read these from data.yaml at call time; kept as module
# constants here so the function stays a pure CSV->DataFrame transform and is trivial
# to unit-test. TODO(stage2): load from config if these start drifting.)

# Provider -> bucket sub-folder under gcs.prefix (from the data.yaml provider table).
PROVIDER_FOLDER: dict[str, str] = {
    "DFO_CRP": "dfo_crp",
    "DFO_WDLP": "dfo_wdlp",
    "JASCO_VFPA": "vfpa",
    "JASCO_VFPA_ONC": "vfpa/onc",
    "ONC": "onc",
    "OrcaSound": "orcasound",
    "SIMRES": "simres",
    "SIO": "scripps",
    "SMRUConsulting": "smru",
    "UAF_NGOS": "uaf",
}

# Bucket prefix (configs/data.yaml -> gcs.prefix).
GCS_PREFIX = "dclde/2027/dclde_2027_killer_whales/"

# Only exhaustively/continuously annotated providers are safe to sample `background`
# from (configs/data.yaml -> strong_providers).
STRONG_PROVIDERS: set[str] = {"SIMRES"}

# PROVISIONAL per-provider sample rate (Hz), probed from ONE file per folder on
# 2026-10-04. orig_sr varies WITHIN some providers, so this only seeds the column —
# it MUST be overwritten with each file's real header value at feature-cache time.
PROVIDER_SR_HINT: dict[str, int] = {
    "DFO_CRP": 16000,
    "JASCO_VFPA": 64000,
    "DFO_WDLP": 192000,
    "UAF_NGOS": 24000,
    "SIMRES": 128000,
    "SIO": 200000,
    "ONC": 64000,
    "OrcaSound": 20000,
    "JASCO_VFPA_ONC": 64000,
    "SMRUConsulting": 250000,
}

# Split grouping granularity (a pandas period alias). Region-level Provider/Dataset
# is too coarse — see the deployment comment in load_annotations. "D" (daily) was
# chosen over "W" (weekly) because it rebalances the splits far better
# (~48/8/44 vs ~29/4/66 train/val/test). Recorded in configs/data.yaml
# (splits.deployment_time_bucket).
DEPLOYMENT_TIME_BUCKET = "D"


def load_annotations(csv_path: str | Path) -> pd.DataFrame:
    """Load the collated annotation CSV and normalise its columns.

    Args:
        csv_path: Path to the collated annotations CSV (from stage 1).

    Returns:
        A DataFrame with one row per box and normalised columns: ``gcs_key``,
        ``soundfile``, ``provider``, ``deployment``, ``label``, ``start_s``,
        ``end_s``, ``f_min_hz``, ``f_max_hz``, ``orig_sr`` (provisional),
        ``annotation_strength``, plus ``annotation_level`` and ``kw_certain`` kept
        for later filtering.

    Notes:
        - ``label`` is ``ClassSpecies`` with the killer-whale ``Ecotype`` appended
          when present; bare KW (no ecotype) stays ``"KW"`` (generic-KW decision,
          configs/data.yaml).
        - ``f_min_hz`` / ``f_max_hz`` keep their NaNs (OrcaSound's bound-less boxes;
          keep-missing-freq decision, configs/data.yaml).
        - ``gcs_key`` is a BEST-EFFORT path; confirm the bucket sub-path against
          ``dislib.data.gcs.list_blobs`` before downloading in stage 2.
    """
    df = pd.read_csv(csv_path, low_memory=False)

    # 1. Keep only usable files (defensive; FileOk is all True in the current CSV).
    df = df[df["FileOk"]].copy()

    # 2. Build the label. Ecotype is NaN for all non-KW rows AND for bare-KW rows,
    #    so `"KW_" + Ecotype` would give NaN — guard with an explicit KW+eco mask.
    eco = df["Ecotype"].fillna("")
    is_kw_with_eco = (df["ClassSpecies"] == "KW") & (eco != "")
    label = df["ClassSpecies"].where(~is_kw_with_eco, "KW_" + eco)

    # 3. deployment = Provider/Dataset/<time-bucket> — the split grouping key.
    #    Region-level Provider/Dataset is too coarse: DFO_CRP's two region
    #    "deployments" each hold a few hidden-class boxes, so the deployment-grouped
    #    split (correctly) exiles the WHOLE region from training — dumping 76% of the
    #    data, all humpback and all background into test (~11/2/87 train/val/test).
    #    Fix: sub-divide each region into per-day buckets keyed on each SOUNDFILE's
    #    earliest UTC, so a file is ATOMIC (its windows never cross a split) while
    #    only the days that actually contain hidden boxes leave training. Rebalances
    #    to ~48/8/44 and lets background span all three splits. (CLAUDE.md sec 2.4.)
    #    UTC mixes ISO forms (with and without fractional seconds), so parse with
    #    format="ISO8601"; any unparseable/missing timestamp falls back to the "na"
    #    bucket (those files then group together within their region — still atomic).
    utc = pd.to_datetime(df["UTC"], format="ISO8601", errors="coerce")
    file_day = (
        utc.groupby(df["Soundfile"])
        .transform("min")
        .dt.to_period(DEPLOYMENT_TIME_BUCKET)
        .astype(str)
        .replace("NaT", "na")  # period-NaT -> string
        .fillna("na")          # ...and any residual real NaN
    )
    deployment = (
        df["Provider"].astype(str) + "/" + df["Dataset"].astype(str) + "/" + file_day
    )

    # 4. gcs_key: prefix + provider folder + soundfile (BEST-EFFORT; see docstring).
    folder = df["Provider"].map(PROVIDER_FOLDER)
    gcs_key = GCS_PREFIX + folder + "/" + df["Soundfile"].astype(str)

    # 5. Assemble the normalised frame (whole-column ops, no row loops).
    out = pd.DataFrame(
        {
            "gcs_key": gcs_key,
            "soundfile": df["Soundfile"].astype(str),
            "provider": df["Provider"].astype(str),
            "deployment": deployment,
            "label": label,
            "start_s": df["FileBeginSec"].astype(float),
            "end_s": df["FileEndSec"].astype(float),
            "f_min_hz": df["LowFreqHz"].astype(float),   # NaN kept
            "f_max_hz": df["HighFreqHz"].astype(float),  # NaN kept
            "orig_sr": df["Provider"].map(PROVIDER_SR_HINT).astype("Int64"),  # PROVISIONAL
            "annotation_strength": np.where(
                df["Provider"].isin(STRONG_PROVIDERS), "strong", "weak"
            ),
            "annotation_level": df["AnnotationLevel"].astype(str),
            "kw_certain": df["KW_certain"],  # nullable float: 1.0 / 0.0 / NaN
        }
    )

    # 6. Fail-fast checks on GENERAL invariants only (these hold for any valid input,
    #    so the function stays reusable/testable). Dataset-specific sanity (e.g. "32
    #    deployments", "10 providers") belongs in stage-1 exploration, not here.
    required = ["gcs_key", "provider", "deployment", "label", "start_s", "end_s"]
    assert out[required].notna().all().all(), "null in a required column"
    assert (out["end_s"] >= out["start_s"]).all(), "found negative-duration boxes"

    return out.reset_index(drop=True)


def _temporal_iou(s1: float, e1: float, s2: float, e2: float) -> float:
    """Intersection-over-union of two time intervals [s1,e1], [s2,e2]."""
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = (e1 - s1) + (e2 - s2) - inter
    if union > 0:
        return inter / union
    # both zero-length: merge only if they are the exact same instant.
    return 1.0 if (s1 == s2 and e1 == e2) else 0.0


def _finalise_event(members: list[pd.Series]) -> dict:
    """Collapse the member boxes of one event into a single event row."""
    m = pd.DataFrame(members)
    first = members[0]
    start_s = float(m["start_s"].min())
    end_s = float(m["end_s"].max())
    stem = str(first["soundfile"]).rsplit(".", 1)[0]  # drop extension
    # start_ms alone collides when two non-merged events share a start (same start,
    # different end, IoU<threshold). Two separate events can't share BOTH start and
    # end (identical spans would have merged), so {start_ms}_{end_ms} is unique.
    start_ms = int(round(start_s * 1000))
    end_ms = int(round(end_s * 1000))
    return {
        "event_id": f"{stem}_{first['label']}_{start_ms}_{end_ms}",
        "gcs_key": first["gcs_key"],
        "soundfile": first["soundfile"],
        "provider": first["provider"],
        "deployment": first["deployment"],
        "label": first["label"],
        "start_s": start_s,
        "end_s": end_s,
        "f_min_hz": m["f_min_hz"].min(),  # skipna by default
        "f_max_hz": m["f_max_hz"].max(),
        "orig_sr": first["orig_sr"],
        "annotation_strength": first["annotation_strength"],
        "n_boxes": len(members),
    }


def merge_events(
    annotations: pd.DataFrame,
    time_iou_threshold: float = 0.5,
) -> pd.DataFrame:
    """Merge overlapping / harmonic boxes of the same label into single events.

    Boxes are merged only within the same ``(soundfile, label)`` group (never across
    labels). Within a group, a sorted sweep extends the current event while the next
    box's temporal IoU against the *running* event interval is >= the threshold —
    which also fuses transitive chains (A-B-C) correctly.

    Args:
        annotations: Normalised per-box annotations from :func:`load_annotations`.
        time_iou_threshold: Minimum temporal IoU for two boxes of the same label in
            the same file to be merged. Default 0.5 (above the 90th percentile of the
            observed overlap distribution; see stage-2 EDA).

    Returns:
        An events DataFrame with one row per merged event and a stable, unique
        ``event_id`` (``{soundfile_stem}_{label}_{start_ms}``).
    """
    merged: list[dict] = []

    # Group by the (file, label) fence; sort=False keeps it cheap and order-stable.
    for _key, grp in annotations.groupby(["soundfile", "label"], sort=False):
        grp = grp.sort_values("start_s")

        members: list[pd.Series] = []
        cur_start = cur_end = None
        for _, row in grp.iterrows():
            if not members:
                members = [row]
                cur_start, cur_end = row["start_s"], row["end_s"]
                continue

            iou = _temporal_iou(row["start_s"], row["end_s"], cur_start, cur_end)
            if iou >= time_iou_threshold:
                members.append(row)
                cur_end = max(cur_end, row["end_s"])  # start stays min (sorted)
            else:
                merged.append(_finalise_event(members))
                members = [row]
                cur_start, cur_end = row["start_s"], row["end_s"]

        if members:
            merged.append(_finalise_event(members))

    events = pd.DataFrame(merged)
    assert events["event_id"].is_unique, "duplicate event_id after merge"
    return events.reset_index(drop=True)
