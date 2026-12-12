"""Parse Raven selection table CSVs into bounding-box DataFrames.

Raven Pro exports selection tables as tab-separated files. The DCLDE 2013
North Atlantic right whale upcall logs use these tables; each row is one
annotated selection with a time span (seconds) and a frequency span (Hz).

This module normalises the (often inconsistent) column names into a stable
schema and splits confirmed detections from "possible" ones so the two can be
reported separately, per the project spec.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Canonical output columns produced by :func:`load_raven_boxes`.
_OUTPUT_COLUMNS = ["begin_s", "end_s", "low_hz", "high_hz", "label", "file_path"]

# Candidate source-column names, in priority order, for each output field.
# Matching is done case-insensitively and whitespace-insensitively.
_COLUMN_ALIASES: dict[str, list[str]] = {
    "begin_s": ["Begin Time (s)", "Begin Time", "Start Time (s)"],
    "end_s": ["End Time (s)", "End Time", "Stop Time (s)"],
    "low_hz": ["Low Freq (Hz)", "Low Frequency (Hz)", "Low Freq", "Min Freq (Hz)"],
    "high_hz": ["High Freq (Hz)", "High Frequency (Hz)", "High Freq", "Max Freq (Hz)"],
    "label": ["Species", "Call Type", "Annotation", "Call", "Tags", "Class"],
    "file_path": ["Begin File", "Begin Path", "File", "Filename", "Sound File"],
}

# Values (lower-cased) that count as a confirmed detection.
_DETECTED_VALUES = {"detected", "upcall"}
# Values (lower-cased) that count as a "possible" detection.
_POSSIBLE_VALUES = {"possibly_detected", "possibly detected", "possible", "possibly"}


def _normalise(name: str) -> str:
    """Lower-case and collapse whitespace in a column name for matching."""
    return " ".join(str(name).strip().lower().split())


def _find_column(df: pd.DataFrame, aliases: list[str]) -> str | None:
    """Return the first column in ``df`` matching any alias, or ``None``.

    Args:
        df: The DataFrame whose columns are searched.
        aliases: Candidate source-column names in priority order.

    Returns:
        The actual column name present in ``df``, or ``None`` if no alias
        matches.
    """
    lookup = {_normalise(c): c for c in df.columns}
    for alias in aliases:
        key = _normalise(alias)
        if key in lookup:
            return lookup[key]
    return None


def load_raven_boxes(csv_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load a Raven selection table into normalised detection DataFrames.

    Raven selection tables are tab-separated. Column names vary between
    exports, so each output field is resolved from a list of known aliases
    (see ``_COLUMN_ALIASES``). Missing optional columns fall back to sensible
    defaults: ``label`` defaults to ``"upcall"`` and ``file_path`` defaults to
    an empty string.

    Rows are split by their label:

    * confirmed detections (label in ``{"detected", "upcall"}``, case
      insensitive) go into the first returned DataFrame;
    * "possible" detections (label in ``{"possibly_detected", ...}``) go into
      the second.

    Any rows whose label matches neither set are dropped.

    Args:
        csv_path: Path to the Raven selection-table ``.csv``/``.txt`` file.

    Returns:
        A ``(detected_df, possible_df)`` tuple. Both DataFrames have the
        columns ``begin_s``, ``end_s``, ``low_hz``, ``high_hz``, ``label`` and
        ``file_path``; numeric columns are ``float``.

    Raises:
        FileNotFoundError: If ``csv_path`` does not exist.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Raven selection table not found: {csv_path}")

    raw = pd.read_csv(csv_path, sep="\t", dtype=str, keep_default_na=False)

    out = pd.DataFrame(index=raw.index)
    for field, aliases in _COLUMN_ALIASES.items():
        col = _find_column(raw, aliases)
        if col is not None:
            out[field] = raw[col]
        elif field == "label":
            out[field] = "upcall"
        elif field == "file_path":
            out[field] = ""
        else:
            out[field] = pd.NA

    for field in ("begin_s", "end_s", "low_hz", "high_hz"):
        out[field] = pd.to_numeric(out[field], errors="coerce")

    out["label"] = out["label"].fillna("upcall").astype(str)
    out["file_path"] = out["file_path"].fillna("").astype(str)
    out = out[_OUTPUT_COLUMNS]

    label_key = out["label"].map(_normalise)
    detected_mask = label_key.isin(_DETECTED_VALUES)
    possible_mask = label_key.isin(_POSSIBLE_VALUES)

    detected_df = out[detected_mask].reset_index(drop=True)
    possible_df = out[possible_mask].reset_index(drop=True)
    return detected_df, possible_df


def boxes_for_file(all_boxes: pd.DataFrame, audio_file: str) -> pd.DataFrame:
    """Return the subset of boxes belonging to a specific audio file.

    Matching is done on the basename of both the stored ``file_path`` and the
    requested ``audio_file``, so a bare filename matches a full path and vice
    versa.

    Args:
        all_boxes: A DataFrame with a ``file_path`` column, e.g. the output of
            :func:`load_raven_boxes`.
        audio_file: Path or filename of the audio file to select boxes for.

    Returns:
        A copy of the matching rows with a reset index.
    """
    target = Path(str(audio_file)).name
    file_names = all_boxes["file_path"].map(lambda p: Path(str(p)).name)
    return all_boxes[file_names == target].reset_index(drop=True)
