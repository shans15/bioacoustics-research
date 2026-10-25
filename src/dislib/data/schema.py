"""Window-table schema and validation (CLAUDE.md section 6.1).

The window table (``data/processed/windows.parquet``) is the one frozen definition
of every example, its label and its split. It is created once in stage 2 and never
edited. ``validate()`` enforces the invariants in code, not by convention
(section 2.3).
"""

from __future__ import annotations

import pandas as pd

#: Column -> expected pandas dtype family. Validation checks presence and a loose
#: dtype match (object for str, bool, float, int).
COLUMNS: dict[str, str] = {
    "window_id": "str",
    "gcs_key": "str",
    "start_s": "float",
    "end_s": "float",
    "label": "str",
    "event_id": "str_or_null",
    "provider": "str",
    "deployment": "str",
    "orig_sr": "int",
    "annotation_strength": "str",
    "split": "str",
    "is_hidden": "bool",
    "is_heldout_provider": "bool",
}

VALID_SPLITS = {"train", "val", "test"}
VALID_STRENGTHS = {"strong", "weak"}
BACKGROUND_LABEL = "background"
WINDOW_LENGTH_S = 5.0


class SchemaError(ValueError):
    """Raised when the window table violates its contract."""


def _is_float(series: pd.Series) -> bool:
    return pd.api.types.is_float_dtype(series)


def _is_int(series: pd.Series) -> bool:
    return pd.api.types.is_integer_dtype(series)


def _is_bool(series: pd.Series) -> bool:
    return pd.api.types.is_bool_dtype(series)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a window table and return it unchanged.

    Asserts (CLAUDE.md section 6.1):
        * all required columns present, with sane dtypes;
        * ``window_id`` is unique;
        * no deployment appears in more than one split;
        * no ``is_hidden`` or ``is_heldout_provider`` row has ``split == "train"``;
        * background rows come only from ``strong`` providers;
        * ``split`` and ``annotation_strength`` values are from their allowed sets.

    Args:
        df: The window table.

    Returns:
        The same DataFrame, for chaining.

    Raises:
        SchemaError: If any invariant is violated.
    """
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"missing columns: {missing}")

    # dtype checks (loose)
    for col, kind in COLUMNS.items():
        s = df[col]
        if kind == "float" and not _is_float(s):
            raise SchemaError(f"column {col!r} must be float, got {s.dtype}")
        if kind == "int" and not _is_int(s):
            raise SchemaError(f"column {col!r} must be integer, got {s.dtype}")
        if kind == "bool" and not _is_bool(s):
            raise SchemaError(f"column {col!r} must be bool, got {s.dtype}")

    # unique window_id
    if df["window_id"].duplicated().any():
        dupes = df.loc[df["window_id"].duplicated(), "window_id"].unique()[:5]
        raise SchemaError(f"duplicate window_id(s), e.g. {list(dupes)}")

    # value sets
    bad_split = set(df["split"].unique()) - VALID_SPLITS
    if bad_split:
        raise SchemaError(f"invalid split values: {bad_split}")
    bad_strength = set(df["annotation_strength"].unique()) - VALID_STRENGTHS
    if bad_strength:
        raise SchemaError(f"invalid annotation_strength values: {bad_strength}")

    # no deployment crosses splits
    per_dep_splits = df.groupby("deployment")["split"].nunique()
    crossing = per_dep_splits[per_dep_splits > 1]
    if len(crossing):
        raise SchemaError(f"deployments cross splits: {list(crossing.index[:5])}")

    # hidden / held-out never in train
    leaked = df[(df["split"] == "train") & (df["is_hidden"] | df["is_heldout_provider"])]
    if len(leaked):
        raise SchemaError(
            f"{len(leaked)} hidden/held-out rows leaked into train "
            f"(e.g. window_id {leaked['window_id'].iloc[0]!r})"
        )

    # background only from strong providers
    bad_bg = df[(df["label"] == BACKGROUND_LABEL) & (df["annotation_strength"] != "strong")]
    if len(bad_bg):
        raise SchemaError(
            f"{len(bad_bg)} background rows from non-strong providers "
            f"(e.g. provider {bad_bg['provider'].iloc[0]!r})"
        )

    return df


def empty_frame() -> pd.DataFrame:
    """Return an empty DataFrame with the correct columns and dtypes."""
    dtypes = {
        "window_id": "string",
        "gcs_key": "string",
        "start_s": "float64",
        "end_s": "float64",
        "label": "string",
        "event_id": "string",
        "provider": "string",
        "deployment": "string",
        "orig_sr": "int64",
        "annotation_strength": "string",
        "split": "string",
        "is_hidden": "bool",
        "is_heldout_provider": "bool",
    }
    return pd.DataFrame({c: pd.Series(dtype=t) for c, t in dtypes.items()})
