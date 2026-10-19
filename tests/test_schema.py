"""Window-table schema contract (CLAUDE.md section 6.1).

schema.validate is implemented plumbing, so these tests should PASS now.
"""

from __future__ import annotations

import pytest

from dislib.data import schema

pytestmark = pytest.mark.stage2


def test_valid_table_passes(synthetic_windows):
    """A known-good table validates and is returned unchanged."""
    out = schema.validate(synthetic_windows)
    assert out is synthetic_windows


def test_duplicate_window_id_rejected(synthetic_windows):
    """Duplicate window_id must raise."""
    df = synthetic_windows.copy()
    df.loc[df.index[-1], "window_id"] = df.loc[df.index[0], "window_id"]
    with pytest.raises(schema.SchemaError, match="duplicate window_id"):
        schema.validate(df)


def test_deployment_cannot_cross_splits(synthetic_windows):
    """A deployment appearing in two splits must raise."""
    df = synthetic_windows.copy()
    # depA1 is in train; move one of its rows to val.
    df.loc[df["window_id"] == "w2", "split"] = "val"
    with pytest.raises(schema.SchemaError, match="cross splits"):
        schema.validate(df)


def test_hidden_in_train_rejected(synthetic_windows):
    """A hidden-class row in train must raise."""
    df = synthetic_windows.copy()
    df.loc[df["window_id"] == "w0", "is_hidden"] = True  # w0 is train
    with pytest.raises(schema.SchemaError, match="leaked into train"):
        schema.validate(df)


def test_heldout_provider_in_train_rejected(synthetic_windows):
    """A held-out-provider row in train must raise."""
    df = synthetic_windows.copy()
    df.loc[df["window_id"] == "w1", "is_heldout_provider"] = True  # w1 is train
    with pytest.raises(schema.SchemaError, match="leaked into train"):
        schema.validate(df)


def test_background_from_weak_provider_rejected(synthetic_windows):
    """Background sampled from a non-strong provider must raise."""
    df = synthetic_windows.copy()
    df.loc[df["window_id"] == "w2", "annotation_strength"] = "weak"
    with pytest.raises(schema.SchemaError, match="background rows from non-strong"):
        schema.validate(df)


def test_missing_column_rejected(synthetic_windows):
    """A missing required column must raise."""
    df = synthetic_windows.drop(columns=["provider"])
    with pytest.raises(schema.SchemaError, match="missing columns"):
        schema.validate(df)
