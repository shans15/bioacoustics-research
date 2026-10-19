"""Split-assignment contract (CLAUDE.md sections 2.3, 2.4).

``splits.assign_splits`` is a stub, so these are EXPECTED TO FAIL until implemented.
Run with ``pytest -m stage2``.
"""

from __future__ import annotations

import pytest

from dislib.data import splits

pytestmark = pytest.mark.stage2

HIDDEN = ["offshore_killer_whale", "unknown_biological"]
HELDOUT = "pHELD"


def test_no_deployment_crosses_splits(synthetic_windows):
    """Every deployment lands in exactly one split."""
    df = synthetic_windows.drop(columns=["split", "is_hidden", "is_heldout_provider"])
    out = splits.assign_splits(df, HIDDEN, HELDOUT)
    per_dep = out.groupby("deployment")["split"].nunique()
    assert (per_dep == 1).all()


def test_hidden_and_heldout_never_in_train(synthetic_windows):
    """Hidden-class and held-out-provider rows are flagged and never in train."""
    df = synthetic_windows.drop(columns=["split", "is_hidden", "is_heldout_provider"])
    out = splits.assign_splits(df, HIDDEN, HELDOUT)
    train = out[out["split"] == "train"]
    assert not train["is_hidden"].any()
    assert not train["is_heldout_provider"].any()
    assert out.loc[out["label"].isin(HIDDEN), "is_hidden"].all()
    assert out.loc[out["provider"] == HELDOUT, "is_heldout_provider"].all()
