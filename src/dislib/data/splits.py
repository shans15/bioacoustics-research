"""Assign train/val/test splits, grouped by deployment; flag hidden / held-out rows.

Stage 2 logic. The owner implements this (CLAUDE.md section 9).

Invariants (enforced later by :func:`dis.data.schema.validate`):
    * splits are grouped by deployment — neighbouring windows are near-duplicates, so
      a deployment must never cross splits (section 2.4);
    * hidden-class and held-out-provider rows are flagged and never placed in train
      (section 2.3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def assign_splits(
    windows: pd.DataFrame,
    hidden_classes: list[str],
    heldout_provider: str,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 0,
) -> pd.DataFrame:
    """Add ``split``, ``is_hidden`` and ``is_heldout_provider`` columns.

    Splitting is grouped by ``deployment``: every window of a deployment lands in the
    same split. Hidden-class and held-out-provider rows are flagged and forced out of
    the train split.

    Args:
        windows: Window rows (event + background), without split/flag columns.
        hidden_classes: Labels never used for training.
        heldout_provider: Provider never seen in training.
        val_frac: Fraction of deployments for validation.
        test_frac: Fraction of deployments for test.
        seed: RNG seed for deployment assignment.

    Returns:
        The window table with ``split``, ``is_hidden``, ``is_heldout_provider`` set.
    """
    out = windows.copy()

    # 1. Row-level flags. Hidden is label-based; held-out is provider-based.
    out["is_hidden"] = out["label"].isin(hidden_classes)
    out["is_heldout_provider"] = out["provider"] == heldout_provider

    # 2. A deployment never crosses splits (its windows are near-duplicates), so any
    #    deployment containing a hidden row OR belonging to the held-out provider must
    #    leave train entirely. These go to test (where novelty / held-out eval runs).
    forced_out = set(
        out.loc[out["is_hidden"] | out["is_heldout_provider"], "deployment"]
    )

    # 3. Split the remaining ("trainable") deployments by fraction, grouped and seeded.
    trainable = sorted(set(out["deployment"]) - forced_out)
    rng = np.random.default_rng(seed)
    rng.shuffle(trainable)

    n = len(trainable)
    n_test = int(round(test_frac * n))
    n_val = int(round(val_frac * n))
    test_deps = set(trainable[:n_test]) | forced_out
    val_deps = set(trainable[n_test : n_test + n_val])
    # everything not test/val is train
    split_of = {dep: "train" for dep in trainable[n_test + n_val :]}
    split_of.update({dep: "val" for dep in val_deps})
    split_of.update({dep: "test" for dep in test_deps})

    out["split"] = out["deployment"].map(split_of)
    return out
