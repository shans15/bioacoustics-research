"""Stage-1 exploration: class x provider table, sample rates, strong/weak providers.

The owner implements this (CLAUDE.md section 9). Outputs feed the decisions written
into ``configs/data.yaml`` (providers, hidden classes, held-out provider, bandwidth).
"""

from __future__ import annotations

import pandas as pd


def class_by_provider(annotations: pd.DataFrame) -> pd.DataFrame:
    """Return a class x provider count table.

    Args:
        annotations: Normalised annotations (see :mod:`dis.data.annotations`).

    Returns:
        A pivot table of counts indexed by label, columns by provider.

    Raises:
        NotImplementedError: Always — owner implements in stage 1.
    """
    raise NotImplementedError("TODO(stage1): class x provider count table")


def sample_rate_by_provider(annotations: pd.DataFrame) -> pd.Series:
    """Return the set/min of original sample rates per provider.

    Used to pick the shared low-pass cutoff (section 10): it must be <= the lowest
    provider cutoff.

    Raises:
        NotImplementedError: Always — owner implements in stage 1.
    """
    raise NotImplementedError("TODO(stage1): sample-rate per provider")


def classify_provider_strength(annotations: pd.DataFrame) -> dict[str, str]:
    """Label each provider ``strong`` or ``weak``.

    Weakly annotated providers have unlabeled stretches that may contain calls, so
    background must never be sampled from them (section 10).

    Returns:
        Mapping provider -> ``"strong"`` | ``"weak"``.

    Raises:
        NotImplementedError: Always — owner implements in stage 1.
    """
    raise NotImplementedError("TODO(stage1): strong vs weak provider classification")
