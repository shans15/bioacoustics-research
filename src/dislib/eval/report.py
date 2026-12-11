"""Results table (CSV + markdown) and figures.

Output: ``outputs/results/<run>.csv`` + a markdown table appended to
``outputs/results/summary.md`` (CLAUDE.md section 8).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _flatten_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Flatten dict-valued metrics into separate columns; reject array values.

    Rules:
    - Scalar numerics and strings pass through unchanged.
    - ``dict`` values are expanded: ``{"cluster_purity": {"A": 0.7}}`` becomes
      ``{"cluster_purity_A": 0.7}``.
    - ``np.ndarray`` and other sequence values raise ``TypeError`` — they should
      be stored as separate artefacts, not embedded in the summary table.

    Args:
        metrics: Raw metrics mapping from ``run_eval.py``.

    Returns:
        Flat mapping with only scalar values.

    Raises:
        TypeError: If any value is an array-like (non-dict, non-scalar).
    """
    flat: dict[str, Any] = {}
    for key, val in metrics.items():
        if isinstance(val, dict):
            for sub_key, sub_val in val.items():
                flat[f"{key}_{sub_key}"] = sub_val
        elif isinstance(val, tuple):
            # Expand 2-tuples like AUROC CI bounds: (lo, hi) → key_lo, key_hi
            for suffix, sub_val in zip(("lo", "hi"), val):
                flat[f"{key}_{suffix}"] = sub_val
        elif isinstance(val, np.ndarray) or (
            hasattr(val, "__len__") and not isinstance(val, str)
        ):
            raise TypeError(
                f"Metric '{key}' is array-like ({type(val).__name__}). "
                "Store it as a separate .npy/.json artefact and pass a scalar "
                "summary (e.g. AUC) to write_results instead."
            )
        else:
            flat[key] = val
    return flat


def write_results(
    metrics: dict[str, Any],
    run_name: str,
    results_dir: str | Path,
    summary_md: str | Path,
) -> Path:
    """Write per-run CSV and append a row to the markdown summary table.

    Dict-valued metrics (e.g. ``cluster_purity``) are flattened to one column
    per sub-key (``cluster_purity_KW_OKW``, ``cluster_purity_UndBio``).
    Array-valued metrics raise ``TypeError`` — store those separately.

    Args:
        metrics: Mapping of metric name -> value. Scalar floats (including NaN
            and ``np.floating``), ints, strings, and ``dict[str, scalar]`` are
            accepted. ``np.ndarray`` and other sequences are rejected.
        run_name: Identifier for this run; becomes the CSV filename stem.
        results_dir: Directory in which to write ``{run_name}.csv``.  Created
            if it does not exist.
        summary_md: Path to the shared markdown summary file.  If the file
            does not exist or is empty a header row is written first; otherwise
            only a data row is appended.

    Returns:
        Path to the written CSV file.

    Raises:
        TypeError: If any metric value is array-like.
    """
    results_dir = Path(results_dir)
    summary_md = Path(summary_md)

    flat = _flatten_metrics(metrics)

    # ------------------------------------------------------------------
    # 1. Write CSV (one row, columns = flattened metric names)
    # ------------------------------------------------------------------
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"{run_name}.csv"
    df = pd.DataFrame([flat])
    df.to_csv(csv_path, index=False)

    # ------------------------------------------------------------------
    # 2. Append markdown row (with optional header)
    # ------------------------------------------------------------------
    flat_keys = list(flat.keys())

    def _fmt(val: Any) -> str:
        """Format a single scalar metric value for a markdown table cell."""
        try:
            if math.isnan(val):
                return "—"  # em dash U+2014
        except (TypeError, ValueError):
            pass
        if isinstance(val, (float, np.floating)):
            return f"{val:.4f}"
        return str(val)

    data_row = "| " + run_name + " | " + " | ".join(_fmt(flat[k]) for k in flat_keys) + " |"

    existing_content = summary_md.read_text() if summary_md.exists() else ""
    needs_header = not existing_content.strip()

    with summary_md.open("a") as fh:
        if needs_header:
            header = "| run | " + " | ".join(flat_keys) + " |"
            separator = "|---|" + "|".join("---" for _ in flat_keys) + "|"
            fh.write(header + "\n")
            fh.write(separator + "\n")
        fh.write(data_row + "\n")

    return csv_path
