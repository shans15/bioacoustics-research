"""Results table (CSV + markdown) and figures. Owner implements (section 9).

Output: ``outputs/results/<run>.csv`` + a markdown table appended to
``outputs/results/summary.md`` (CLAUDE.md section 8).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def write_results(
    metrics: dict[str, Any],
    run_name: str,
    results_dir: str | Path,
    summary_md: str | Path,
) -> Path:
    """Write per-run CSV and append a row to the markdown summary table.

    Raises:
        NotImplementedError: Always — owner implements.
    """
    raise NotImplementedError("TODO(eval): write results csv + append summary.md")
