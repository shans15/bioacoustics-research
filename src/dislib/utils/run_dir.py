"""Create per-run output directories with resolved config + git commit hash.

Every training/eval run writes its resolved config and the current git commit next
to its outputs (CLAUDE.md section 2.7), under ``outputs/runs/<timestamp>_<name>/``.
"""

from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from dislib.config import dump_resolved

DEFAULT_RUNS_ROOT = Path("outputs/runs")


def git_commit_hash(default: str = "unknown") -> str:
    """Return the current git commit hash, or ``default`` if not a git repo."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return default


def create_run_dir(
    name: str,
    cfg: dict[str, Any],
    runs_root: str | Path = DEFAULT_RUNS_ROOT,
    timestamp: str | None = None,
) -> Path:
    """Create ``<runs_root>/<timestamp>_<name>/`` and record config + git hash.

    Args:
        name: Short run name (e.g. ``simclr``).
        cfg: The resolved config to dump into the run dir.
        runs_root: Parent directory for run dirs.
        timestamp: Override timestamp (``YYYYmmdd_HHMMSS``); defaults to now. Passed
            explicitly for reproducible tests.

    Returns:
        The created run directory path.
    """
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(runs_root) / f"{timestamp}_{name}"
    run_dir.mkdir(parents=True, exist_ok=True)

    dump_resolved(cfg, run_dir / "config.resolved.yaml")
    (run_dir / "git_commit.txt").write_text(git_commit_hash() + "\n", encoding="utf-8")
    return run_dir
