"""The one evaluation entry point (CLAUDE.md section 2.2, section 8).

``evaluate()`` takes any embeddings file whose rows align with the window table and
returns the full metrics table. Every encoder (Perch, SimCLR, bio/site) goes through
this exact code. Owner implements (section 9).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def evaluate(
    embeddings_path: str | Path,
    windows_path: str | Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute the full metrics table for one embeddings file.

    Steps (owner implements): read embeddings; assert alignment against the window
    table (``eval.embeddings.check_alignment``); apply optional per-deployment mean
    subtraction (baselines); then compute every metric in ``cfg['metrics']``:
    novelty AUROC near/far, FPR@95TPR, cluster purity, held-out-provider F1, provider
    leakage, species-from-site, discovery curve (CLAUDE.md section 8).

    Args:
        embeddings_path: Path to a ``data/embeddings/<name>.npz`` file.
        windows_path: Path to the frozen ``windows.parquet``.
        cfg: The resolved ``eval.yaml`` config.

    Returns:
        A metrics dict suitable for :func:`dis.eval.report.write_results`.

    Raises:
        NotImplementedError: Always — owner implements.
    """
    raise NotImplementedError("TODO(eval): full evaluation entry point")
