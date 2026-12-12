"""Benchmark reporting: results table, CSV/markdown dumps, and figures."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Default output locations (CLAUDE.md section 14: outputs/cv/).
_RESULTS_CSV = Path("outputs/cv/results.csv")
_SUMMARY_MD = Path("outputs/cv/summary.md")

# Preferred column order when present; any extra metrics are appended after.
_PREFERRED_COLS = [
    "mAP_50",
    "mAP_75",
    "mAP",
    "precision",
    "recall",
    "f1",
    "mean_ms",
    "p50_ms",
    "p95_ms",
    "real_time_factor",
]


def _to_markdown(df: pd.DataFrame, floatfmt: int = 4) -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table.

    Implemented without the optional ``tabulate`` dependency so the benchmark
    has no extra install requirements.

    Args:
        df: Table to render (its index becomes the first column).
        floatfmt: Number of decimals for float cells.

    Returns:
        The markdown table as a string.
    """
    index_name = df.index.name or "index"
    headers = [index_name, *[str(c) for c in df.columns]]

    def _fmt(v) -> str:
        if isinstance(v, float):
            return f"{v:.{floatfmt}f}"
        return str(v)

    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for idx, row in df.iterrows():
        cells = [str(idx), *[_fmt(v) for v in row.tolist()]]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def make_results_table(
    results: dict[str, dict],
    results_csv: str | Path = _RESULTS_CSV,
    summary_md: str | Path = _SUMMARY_MD,
) -> pd.DataFrame:
    """Build the benchmark results table and persist it.

    Writes the table to ``results_csv`` and appends a timestamped markdown
    version to ``summary_md`` (creating ``outputs/cv/`` if needed).

    Args:
        results: Mapping ``model_name -> metrics dict``. Metric keys may vary
            between models; the union of keys becomes the columns.
        results_csv: Destination CSV path.
        summary_md: Markdown file the table is appended to.

    Returns:
        DataFrame indexed by model name with one column per metric.
    """
    df = pd.DataFrame.from_dict(results, orient="index")
    df.index.name = "model"

    # Order columns: preferred first (those present), then any extras.
    ordered = [c for c in _PREFERRED_COLS if c in df.columns]
    extras = [c for c in df.columns if c not in ordered]
    df = df[ordered + extras]

    # Sort models by mAP_50 (descending) when available for a readable table.
    if "mAP_50" in df.columns:
        df = df.sort_values("mAP_50", ascending=False)

    results_csv = Path(results_csv)
    summary_md = Path(summary_md)
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_md.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(results_csv)

    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    md = _to_markdown(df.round(4))
    with summary_md.open("a", encoding="utf-8") as fh:
        fh.write(f"\n## Benchmark run — {stamp}\n\n{md}\n")

    return df


def plot_latency_vs_map(df: pd.DataFrame, out_path: str | Path) -> None:
    """Scatter model latency (x) against mAP@0.5 (y), labelled per model.

    Args:
        df: Results table from :func:`make_results_table`. Must contain
            ``mean_ms`` and ``mAP_50`` columns; the model name is the index.
        out_path: Destination image path (parent dirs are created).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if "mean_ms" not in df.columns or "mAP_50" not in df.columns:
        raise ValueError("df must contain 'mean_ms' and 'mAP_50' columns")

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, row in df.iterrows():
        ax.scatter(row["mean_ms"], row["mAP_50"], s=80)
        ax.annotate(
            str(name),
            (row["mean_ms"], row["mAP_50"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=9,
        )
    ax.set_xlabel("Latency (ms / image)")
    ax.set_ylabel("mAP@0.5")
    ax.set_title("Accuracy vs. latency")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
