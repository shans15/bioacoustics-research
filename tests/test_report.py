"""Tests for dislib.eval.report.write_results.

Stubs, so EXPECTED TO FAIL until implemented. Run with ``pytest -m stage3``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dislib.eval.report import write_results

pytestmark = pytest.mark.stage3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SAMPLE_METRICS = {
    "novelty_auroc_near": 0.87654,
    "novelty_auroc_far": 0.92345,
    "fpr_at_95tpr": 0.12345,
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_write_results_creates_csv_file(tmp_path):
    """write_results creates a CSV file at results_dir/run_name.csv."""
    summary = tmp_path / "summary.md"
    write_results(SAMPLE_METRICS, "run_a", tmp_path, summary)
    assert (tmp_path / "run_a.csv").exists()


def test_write_results_returns_csv_path(tmp_path):
    """write_results returns the Path of the written CSV."""
    summary = tmp_path / "summary.md"
    csv_path = write_results(SAMPLE_METRICS, "run_b", tmp_path, summary)
    assert isinstance(csv_path, Path)
    assert csv_path == tmp_path / "run_b.csv"


def test_write_results_csv_contains_metric_values(tmp_path):
    """Reading the CSV back yields the same metric values."""
    summary = tmp_path / "summary.md"
    write_results(SAMPLE_METRICS, "run_c", tmp_path, summary)
    df = pd.read_csv(tmp_path / "run_c.csv")
    assert len(df) == 1
    for key, val in SAMPLE_METRICS.items():
        assert key in df.columns
        assert math.isclose(df[key].iloc[0], val, rel_tol=1e-6)


def test_write_results_creates_results_dir_if_missing(tmp_path):
    """results_dir is created when it does not yet exist."""
    new_dir = tmp_path / "nested" / "results"
    summary = tmp_path / "summary.md"
    assert not new_dir.exists()
    write_results(SAMPLE_METRICS, "run_d", new_dir, summary)
    assert new_dir.exists()
    assert (new_dir / "run_d.csv").exists()


def test_write_results_appends_markdown_row_to_summary(tmp_path):
    """After write_results the summary markdown contains the run_name."""
    summary = tmp_path / "summary.md"
    write_results(SAMPLE_METRICS, "run_e", tmp_path, summary)
    content = summary.read_text()
    assert "run_e" in content


def test_write_results_creates_markdown_header_on_first_call(tmp_path):
    """First call to write_results creates a header row in summary.md."""
    summary = tmp_path / "summary.md"
    assert not summary.exists()
    write_results(SAMPLE_METRICS, "run_f", tmp_path, summary)
    lines = [l for l in summary.read_text().splitlines() if l.strip()]
    # Expect at least: header row, separator row, data row
    assert len(lines) >= 3
    # Header must contain 'run' and each metric name
    assert "run" in lines[0]
    for key in SAMPLE_METRICS:
        assert key in lines[0]
    # Separator row: all cells are '---'
    assert all(cell.strip() in ("", "---") for cell in lines[1].split("|"))


def test_write_results_nan_values_shown_as_dash(tmp_path):
    """Float NaN values are rendered as the em-dash character in markdown."""
    metrics_with_nan = {"auroc": float("nan"), "fpr": 0.1}
    summary = tmp_path / "summary.md"
    write_results(metrics_with_nan, "run_g", tmp_path, summary)
    content = summary.read_text()
    assert "—" in content  # em dash U+2014


def test_write_results_second_call_appends_row_not_header(tmp_path):
    """Calling write_results twice produces exactly one header in summary.md."""
    summary = tmp_path / "summary.md"
    write_results(SAMPLE_METRICS, "run_h1", tmp_path, summary)
    write_results(SAMPLE_METRICS, "run_h2", tmp_path, summary)
    content = summary.read_text()
    lines = content.splitlines()
    # A separator line contains only pipes and dashes
    separator_lines = [
        l for l in lines
        if l.strip().startswith("|") and all(
            cell.strip() in ("", "---") for cell in l.split("|")
        )
    ]
    assert len(separator_lines) == 1, (
        f"Expected exactly 1 separator line, got {len(separator_lines)}"
    )
    # Both run names present
    assert "run_h1" in content
    assert "run_h2" in content
    # Exactly 4 non-empty lines: header, separator, data row 1, data row 2
    non_empty = [l for l in lines if l.strip()]
    assert len(non_empty) == 4, f"Expected 4 lines, got {len(non_empty)}: {non_empty}"


def test_write_results_numpy_nan_shown_as_dash(tmp_path):
    """np.float64 NaN is also rendered as the em-dash, not the string 'nan'."""
    metrics_with_np_nan = {"auroc": np.float64("nan"), "fpr": np.float64(0.1)}
    summary = tmp_path / "summary.md"
    write_results(metrics_with_np_nan, "run_i", tmp_path, summary)
    content = summary.read_text()
    assert "—" in content, "em-dash not found in markdown"
    assert "nan" not in content, "'nan' literal leaked into markdown"


def test_write_results_dict_metric_flattened_in_csv(tmp_path):
    """Dict-valued metrics are flattened to separate columns in the CSV."""
    metrics = {
        "novelty_auroc_near": 0.85,
        "cluster_purity": {"KW_OKW": 0.72, "UndBio": 0.61},
    }
    summary = tmp_path / "summary.md"
    write_results(metrics, "run_j", tmp_path, summary)
    df = pd.read_csv(tmp_path / "run_j.csv")
    assert "cluster_purity_KW_OKW" in df.columns
    assert "cluster_purity_UndBio" in df.columns
    assert math.isclose(df["cluster_purity_KW_OKW"].iloc[0], 0.72, rel_tol=1e-6)
    assert math.isclose(df["cluster_purity_UndBio"].iloc[0], 0.61, rel_tol=1e-6)
    # Original dict key must NOT appear as a raw column
    assert "cluster_purity" not in df.columns


def test_write_results_dict_metric_flattened_in_markdown(tmp_path):
    """Dict-valued metrics produce one column per sub-key in the markdown header."""
    metrics = {
        "novelty_auroc_near": 0.85,
        "cluster_purity": {"KW_OKW": 0.72, "UndBio": 0.61},
    }
    summary = tmp_path / "summary.md"
    write_results(metrics, "run_k", tmp_path, summary)
    content = summary.read_text()
    assert "cluster_purity_KW_OKW" in content
    assert "cluster_purity_UndBio" in content
    # Dict repr must NOT appear verbatim
    assert "{'KW_OKW'" not in content


def test_write_results_array_metric_raises(tmp_path):
    """An array-valued metric (discovery_curve) raises TypeError — not silently stringified."""
    import numpy as np
    metrics = {"novelty_auroc_near": 0.85, "discovery_curve": np.linspace(0, 1, 50)}
    summary = tmp_path / "summary.md"
    with pytest.raises(TypeError):
        write_results(metrics, "run_l", tmp_path, summary)
