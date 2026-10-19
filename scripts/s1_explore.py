"""Stage 1: explore annotations — class x provider table, sample rates, strengths.

Thin CLI — logic in ``dislib.data.explore`` (owner implements). Writes figures/tables
to ``outputs/figures/s1_*`` and informs the decisions written into
``configs/data.yaml`` (providers, hidden classes, held-out provider, bandwidth).
"""

from __future__ import annotations

import argparse

from dislib.config import load_config
from dislib.data import annotations, explore
from dislib.paths import get_paths
from dislib.utils.logging import get_logger

log = get_logger("s1_explore")


def main() -> None:
    """Build the class x provider table and provider summaries."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="path to configs/data.yaml")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    load_config(args.config)
    paths = get_paths()

    # Owner implements the stubs below (stage 1).
    ann = annotations.load_annotations(paths.meta / "annotations.csv")
    table = explore.class_by_provider(ann)
    log.info("class x provider table:\n%s", table)


if __name__ == "__main__":
    main()
