"""Stage 2: select audio files per the plan and download them (transiently).

Thin CLI. Raw audio is transient (CLAUDE.md section 2.6): download -> process ->
delete. Idempotent via ``--force``.
"""

from __future__ import annotations

import argparse

from dislib.config import load_config
from dislib.data import gcs
from dislib.paths import get_paths
from dislib.utils.logging import get_logger

log = get_logger("s2_select")


def main() -> None:
    """Select and download the audio objects needed for windowing."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="path to configs/data.yaml")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = get_paths().ensure()
    _ = (cfg, paths, gcs)
    # Owner implements selection logic (which files per provider) in stage 2.
    raise NotImplementedError("TODO(stage2): select audio objects to download per the plan")


if __name__ == "__main__":
    main()
