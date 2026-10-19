"""Embed any trained checkpoint -> an aligned embeddings file.

Thin CLI. For bio/site checkpoints, writes two files: ``<name>_bio.npz`` and
``<name>_site.npz`` (CLAUDE.md section 6.3).
"""

from __future__ import annotations

import argparse

from dislib.paths import get_paths
from dislib.utils.logging import get_logger

log = get_logger("embed")


def main() -> None:
    """Load a checkpoint and write embeddings aligned to the window table."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, help="path to a trained checkpoint")
    ap.add_argument("--name", required=True, help="output embeddings name (no extension)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    paths = get_paths()
    _ = (paths, args)
    # Owner implements loading + forward pass + aligned write (per model type).
    raise NotImplementedError("TODO(stage4+): checkpoint -> embeddings (bio/site writes two files)")


if __name__ == "__main__":
    main()
