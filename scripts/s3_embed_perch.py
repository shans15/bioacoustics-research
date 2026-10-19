"""Stage 3: embed cached 32 kHz waveforms with Perch 2.0 -> data/embeddings/perch.npz.

Thin CLI. Perch loading is a documented stub (see ``dislib.models.perch``) — follow the
current Perch / perch-hoplite README. Idempotent via ``--force``.
"""

from __future__ import annotations

import argparse

from dislib.config import load_config
from dislib.models.perch import PerchEmbedder
from dislib.paths import get_paths
from dislib.utils.logging import get_logger

log = get_logger("s3_perch")


def main() -> None:
    """Run Perch over cached waveforms and write an aligned embeddings file."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="path to configs/features.yaml")
    ap.add_argument("--checkpoint", default="perch_v2", help="Perch checkpoint id/path")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    load_config(args.config)
    paths = get_paths()
    out = paths.embeddings / "perch.npz"
    if out.exists() and not args.force:
        log.info("%s exists; use --force. Skipping.", out)
        return

    _ = PerchEmbedder  # owner loads + runs Perch (stage 3)
    raise NotImplementedError("TODO(stage3): batch cached waveforms through Perch -> perch.npz")


if __name__ == "__main__":
    main()
