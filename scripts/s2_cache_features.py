"""Stage 2: cache waveforms (32 kHz, for Perch) and spectrograms (our models).

Thin CLI. Writes sharded ``.npz`` keyed by window_id (CLAUDE.md section 6.2). Raw
audio is deleted after processing (section 2.6). Idempotent via ``--force``.
"""

from __future__ import annotations

import argparse

import pandas as pd

from dislib.audio import features, io
from dislib.config import load_config
from dislib.paths import get_paths
from dislib.utils.logging import get_logger

log = get_logger("s2_cache")


def main() -> None:
    """Extract and cache waveform + spectrogram features for every window."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="path to configs/features.yaml")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = get_paths().ensure()
    _ = pd.read_parquet(paths.windows_parquet)
    _ = (cfg, features, io)
    # Owner implements the extraction loop (stage 2).
    raise NotImplementedError("TODO(stage2): cache waveforms + spectrograms per window")


if __name__ == "__main__":
    main()
