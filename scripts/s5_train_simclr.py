"""Stage 5: train the plain single-embedding SimCLR baseline.

Thin CLI. Gate: kNN monitor rises; leakage measured.
"""

from __future__ import annotations

import argparse

from dislib.config import load_config
from dislib.train import loop
from dislib.utils.logging import get_logger
from dislib.utils.run_dir import create_run_dir
from dislib.utils.seed import seed_everything

log = get_logger("s5_simclr")


def main() -> None:
    """Train a SimCLR encoder with NT-Xent over augmented spectrogram pairs."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="path to configs/train/simclr.yaml")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 0))
    run_dir = create_run_dir("simclr", cfg)
    log.info("run dir: %s", run_dir)

    _ = loop  # owner wires PairDataset(mode="simclr") + NT-Xent (stage 5)
    raise NotImplementedError("TODO(stage5): wire PairDataset(simclr) + NT-Xent + train loop")


if __name__ == "__main__":
    main()
