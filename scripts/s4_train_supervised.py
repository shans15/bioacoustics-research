"""Stage 4: train the supervised sanity-check encoder.

Thin CLI. Writes a run dir (resolved config + git hash) and a checkpoint. Gate: sane
macro-F1 (pipeline sanity check).
"""

from __future__ import annotations

import argparse

from dislib.config import load_config
from dislib.train import loop
from dislib.utils.logging import get_logger
from dislib.utils.run_dir import create_run_dir
from dislib.utils.seed import seed_everything

log = get_logger("s4_supervised")


def main() -> None:
    """Train a supervised encoder from spectrograms."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="path to configs/train/supervised.yaml")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 0))
    run_dir = create_run_dir("supervised", cfg)
    log.info("run dir: %s", run_dir)

    _ = loop  # owner wires datasets/model/loss into the train loop (stage 4)
    raise NotImplementedError("TODO(stage4): wire SupervisedDataset + encoder + train loop")


if __name__ == "__main__":
    main()
