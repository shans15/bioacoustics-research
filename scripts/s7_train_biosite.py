"""Stage 7: train the disentangled two-head encoder (h_bio / h_site).

Thin CLI. Writes ``_bio`` / ``_site`` embeddings. Gate: all leakage checks pass; full
comparison table.
"""

from __future__ import annotations

import argparse

from dislib.config import load_config
from dislib.train import loop
from dislib.utils.logging import get_logger
from dislib.utils.run_dir import create_run_dir
from dislib.utils.seed import seed_everything

log = get_logger("s7_biosite")


def main() -> None:
    """Train the bio/site model with its two positive-pair objectives."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="path to configs/train/biosite.yaml")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 0))
    run_dir = create_run_dir("biosite", cfg)
    log.info("run dir: %s", run_dir)

    _ = loop  # owner wires PairDataset(bio) + PairDataset(site) + two losses (stage 7)
    raise NotImplementedError(
        "TODO(stage7): wire BioSiteModel + bio/site pair datasets + combined loss"
    )


if __name__ == "__main__":
    main()
