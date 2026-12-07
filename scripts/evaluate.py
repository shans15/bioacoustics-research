"""Evaluate any embeddings file -> metrics table (the one eval entry point).

Thin CLI around ``dislib.eval.run_eval.evaluate``. Every encoder goes through this.
"""

from __future__ import annotations

import argparse

from dislib.config import load_config
from dislib.eval import run_eval
from dislib.eval.report import write_results
from dislib.paths import get_paths
from dislib.utils.logging import get_logger

log = get_logger("evaluate")


def main() -> None:
    """Run the full evaluation on one embeddings file and write results."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="path to configs/eval.yaml")
    ap.add_argument("--embeddings", required=True, help="path to data/embeddings/<name>.npz")
    ap.add_argument("--name", default=None, help="run name for the results row")
    ap.add_argument("--site-correction", action="store_true",
                    help="apply per-deployment mean subtraction (Perch baseline only)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.site_correction:
        cfg.setdefault("site_correction", {})["per_deployment_mean_subtraction"] = True
    paths = get_paths()
    name = args.name or args.embeddings.rsplit("/", 1)[-1].removesuffix(".npz")

    metrics = run_eval.evaluate(args.embeddings, paths.windows_parquet, cfg)
    write_results(metrics, name, cfg["report"]["results_dir"], cfg["report"]["summary_md"])
    log.info("wrote results for %s", name)


if __name__ == "__main__":
    main()
