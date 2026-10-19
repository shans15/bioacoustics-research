"""Stage 1: fetch the collated annotation CSV(s) from the public GCS bucket.

Thin CLI — all logic lives in ``src/dislib``. Idempotent: skips existing outputs
unless ``--force``.
"""

from __future__ import annotations

import argparse

from dislib.config import load_config
from dislib.data import gcs
from dislib.paths import get_paths
from dislib.utils.logging import get_logger

log = get_logger("s1_fetch")


def main() -> None:
    """Download annotation CSVs listed under the configured bucket/prefix."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="path to configs/data.yaml")
    ap.add_argument("--force", action="store_true", help="re-download existing files")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = get_paths().ensure()
    bucket = cfg["gcs"]["bucket"]
    prefix = cfg["gcs"]["prefix"]

    log.info("listing annotation CSVs under gs://%s/%s", bucket, prefix)
    client = gcs.anonymous_client()
    for key in gcs.list_blobs(bucket, prefix, suffix=".csv", client=client):
        local = gcs.fetch(bucket, key, paths.meta, client=client, force=args.force)
        log.info("fetched %s -> %s", key, local)


if __name__ == "__main__":
    main()
