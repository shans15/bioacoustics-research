"""Stage 2: download audio files referenced in windows.parquet (corrected GCS paths)."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("s2_download")

BUCKET = "noaa-passive-bioacoustic"
GCS_PREFIX = "dclde/2027/dclde_2027_killer_whales/"

# Provider column value -> bucket subfolder (from data.yaml)
PROVIDER_FOLDER = {
    "DFO_CRP": "dfo_crp",
    "DFO_WDLP": "dfo_wdlp",
    "JASCO_VFPA": "vfpa",
    "JASCO_VFPA_ONC": "vfpa",
    "ONC": "onc",
    "OrcaSound": "orcasound",
    "SIMRES": "simres",
    "SIO": "scripps",
    "SMRUConsulting": "smru",
    "UAF_NGOS": "uaf",
}


def build_gcs_index(client, providers: list[str]) -> dict[str, str]:
    """List audio files per provider; return {basename -> full_gcs_key}."""
    from dislib.data.gcs import list_blobs
    index: dict[str, str] = {}
    for prov in providers:
        folder = PROVIDER_FOLDER.get(prov)
        if not folder:
            log.warning("No folder mapping for provider %s, skipping", prov)
            continue
        prefix = GCS_PREFIX + folder + "/"
        log.info("Indexing %s (gs://%s/%s)", prov, BUCKET, prefix)
        for key in list_blobs(BUCKET, prefix, client=client):
            if key.lower().endswith((".flac", ".wav")):
                basename = key.rsplit("/", 1)[-1]
                index[basename] = key
        log.info("  -> %d audio files indexed for %s", sum(1 for k in index), prov)
    log.info("Total indexed: %d unique audio files", len(index))
    return index


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    from dislib.data.gcs import anonymous_client
    client = anonymous_client()

    df = pd.read_parquet(args.windows)
    providers = df["provider"].unique().tolist()
    log.info("Building GCS path index for %d providers...", len(providers))
    index = build_gcs_index(client, providers)

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    # Unique soundfile basenames needed
    needed = df["gcs_key"].apply(lambda k: k.rsplit("/", 1)[-1]).unique()
    log.info("Need %d unique audio files", len(needed))

    missing = [b for b in needed if b not in index]
    if missing:
        log.warning("%d files not found in bucket index:", len(missing))
        for m in missing[:10]:
            log.warning("  NOT FOUND: %s", m)

    bucket = client.bucket(BUCKET)
    downloaded = skipped = errors = 0
    for basename in needed:
        if basename not in index:
            errors += 1
            continue
        gcs_key = index[basename]
        local = dest / basename
        if local.exists() and not args.force:
            skipped += 1
            continue
        try:
            bucket.blob(gcs_key).download_to_filename(str(local))
            downloaded += 1
            if downloaded % 100 == 0:
                log.info("Downloaded %d / %d files", downloaded, len(needed) - len(missing))
        except Exception as e:
            log.error("Failed %s: %s", basename, e)
            errors += 1

    log.info("Done: %d downloaded, %d skipped, %d errors", downloaded, skipped, errors)
    if errors > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
