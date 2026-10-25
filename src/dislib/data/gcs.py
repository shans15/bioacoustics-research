"""Anonymous Google Cloud Storage access for the public DCLDE 2027 bucket.

GCS access must be anonymous (CLAUDE.md section 3): no credentials in the repo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from google.cloud import storage


def anonymous_client() -> storage.Client:
    """Return a GCS client with no credentials (public-bucket read-only)."""
    return storage.Client.create_anonymous_client()


def list_blobs(
    bucket: str,
    prefix: str,
    suffix: str | None = None,
    client: storage.Client | None = None,
) -> Iterator[str]:
    """Yield object keys under ``prefix`` in ``bucket``.

    Args:
        bucket: Bucket name (no ``gs://``).
        prefix: Key prefix to list under.
        suffix: Optional case-insensitive suffix filter (e.g. ``.wav``).
        client: Optional client; an anonymous one is created if omitted.

    Yields:
        Object keys (blob names) as strings.
    """
    client = client or anonymous_client()
    suf = suffix.lower() if suffix else None
    for blob in client.list_blobs(bucket, prefix=prefix):
        if suf is None or blob.name.lower().endswith(suf):
            yield blob.name


def fetch(
    bucket: str,
    key: str,
    dest_dir: str | Path,
    client: storage.Client | None = None,
    force: bool = False,
) -> Path:
    """Download one object to ``dest_dir``, preserving its basename.

    Idempotent: skips the download if the local file already exists unless ``force``.

    Args:
        bucket: Bucket name.
        key: Object key to download.
        dest_dir: Local directory to download into (created if missing).
        client: Optional client; an anonymous one is created if omitted.
        force: Re-download even if the local file exists.

    Returns:
        The local path of the downloaded file.
    """
    client = client or anonymous_client()
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    local = dest_dir / Path(key).name
    if local.exists() and not force:
        return local
    bkt = client.bucket(bucket)
    bkt.blob(key).download_to_filename(str(local))
    return local
