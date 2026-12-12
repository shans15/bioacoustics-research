"""Stage 3: embed 32 kHz waveforms with Perch 2.0 -> data/embeddings/perch.npz.

Two loader modes (choose with --mode):

  local   Read from local NPZ shard cache (data/features/waveforms/).
          Best for local/Colab runs where waveforms are already cached.
          Optimized: shard-sorted iteration + 1-shard prefetch thread.

  gcs     Stream raw audio from NOAA GCS (gs://noaa-passive-bioacoustic/).
          Best for GCP VMs: skips the 45 GB waveform upload entirely.
          Only windows.parquet (~50 MB) needs to be on the VM.
          Uses N parallel download threads to keep the GPU fed.

Usage on a GCP A100 Spot VM:
    python scripts/s3_embed_perch.py \\
        --config configs/features.yaml \\
        --mode gcs \\
        --batch-size 512 \\
        --gcs-workers 16

Idempotent: skips if output exists unless --force is passed.
Site-correction is applied at eval time via evaluate.py --site-correction.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from dislib.config import load_config
from dislib.eval.embeddings import write_embeddings
from dislib.paths import get_paths
from dislib.utils.logging import get_logger
from dislib.utils.seed import seed_everything

log = get_logger("s3_perch")

_NOAA_BUCKET = "noaa-passive-bioacoustic"
_TARGET_SR = 32_000
_WINDOW_SAMPLES = 160_000  # 5 s × 32 kHz


# ---------------------------------------------------------------------------
# Mode A: local NPZ shards (shard-sorted + prefetch)
# ---------------------------------------------------------------------------

class _ShardIndex:
    """Maps window_id to (shard_path, row_in_shard) with no data loaded."""

    def __init__(self, shard_dir: Path) -> None:
        self._wid_to_path: dict[str, Path] = {}
        self._wid_to_idx: dict[str, int] = {}
        for shard in sorted(shard_dir.glob("*.npz")):
            with np.load(shard, allow_pickle=False) as f:
                for i, wid in enumerate(f["window_id"]):
                    self._wid_to_path[str(wid)] = shard
                    self._wid_to_idx[str(wid)] = i
        log.info("ShardIndex: %d windows across %d shards",
                 len(self._wid_to_path),
                 len({p for p in self._wid_to_path.values()}))

    @property
    def window_ids(self) -> set[str]:
        return set(self._wid_to_path)

    def shard_for(self, wid: str) -> Path:
        return self._wid_to_path[wid]

    def row_in_shard(self, wid: str) -> int:
        return self._wid_to_idx[wid]


def _load_shard(path: Path) -> tuple[Path, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return path, f["waveform"].astype(np.float32)


def _embed_local(
    df: pd.DataFrame,
    embedder: "PerchEmbedder",  # noqa: F821
    bs: int,
    wav_dir: Path,
) -> tuple[list[str], list[np.ndarray]]:
    """Embed from local NPZ waveform shards (shard order + 1-shard prefetch).

    Returns:
        (window_ids, embedding_rows) for successfully embedded windows only.
        Absent windows are silently skipped — the caller logs the count.
    """
    index = _ShardIndex(wav_dir)
    present = index.window_ids
    df = df[df["window_id"].isin(present)].copy().reset_index(drop=True)
    if len(df) == 0:
        raise RuntimeError("No waveform shards found in %s" % wav_dir)

    window_ids: list[str] = df["window_id"].tolist()
    # Map filtered row index → window_id so we can collect by (wid, emb) pairs
    orig_row_to_wid: dict[int, str] = {i: wid for i, wid in enumerate(window_ids)}

    out_wids: list[str] = []
    out_embs: list[np.ndarray] = []

    # Build shard -> [(orig_row, shard_row)] groups
    shard_groups: dict[Path, list[tuple[int, int]]] = {}
    for orig_row, wid in enumerate(window_ids):
        shard = index.shard_for(wid)
        shard_groups.setdefault(shard, []).append((orig_row, index.row_in_shard(wid)))
    shard_list = sorted(shard_groups.keys())
    log.info("local mode: %d shards, batch_size=%d", len(shard_list), bs)

    done = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        next_fut: Future | None = None
        for s_idx, sp in enumerate(shard_list):
            # Resolve current shard
            if next_fut is not None:
                _, arr = next_fut.result()
                next_fut = None
            else:
                _, arr = _load_shard(sp)
            # Kick off next-shard prefetch
            if s_idx + 1 < len(shard_list):
                next_fut = pool.submit(_load_shard, shard_list[s_idx + 1])

            pairs = shard_groups[sp]
            for b in range(0, len(pairs), bs):
                chunk = pairs[b : b + bs]
                orig_rows = [p[0] for p in chunk]
                shard_rows = [p[1] for p in chunk]
                embs = embedder.embed(arr[shard_rows])
                for local_i, orig_row in enumerate(orig_rows):
                    out_wids.append(orig_row_to_wid[orig_row])
                    out_embs.append(embs[local_i])

            done += len(pairs)
            if s_idx % 10 == 0 or s_idx == len(shard_list) - 1:
                elapsed = time.perf_counter() - t0
                rate = done / elapsed
                eta = (len(df) - done) / rate if rate > 0 else float("inf")
                log.info("shard %d/%d | %d/%d | %.0f wav/s | ETA %.0f s",
                         s_idx + 1, len(shard_list), done, len(df), rate, eta)

    return out_wids, out_embs


# ---------------------------------------------------------------------------
# Mode B: GCS streaming (no local waveform upload needed)
# ---------------------------------------------------------------------------

def _download_and_extract(
    key: str,
    windows: list[tuple[int, float]],  # [(orig_row, start_s), ...]
    tmp_dir: Path,
    client: "storage.Client",  # noqa: F821
) -> tuple[list[int], np.ndarray]:
    """Download one audio file from GCS, extract all its windows, delete file.

    Args:
        key: GCS object key (bucket-relative path).
        windows: List of (original_row_index, start_s) for windows in this file.
        tmp_dir: Scratch directory for temporary downloads.
        client: Authenticated (anonymous) GCS storage client.

    Returns:
        (orig_rows, waveform_array) — waveform_array is float32 [N, 160000].
    """
    from dislib.audio.io import crop_or_pad, load_audio

    # Use a hash of the key as filename to avoid basename collisions
    local_name = hashlib.md5(key.encode()).hexdigest()[:16] + Path(key).suffix
    local = tmp_dir / local_name
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        client.bucket(_NOAA_BUCKET).blob(key).download_to_filename(str(local))

    rows, wavs = [], []
    for orig_row, start_s in windows:
        wav = load_audio(str(local), _TARGET_SR, start_s=start_s, duration_s=5.0)
        wav = crop_or_pad(wav, _WINDOW_SAMPLES)
        rows.append(orig_row)
        wavs.append(wav)

    local.unlink(missing_ok=True)
    return rows, np.stack(wavs, dtype=np.float32)


def _embed_gcs(
    df: pd.DataFrame,
    embedder: "PerchEmbedder",  # noqa: F821
    bs: int,
    n_workers: int,
) -> tuple[list[str], list[np.ndarray]]:
    """Embed by streaming audio from NOAA GCS — no local waveform upload needed.

    Returns:
        (window_ids, embedding_rows) for successfully embedded windows only.
        Source files that are absent from the bucket are logged and skipped.
    """
    from dislib.data.gcs import anonymous_client

    # Group by gcs_key so each source file is downloaded exactly once.
    # Map orig_row (df positional index) → window_id for collect-then-stack.
    orig_row_to_wid: dict[int, str] = {
        i: row.window_id for i, row in enumerate(df.itertuples(index=False))
    }
    gcs_groups: dict[str, list[tuple[int, float]]] = {}
    for orig_row, row in enumerate(df.itertuples(index=False)):
        gcs_groups.setdefault(row.gcs_key, []).append((orig_row, float(row.start_s)))
    gcs_keys = sorted(gcs_groups.keys())

    total = len(df)
    log.info("gcs mode: %d windows from %d source files, workers=%d, batch_size=%d",
             total, len(gcs_keys), n_workers, bs)

    tmp_dir = Path(tempfile.mkdtemp(prefix="dis_perch_"))
    client = anonymous_client()

    out_wids: list[str] = []
    out_embs: list[np.ndarray] = []
    skipped_keys: list[str] = []

    # Accumulation buffer: collect partial window batches across file boundaries
    buf_rows: list[int] = []
    buf_wavs: list[np.ndarray] = []
    done = 0
    t0 = time.perf_counter()

    def _flush(force: bool = False) -> None:
        """Push full batches from buffer to Perch; keep remainder in buffer."""
        nonlocal buf_rows, buf_wavs
        if not buf_rows:
            return
        combined = np.concatenate(buf_wavs, axis=0)
        combined_rows = buf_rows
        limit = len(combined_rows) if force else (len(combined_rows) // bs) * bs
        if limit == 0:
            return
        for b in range(0, limit, bs):
            chunk_wavs = combined[b : b + bs]
            chunk_rows = combined_rows[b : b + bs]
            embs = embedder.embed(chunk_wavs)
            for local_i, orig_row in enumerate(chunk_rows):
                out_wids.append(orig_row_to_wid[orig_row])
                out_embs.append(embs[local_i])
        buf_rows = list(combined_rows[limit:])
        buf_wavs = [combined[limit:]] if limit < len(combined) else []

    try:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            # Submit all download+extract jobs upfront; GCS handles throttling.
            # IMPORTANT: pop each future from the dict immediately after consuming
            # its result — keeping them alive would hold all numpy arrays in memory
            # via Future._result, causing ~32 GB leak across 11k source files.
            futures = {
                pool.submit(_download_and_extract, key, gcs_groups[key], tmp_dir, client): key
                for key in gcs_keys
            }
            for fut in as_completed(futures):
                key = futures.pop(fut)  # drop reference so GC can free _result
                try:
                    file_rows, file_wavs = fut.result()
                except Exception as exc:
                    log.warning("skipping %s: %s", key, exc)
                    skipped_keys.append(key)
                    del fut
                    continue
                del fut  # release numpy arrays stored in Future._result
                buf_rows.extend(file_rows)
                buf_wavs.append(file_wavs)
                done += len(file_rows)
                _flush(force=False)

                if done % 5000 < len(file_rows) + 1 or done == total:
                    elapsed = time.perf_counter() - t0
                    rate = done / elapsed
                    eta = (total - done) / rate if rate > 0 else float("inf")
                    log.info("gcs: %d/%d windows | %.0f wav/s | ETA %.0f s",
                             done, total, rate, eta)

        _flush(force=True)  # flush remaining partial batch
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if skipped_keys:
        log.warning("skipped %d source files: %s", len(skipped_keys), skipped_keys[:5])

    return out_wids, out_embs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="path to configs/features.yaml")
    ap.add_argument(
        "--mode", choices=["local", "gcs"], default="local",
        help="'local': read from cached NPZ shards; 'gcs': stream from NOAA GCS (no upload needed)",
    )
    ap.add_argument(
        "--batch-size", type=int, default=256,
        help="waveforms per TF call (512 for A100; 256 for V100/T4; 64 for CPU)",
    )
    ap.add_argument(
        "--gcs-workers", type=int, default=16,
        help="parallel GCS download threads (gcs mode only; 16 saturates ~10 Gbps VM link)",
    )
    ap.add_argument("--force", action="store_true", help="overwrite existing output")
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()

    seed_everything(0)
    load_config(args.config)
    paths = get_paths(args.data_root)
    out_path = paths.embeddings / "perch.npz"

    if out_path.exists() and not args.force:
        log.info("%s already exists — use --force to re-embed.", out_path)
        return

    log.info("Loading window table ...")
    df = pd.read_parquet(paths.windows_parquet)
    n = len(df)
    log.info("  %d total windows", n)

    log.info("Loading Perch 2.0 (Kaggle download on first run, cached thereafter) ...")
    from dislib.models.perch import PerchEmbedder  # noqa: PLC0415 — TF dep deferred
    embedder = PerchEmbedder(batch_size=args.batch_size)
    log.info("Perch loaded. mode=%s  batch_size=%d", args.mode, args.batch_size)

    if args.mode == "local":
        out_wids, out_embs = _embed_local(df, embedder, args.batch_size,
                                          paths.features / "waveforms")
    else:
        out_wids, out_embs = _embed_gcs(df, embedder, args.batch_size, args.gcs_workers)

    if not out_embs:
        raise RuntimeError("No windows were successfully embedded — check audio availability.")

    emb_matrix = np.vstack(out_embs).astype(np.float32)
    window_ids_out = np.array(out_wids, dtype=str)
    dim = emb_matrix.shape[1]  # inferred from first batch, not hardcoded

    k = len(window_ids_out)
    if k < n:
        log.warning("embedded %d/%d windows (skipped %d unavailable)", k, n, n - k)
    else:
        log.info("embedded all %d windows", k)

    # Write output
    try:
        git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        git_hash = "unknown"

    cfg_hash = hashlib.md5(Path(args.config).read_bytes()).hexdigest()[:8]
    meta = {
        "encoder": "perch_v2",
        "checkpoint": "google/bird-vocalization-classifier/tensorFlow2/perch_v2/1",
        "config_hash": cfg_hash,
        "git_commit": git_hash,
        "n_windows": k,           # actual embedded count
        "embedding_dim": dim,     # inferred, not hardcoded
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_embeddings(path=out_path, window_id=window_ids_out, emb=emb_matrix, meta=meta)
    log.info("Wrote %s  shape=%s  (%d/%d windows)", out_path, emb_matrix.shape, k, n)
    log.info("Next: python scripts/evaluate.py --config configs/eval.yaml "
             "--embeddings %s --name perch --site-correction", out_path)


if __name__ == "__main__":
    main()
