"""Stage 2: extract waveforms + log-mel spectrograms for every window; delete raw audio.

Parallelized across N workers (default: all available CPU cores). Each worker owns a
disjoint subset of source audio files and writes worker-specific shard files:
  spectrograms/w{id}_shard_{idx:05d}.npz
  waveforms/w{id}_shard_{idx:05d}.npz

The dataset loader globs all *.npz files, so naming is irrelevant to downstream code.
Pre-existing shards (e.g. from a prior partial run) are left untouched; only files still
present in --raw are processed.
"""
from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("s2_cache")

# Per-worker shard size kept small so simultaneous flushes don't exhaust disk
# (N workers × WORKER_SHARD_SIZE windows × ~200 kB/window compressed ≈ N × 100 MB)
WORKER_SHARD_SIZE = 512
TARGET_SR  = 32_000
LOWPASS_HZ = 8_000


def _worker(args: tuple[Any, ...]) -> tuple[int, int, int]:
    """Process a chunk of source files in a child process.

    Args:
        args: (worker_id, file_list, raw_dir, wav_dir, spec_dir, mel_cfg,
               sr, shard_sz, lowpass_hz)
              where file_list is a list of (basename, row_group_df) tuples.

    Returns:
        (worker_id, windows_processed, windows_errored)
    """
    (worker_id, file_list, raw_dir_s, wav_dir_s, spec_dir_s,
     mel_cfg, sr, shard_sz, lowpass_hz) = args

    # Imports must happen inside the worker for fork-safety on all platforms
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    from dislib.audio.io        import load_audio, crop_or_pad
    from dislib.audio.bandwidth import lowpass
    from dislib.audio.features  import log_mel

    raw_dir  = Path(raw_dir_s)
    wav_dir  = Path(wav_dir_s)
    spec_dir = Path(spec_dir_s)

    wav_buf:  dict[str, np.ndarray] = {}
    spec_buf: dict[str, np.ndarray] = {}
    shard_idx = 0
    processed = errors = 0

    def flush() -> None:
        nonlocal shard_idx
        if not wav_buf:
            return
        tag  = f"w{worker_id}_shard_{shard_idx:05d}"
        ids  = np.array(list(wav_buf.keys()))
        wavs  = np.stack(list(wav_buf.values()))
        specs = np.stack(list(spec_buf.values()))
        np.savez_compressed(wav_dir  / f"{tag}.npz", window_id=ids, waveform=wavs)
        np.savez_compressed(spec_dir / f"{tag}.npz", window_id=ids, spectrogram=specs)
        wav_buf.clear()
        spec_buf.clear()
        shard_idx += 1

    n_files = len(file_list)
    for file_idx, (basename, grp) in enumerate(file_list):
        audio_path = raw_dir / basename
        if not audio_path.exists():
            # Already processed in a prior run or by another worker — skip silently
            errors += len(grp)
            continue

        try:
            for _, row in grp.iterrows():
                wav = load_audio(
                    str(audio_path), sr,
                    start_s=float(row["start_s"]),
                    duration_s=float(row["end_s"] - row["start_s"]),
                )
                wav = lowpass(wav, sr, cutoff_hz=lowpass_hz)
                wav = crop_or_pad(wav, sr * 5)  # exactly 160 000 samples for Perch

                spec = log_mel(wav, mel_cfg)

                wid = row["window_id"]
                wav_buf[wid]  = wav
                spec_buf[wid] = spec.astype(np.float32)
                processed += 1

                if len(wav_buf) >= shard_sz:
                    flush()

        except Exception as exc:
            logging.error("Worker %d | %s: %s", worker_id, basename, exc)
            errors += len(grp)
        finally:
            try:
                audio_path.unlink()
            except Exception:
                pass

        if file_idx % 50 == 0:
            logging.info(
                "Worker %d | %d/%d files | %d windows | %d errors",
                worker_id, file_idx, n_files, processed, errors,
            )

    flush()  # remainder
    logging.info("Worker %d done | %d windows cached | %d errors", worker_id, processed, errors)
    return worker_id, processed, errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows",  required=True)
    ap.add_argument("--raw",      required=True, help="directory with downloaded audio files")
    ap.add_argument("--out",      required=True, help="root output dir (waveforms/ + spectrograms/ inside)")
    ap.add_argument("--feat-cfg", required=True, help="path to configs/features.yaml")
    ap.add_argument("--workers",  type=int, default=0,
                    help="parallel workers (0 = use all CPU cores)")
    ap.add_argument("--force",    action="store_true")
    args = ap.parse_args()

    import yaml
    with open(args.feat_cfg) as fh:
        feat_cfg = yaml.safe_load(fh)

    df = pd.read_parquet(args.windows)
    raw_dir  = Path(args.raw)
    wav_dir  = Path(args.out) / "waveforms"
    spec_dir = Path(args.out) / "spectrograms"
    wav_dir.mkdir(parents=True, exist_ok=True)
    spec_dir.mkdir(parents=True, exist_ok=True)

    sr       = int(feat_cfg.get("sample_rate", TARGET_SR))
    shard_sz = int(feat_cfg.get("cache", {}).get("worker_shard_size", WORKER_SHARD_SIZE))
    s        = feat_cfg.get("spectrogram", {})
    mel_cfg  = {
        "sample_rate": sr,
        "n_fft":       int(s.get("n_fft",       1024)),
        "hop_length":  int(s.get("hop_length",  256)),
        "n_mels":      int(s.get("n_mels",      128)),
        "f_min":       float(s.get("f_min",     0.0)),
        "f_max":       float(s.get("f_max",     LOWPASS_HZ)),
    }

    n_workers = args.workers or os.cpu_count() or 4
    log.info("Starting with %d workers", n_workers)

    # Group by source file; skip files already absent from raw_dir
    df["_basename"] = df["gcs_key"].apply(lambda k: k.rsplit("/", 1)[-1])
    groups    = list(df.groupby("_basename", sort=False))
    present   = [(b, g) for b, g in groups if (raw_dir / b).exists()]
    n_present = len(present)
    n_total   = len(groups)
    log.info("%d / %d source files present in --raw; %d already processed",
             n_present, n_total, n_total - n_present)

    if not present:
        log.info("Nothing to do.")
        return

    # Distribute files round-robin across workers so each gets a mix of file sizes
    chunks: list[list[tuple]] = [[] for _ in range(n_workers)]
    for i, item in enumerate(present):
        chunks[i % n_workers].append(item)

    worker_args = [
        (wid, chunk, str(raw_dir), str(wav_dir), str(spec_dir),
         mel_cfg, sr, shard_sz, LOWPASS_HZ)
        for wid, chunk in enumerate(chunks)
        if chunk
    ]

    with mp.Pool(processes=len(worker_args)) as pool:
        results = pool.map(_worker, worker_args)

    total_ok  = sum(r[1] for r in results)
    total_err = sum(r[2] for r in results)
    log.info("All workers done | %d windows cached | %d errors", total_ok, total_err)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)  # safe on Linux + macOS
    main()
