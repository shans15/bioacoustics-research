"""Stage 2: extract waveforms + log-mel spectrograms for every window; delete raw audio."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("s2_cache")

SHARD_SIZE = 500   # windows per .npz shard
TARGET_SR  = 32_000
LOWPASS_HZ = 8_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--raw",     required=True, help="directory with downloaded audio files")
    ap.add_argument("--out",     required=True, help="root output dir (waveforms/ and spectrograms/ created inside)")
    ap.add_argument("--feat-cfg", required=True, help="path to configs/features.yaml")
    ap.add_argument("--force",   action="store_true")
    args = ap.parse_args()

    import yaml
    with open(args.feat_cfg) as fh:
        feat_cfg = yaml.safe_load(fh)

    from dislib.audio.io        import load_audio
    from dislib.audio.bandwidth import lowpass        # NOTE: lowpass, not low_pass
    from dislib.audio.features  import log_mel

    df = pd.read_parquet(args.windows)
    raw_dir = Path(args.raw)
    wav_dir = Path(args.out) / "waveforms"
    spec_dir = Path(args.out) / "spectrograms"
    wav_dir.mkdir(parents=True, exist_ok=True)
    spec_dir.mkdir(parents=True, exist_ok=True)

    # Group by source file so we open each file once
    df["_basename"] = df["gcs_key"].apply(lambda k: k.rsplit("/", 1)[-1])
    groups = df.groupby("_basename", sort=False)
    n_files = len(groups)

    # Spectrogram params from features.yaml (nested under "spectrogram" key)
    sr       = int(feat_cfg.get("sample_rate", TARGET_SR))
    spec_cfg_yaml = feat_cfg.get("spectrogram", {})
    n_fft    = int(spec_cfg_yaml.get("n_fft",        1024))
    hop      = int(spec_cfg_yaml.get("hop_length",   256))
    n_mels   = int(spec_cfg_yaml.get("n_mels",       128))
    f_min    = float(spec_cfg_yaml.get("f_min",      0.0))
    f_max    = float(spec_cfg_yaml.get("f_max",      LOWPASS_HZ))

    # cfg dict expected by log_mel(wav, cfg)
    mel_cfg = {
        "sample_rate": sr,
        "n_fft":       n_fft,
        "hop_length":  hop,
        "n_mels":      n_mels,
        "f_min":       f_min,
        "f_max":       f_max,
    }

    wav_buf:  dict[str, np.ndarray] = {}
    spec_buf: dict[str, np.ndarray] = {}

    def flush(tag: str) -> None:
        if not wav_buf:
            return
        ids  = np.array(list(wav_buf.keys()))
        wavs  = np.stack(list(wav_buf.values()))
        specs = np.stack(list(spec_buf.values()))
        np.savez_compressed(wav_dir  / f"{tag}.npz", window_id=ids, waveform=wavs)
        np.savez_compressed(spec_dir / f"{tag}.npz", window_id=ids, spectrogram=specs)
        wav_buf.clear(); spec_buf.clear()

    shard_idx = 0
    processed = skipped = errors = 0

    for file_idx, (basename, grp) in enumerate(groups):
        audio_path = raw_dir / basename
        if not audio_path.exists():
            log.warning("Missing raw file: %s (skipping %d windows)", basename, len(grp))
            errors += len(grp)
            continue

        try:
            for _, row in grp.iterrows():
                wid = row["window_id"]
                duration_s = row["end_s"] - row["start_s"]

                # load_audio(path, target_sr, start_s, duration_s) — target_sr is 2nd positional
                wav = load_audio(str(audio_path), sr,
                                 start_s=float(row["start_s"]),
                                 duration_s=float(duration_s))
                wav = lowpass(wav, sr, cutoff_hz=LOWPASS_HZ)

                # Exactly TARGET_SR * 5 s = 160,000 samples for Perch
                from dislib.audio.io import crop_or_pad
                wav = crop_or_pad(wav, sr * 5)
                wav_buf[wid] = wav

                # Log-mel spectrogram — log_mel(wav, cfg_dict)
                spec = log_mel(wav, mel_cfg)
                spec_buf[wid] = spec.astype(np.float32)
                processed += 1

                if len(wav_buf) >= SHARD_SIZE:
                    flush(f"shard_{shard_idx:05d}")
                    shard_idx += 1

        except Exception as e:
            log.error("Error processing %s: %s", basename, e)
            errors += len(grp)
        finally:
            # Delete raw file after all windows extracted from it
            try:
                audio_path.unlink()
            except Exception:
                pass

        if file_idx % 100 == 0:
            log.info("Files: %d/%d | Windows cached: %d | Errors: %d",
                     file_idx, n_files, processed, errors)

    flush(f"shard_{shard_idx:05d}")  # flush remainder
    log.info("Done: %d windows cached, %d errors", processed, errors)


if __name__ == "__main__":
    main()
