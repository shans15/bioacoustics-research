"""DIS SimCLR training kernel for Kaggle (T4 GPU).

Setup required (one-time in Kaggle web UI):
  Account → Secrets → Add Secret:  GCP_KEY_B64 = <value from ~/.runpod/dis-runpod-key.b64>

This script:
  1. Auths with GCS via the Kaggle Secret
  2. Pulls spectrograms (16.5 GB) from gs://dis-bioacoustics/spectrograms/
  3. Clones the public repo and installs deps
  4. Runs SimCLR for 150 epochs (ETA ~3-4 h on T4)
  5. Syncs checkpoints to gs://dis-bioacoustics/ckpt/simclr/ every 5 min
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

BUCKET = "gs://dis-bioacoustics"
REPO_URL = "https://github.com/shans15/bioacoustics-research.git"
REPO_DIR = Path("/tmp/dis")
DATA_ROOT = Path("/kaggle/working/data")
LOG_PATH = Path("/kaggle/working/simclr_kaggle.log")

# ── 1. GCS auth via Kaggle Secret ────────────────────────────────────────────
print("=== Step 1: GCS auth ===")
gcp_key_b64 = None
try:
    from kaggle_secrets import UserSecretsClient  # noqa: PLC0415
    gcp_key_b64 = UserSecretsClient().get_secret("GCP_KEY_B64")
    print("GCP_KEY_B64 loaded from Kaggle Secrets")
except Exception as e:
    print(f"WARNING: could not get GCP_KEY_B64 from Kaggle Secrets: {e}")
    print("GCS operations will fail — add GCP_KEY_B64 as a Kaggle Secret and re-run.")

key_file = None
if gcp_key_b64:
    key_file = Path("/tmp/gcp-key.json")
    key_file.write_bytes(base64.b64decode(gcp_key_b64))
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(key_file)
    print("GCS authenticated.")

# ── 2. Install google-cloud-storage for Python GCS access ────────────────────
print("\n=== Step 2: pip install google-cloud-storage ===")
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "google-cloud-storage"],
    check=True,
)

# ── 3. Clone repo ─────────────────────────────────────────────────────────────
print(f"\n=== Step 3: clone repo → {REPO_DIR} ===")
if not (REPO_DIR / "pyproject.toml").exists():
    subprocess.run(
        ["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)],
        check=True,
    )
else:
    print("Repo already cloned, pulling latest...")
    subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=True)

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO_DIR)],
    check=True,
)
print("Package installed.")

# ── 4. Pull data from GCS ─────────────────────────────────────────────────────
print("\n=== Step 4: pull data from GCS ===")
spec_dir = DATA_ROOT / "features" / "spectrograms"
proc_dir = DATA_ROOT / "processed"
spec_dir.mkdir(parents=True, exist_ok=True)
proc_dir.mkdir(parents=True, exist_ok=True)

from google.cloud import storage as gcs  # noqa: PLC0415, E402

client = gcs.Client()
bucket = client.bucket("dis-bioacoustics")

windows_dest = proc_dir / "windows.parquet"
if not windows_dest.exists():
    print("Downloading windows.parquet...")
    bucket.blob("windows.parquet").download_to_filename(str(windows_dest))

existing_shards = set(p.name for p in spec_dir.glob("*.npz"))
print(f"Existing shards: {len(existing_shards)}")
blobs = [b for b in client.list_blobs("dis-bioacoustics", prefix="spectrograms/")
         if b.name.endswith(".npz")]
print(f"Total shards in GCS: {len(blobs)}")
for blob in blobs:
    fname = blob.name.split("/")[-1]
    if fname not in existing_shards:
        blob.download_to_filename(str(spec_dir / fname))
        print(f"  downloaded {fname}", flush=True)
    else:
        print(f"  skip {fname} (cached)", flush=True)

n_shards = len(list(spec_dir.glob("*.npz")))
assert n_shards == 164, f"Expected 164 shards, got {n_shards}"
print(f"All {n_shards} shards ready.")

# ── 5. Background checkpoint sync to GCS ─────────────────────────────────────
runs_dir = REPO_DIR / "outputs" / "runs"
runs_dir.mkdir(parents=True, exist_ok=True)

def _sync_loop() -> None:
    while True:
        time.sleep(300)
        try:
            subprocess.run(
                ["gsutil", "-m", "rsync", "-r",
                 str(runs_dir), f"{BUCKET}/ckpt/simclr"],
                capture_output=True,
            )
            print(f"[sync] checkpoints synced at {time.strftime('%H:%M:%S')}", flush=True)
        except Exception:
            pass

threading.Thread(target=_sync_loop, daemon=True).start()

# ── 6. Restore checkpoint if one exists in GCS (pod restartability) ───────────
print("\n=== Step 5: restore checkpoint ===")
subprocess.run(
    ["gsutil", "-m", "rsync", "-r", f"{BUCKET}/ckpt/simclr", str(runs_dir)],
    capture_output=True,
)
checkpoints = sorted(runs_dir.glob("**/last.pt"))
resume_flag = ["--resume", str(checkpoints[-1])] if checkpoints else []
if resume_flag:
    print(f"Resuming from: {checkpoints[-1]}")
else:
    print("Starting from epoch 0")

# ── 7. Train ──────────────────────────────────────────────────────────────────
print("\n=== Step 6: train SimCLR ===")
os.environ["DIS_DATA_ROOT"] = str(DATA_ROOT)
result = subprocess.run(
    [sys.executable, str(REPO_DIR / "scripts" / "s5_train_simclr.py"),
     "--config", str(REPO_DIR / "configs" / "train" / "simclr.yaml"),
     *resume_flag],
    cwd=str(REPO_DIR),
)
print(f"\nTraining exited rc={result.returncode}")

# ── 8. Final sync ─────────────────────────────────────────────────────────────
print("\n=== Step 7: final checkpoint sync ===")
subprocess.run(
    ["gsutil", "-m", "rsync", "-r", str(runs_dir), f"{BUCKET}/ckpt/simclr"],
    check=False,
)
print("Done. Checkpoints at gs://dis-bioacoustics/ckpt/simclr/")
