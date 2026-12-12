#!/usr/bin/env bash
# =============================================================================
#  RunPod entry point — autonomous training pod.
#
#  Required env vars (injected at pod creation; never committed):
#    JOB          simclr | biosite | perch
#    GCP_KEY_B64  base64-encoded GCP service-account JSON key
#
#  Optional env vars:
#    KAGGLE_API_TOKEN   required for JOB=perch (Perch model download)
#    BATCH_OVERRIDE     override batch_size in the YAML (for OOM recovery)
#
#  The pod must be terminated from outside (Monitor Agent) after the DONE
#  marker appears in GCS — the script ends with 'sleep infinity' so the
#  container stays up for log inspection.
# =============================================================================
set -uo pipefail

BUCKET="gs://dis-bioacoustics"
REPO=/workspace/dis

# Mirror all stdout+stderr to a log file that the background loop uploads
exec > >(tee -a /workspace/train.log) 2>&1
echo "=== runpod_entry.sh started: JOB=${JOB} $(date -u) ==="

# ---------------------------------------------------------------------------
# Error handler — write FAILED marker so Monitor knows to triage
# ---------------------------------------------------------------------------
_on_err() {
  local rc=$?
  echo "ERROR: command failed with rc=${rc} at line ${BASH_LINENO[0]}"
  echo "rc=${rc}" | gcloud storage cp - "${BUCKET}/status/${JOB}.FAILED" 2>/dev/null || true
}
trap '_on_err' ERR

# ---------------------------------------------------------------------------
# 1. GCP auth + CLI install
# ---------------------------------------------------------------------------
echo "--- Step 1: GCP auth ---"
echo "$GCP_KEY_B64" | base64 -d > /root/gcp-key.json
export GOOGLE_APPLICATION_CREDENTIALS=/root/gcp-key.json

if ! command -v gcloud > /dev/null 2>&1; then
  echo "Installing google-cloud-cli..."
  apt-get update -qq
  apt-get install -y -qq apt-transport-https ca-certificates gnupg curl
  curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg \
    | gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg
  echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main" \
    > /etc/apt/sources.list.d/google-cloud-sdk.list
  apt-get update -qq
  apt-get install -y -qq google-cloud-cli
  echo "google-cloud-cli installed."
fi

gcloud auth activate-service-account --key-file=/root/gcp-key.json --quiet
echo "GCP auth OK."
echo "started" | gcloud storage cp - "${BUCKET}/status/${JOB}.STARTED"

# ---------------------------------------------------------------------------
# 2. Background: mirror log every 60 s, checkpoints every 300 s
# ---------------------------------------------------------------------------
(
  while true; do
    gcloud storage cp /workspace/train.log "${BUCKET}/logs/${JOB}.log" -q 2>/dev/null || true
    sleep 60
  done
) &

(
  while true; do
    sleep 300
    gcloud storage rsync -r "${REPO}/outputs/runs" "${BUCKET}/ckpt/${JOB}" -q 2>/dev/null || true
  done
) &

# ---------------------------------------------------------------------------
# 3. Clone repo and install base deps
#    MUST run from repo root — config.py resolves defaults against CWD
# ---------------------------------------------------------------------------
echo "--- Step 3: fetch source + pip install ---"
# Repo is PRIVATE — git clone fails on the pod. The bootstrap (dockerStartCmd)
# extracts gs://dis-bioacoustics/repo.tar.gz to $REPO before calling this
# script; if that didn't happen, pull the tarball here (gcloud is now authed).
if [ ! -f "$REPO/pyproject.toml" ]; then
  echo "Repo not pre-extracted — pulling tarball from GCS"
  gcloud storage cp "${BUCKET}/repo-v5.tar.gz" /tmp/repo.tar.gz
  mkdir -p "$REPO"
  tar xzf /tmp/repo.tar.gz -C "$REPO"
fi
cd "$REPO"

# runpod/pytorch:2.4.0-py3.11 image has Python 3.11 at /usr/local/bin/python3.11
# but the system python3 may be 3.10. Ensure python3.11 is first in PATH so
# all subsequent bare `python` and `python3` calls use 3.11.
if command -v python3.11 > /dev/null 2>&1; then
  PY11_DIR=$(dirname "$(command -v python3.11)")
  if [ "$PY11_DIR" != "/usr/bin" ]; then
    # Create /usr/local/bin shims so plain `python`/`python3` resolve to 3.11
    ln -sf "$(command -v python3.11)" /usr/local/bin/python3
    ln -sf "$(command -v python3.11)" /usr/local/bin/python
  fi
fi
echo "Using Python: $(python3 --version 2>&1)"
pip install -q -e .

export DIS_DATA_ROOT="${REPO}/data"
mkdir -p data/processed data/embeddings outputs/runs outputs/logs

# ---------------------------------------------------------------------------
# 4. Fetch window table (always use the patched version from GCS)
# ---------------------------------------------------------------------------
gcloud storage cp "${BUCKET}/windows.parquet" data/processed/windows.parquet
echo "windows.parquet: $(python -c 'import pandas as pd; df=pd.read_parquet("data/processed/windows.parquet"); print(len(df), "rows")')"

# ---------------------------------------------------------------------------
# 5. Job-specific setup and training
# ---------------------------------------------------------------------------
if [ "${JOB}" = "perch" ]; then
  # -------------------------------------------------------------------------
  # S3 Perch baseline — streams audio from NOAA GCS (~106 GB, 3–12 h)
  # -------------------------------------------------------------------------
  echo "--- Step 5 [perch]: disk check before TF install ---"
  df -h /
  echo "--- Step 5 [perch]: install TF + kagglehub ---"
  pip install "tensorflow[and-cuda]>=2.16" "kagglehub"

  if [ -z "${KAGGLE_API_TOKEN:-}" ]; then
    echo "ERROR: KAGGLE_API_TOKEN env var not set; Perch model download will fail."
    exit 2
  fi
  export KAGGLE_API_TOKEN

  echo "--- Step 5 [perch]: embed ---"
  python scripts/s3_embed_perch.py \
    --config configs/features.yaml \
    --mode gcs \
    --gcs-workers "${GCS_WORKERS:-4}" \
    --batch-size "${BATCH_OVERRIDE:-64}"
  RC=$?

  echo "--- Step 5 [perch]: upload embeddings ---"
  gcloud storage cp data/embeddings/perch.npz "${BUCKET}/embeddings/perch.npz"

else
  # -------------------------------------------------------------------------
  # S5 SimCLR or S7 BioSite — pull spectrograms from GCS (16.5 GB)
  # -------------------------------------------------------------------------
  echo "--- Step 5 [${JOB}]: rsync spectrograms ---"
  mkdir -p data/features/spectrograms
  gcloud storage rsync -r "${BUCKET}/spectrograms" data/features/spectrograms

  NSHARD=$(find data/features/spectrograms -name '*.npz' | wc -l)
  echo "Shards downloaded: ${NSHARD}"
  if [ "${NSHARD}" -ne 164 ]; then
    echo "ERROR: expected 164 shards, got ${NSHARD} — aborting"
    exit 3
  fi

  # Apply BATCH_OVERRIDE if requested (OOM recovery)
  if [ -n "${BATCH_OVERRIDE:-}" ]; then
    sed -i "s/^batch_size:.*/batch_size: ${BATCH_OVERRIDE}/" "configs/train/${JOB}.yaml"
    echo "batch_size overridden to ${BATCH_OVERRIDE}"
  fi

  # Restore from previous checkpoint if one exists in GCS (makes pods disposable)
  echo "--- Step 5 [${JOB}]: restore checkpoints ---"
  gcloud storage rsync -r "${BUCKET}/ckpt/${JOB}" outputs/runs -q 2>/dev/null || true
  LAST=$(find outputs/runs -name "last.pt" 2>/dev/null | sort | tail -1 || true)
  if [ -n "$LAST" ]; then
    echo "Resuming from: ${LAST}"
  else
    echo "No checkpoint found — starting from epoch 0"
  fi

  if [ "${JOB}" = "simclr" ]; then
    SCRIPT=s5_train_simclr.py
  else
    SCRIPT=s7_train_biosite.py
  fi

  echo "--- Step 5 [${JOB}]: train ---"
  python "scripts/${SCRIPT}" \
    --config "configs/train/${JOB}.yaml" \
    ${LAST:+--resume "$LAST"}
  RC=$?

  echo "--- Step 5 [${JOB}]: final checkpoint sync ---"
  gcloud storage rsync -r outputs/runs "${BUCKET}/ckpt/${JOB}" -q
fi

# ---------------------------------------------------------------------------
# 6. Write completion marker + final log upload
# ---------------------------------------------------------------------------
gcloud storage cp /workspace/train.log "${BUCKET}/logs/${JOB}.log" -q || true

if [ "${RC:-1}" -eq 0 ]; then
  echo "done rc=0 $(date -u)" | gcloud storage cp - "${BUCKET}/status/${JOB}.DONE"
  echo "=== ${JOB} DONE ==="
else
  echo "failed rc=${RC}" | gcloud storage cp - "${BUCKET}/status/${JOB}.FAILED"
  echo "=== ${JOB} FAILED rc=${RC} ==="
fi

# Keep container up so Monitor can terminate it cleanly and inspect logs
sleep infinity
