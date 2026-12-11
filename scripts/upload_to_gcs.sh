#!/usr/bin/env bash
# Upload training data to GCS so the GCE V100 VMs can pull it.
#
# Uploads:
#   - data/features/spectrograms/   (~17 GB, 164 .npz shards)  -> gs://dis-bioacoustics/spectrograms/
#   - data/processed/windows.parquet (~50 MB)                  -> gs://dis-bioacoustics/windows.parquet
#
# Perch (Job S3) needs NONE of this — it streams raw audio from NOAA GCS on Kaggle.
#
# gsutil -m rsync is idempotent: re-running only uploads changed/missing shards,
# so it is safe to resume after an interruption.
#
# Estimated time: ~15–40 min for 17 GB depending on your uplink (~10–50 Mbps typical home).
# Estimated cost: GCS storage ~$0.40/month for 17 GB; upload bandwidth is free (ingress).
#
# Usage (from repo root, on the local Mac):
#   gcloud auth login                 # one-time, if not already authenticated
#   gcloud config set project YOUR_PROJECT_ID
#   bash scripts/upload_to_gcs.sh
set -euo pipefail

BUCKET="gs://dis-bioacoustics"
REGION="us-central1"                 # same region as the GCE VMs → free + fast egress to VMs
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

SPEC_DIR="${REPO_ROOT}/data/features/spectrograms"
WINDOWS="${REPO_ROOT}/data/processed/windows.parquet"

echo "=================================================================="
echo " Uploading DIS training data to ${BUCKET}"
echo "=================================================================="

# ---- 0. Sanity: the local data must exist -----------------------------------
if [[ ! -d "${SPEC_DIR}" ]]; then
  echo "ERROR: spectrogram dir not found: ${SPEC_DIR}" >&2
  exit 1
fi
if [[ ! -f "${WINDOWS}" ]]; then
  echo "ERROR: windows.parquet not found: ${WINDOWS}" >&2
  exit 1
fi

LOCAL_SHARDS="$(find "${SPEC_DIR}" -name '*.npz' | wc -l | tr -d ' ')"
LOCAL_SIZE="$(du -sh "${SPEC_DIR}" | cut -f1)"
echo "[local] ${LOCAL_SHARDS} shards, ${LOCAL_SIZE} in ${SPEC_DIR}"

# ---- 1. Create the bucket (idempotent — ignore 'already exists') ------------
echo "[1/3] Ensuring bucket ${BUCKET} exists in ${REGION} ..."
gcloud storage buckets create "${BUCKET}" \
  --location="${REGION}" \
  --uniform-bucket-level-access 2>/dev/null || echo "       (bucket already exists — continuing)"

# ---- 2. Upload windows.parquet (tiny, always re-copy) -----------------------
echo "[2/3] Uploading windows.parquet ..."
gcloud storage cp "${WINDOWS}" "${BUCKET}/windows.parquet"

# ---- 3. Rsync the spectrogram shards (parallel, resumable) ------------------
echo "[3/3] Rsyncing spectrogram shards (parallel, idempotent) ..."
echo "       This is the 17 GB step — grab a coffee."
# -m  : parallel multi-threaded transfer
# rsync -r : recursive; only copies files missing or changed at the destination
gsutil -m rsync -r "${SPEC_DIR}" "${BUCKET}/spectrograms"

# ---- Size check: compare local vs remote shard counts -----------------------
echo "=================================================================="
echo " Verifying upload ..."
REMOTE_SHARDS="$(gsutil ls "${BUCKET}/spectrograms/**.npz" 2>/dev/null | wc -l | tr -d ' ')"
echo "  local shards : ${LOCAL_SHARDS}"
echo "  remote shards: ${REMOTE_SHARDS}"
if [[ "${LOCAL_SHARDS}" == "${REMOTE_SHARDS}" ]]; then
  echo "  OK — all shards uploaded."
else
  echo "  WARNING — counts differ. Re-run this script; rsync will fill the gap."
fi
echo ""
echo "Remote size:"
gsutil du -sh "${BUCKET}/spectrograms"
echo ""
echo "Done. The GCE VMs can now pull from ${BUCKET}/."
