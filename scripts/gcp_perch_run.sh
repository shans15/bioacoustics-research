#!/usr/bin/env bash
# GCP Perch 2.0 embedding run — optimized for speed & cost.
#
# Strategy: A100 Spot VM streams raw audio from NOAA GCS directly.
# No 45 GB waveform upload — only windows.parquet (~50 MB) is transferred.
#
# Estimated cost:  ~$1–2 (VM $1.07/hr × ~25 min + GCS negligible)
# Estimated time:  ~25 min from "gcloud compute instances create" to perch.npz
#
# Usage (run from repo root):
#   export KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token)
#   bash scripts/gcp_perch_run.sh
#
# After it finishes:
#   python scripts/evaluate.py --config configs/eval.yaml \
#     --embeddings data/embeddings/perch.npz --name perch --site-correction
set -euo pipefail

ZONE="us-central1-a"
VM_NAME="dis-perch"
BUCKET="dis-perch-$(date +%Y%m%d)"
REGION="us-central1"

# ---- 1. Create GCS bucket and upload only windows.parquet (~50 MB) ---------
echo "[1/5] Creating GCS bucket gs://$BUCKET ..."
gcloud storage buckets create "gs://$BUCKET" \
  --location="$REGION" \
  --uniform-bucket-level-access 2>/dev/null || true

echo "[1/5] Uploading windows.parquet (~50 MB, takes ~3 s on fast link) ..."
gcloud storage cp data/processed/windows.parquet "gs://$BUCKET/"

# Pack only source code (no data dirs — the VM streams from GCS directly)
echo "[1/5] Packing repo source (~5 MB) ..."
tar czf /tmp/dis-repo.tar.gz \
  --exclude='data' --exclude='outputs' --exclude='.venv' \
  --exclude='__pycache__' --exclude='*.npz' --exclude='*.parquet' \
  --exclude='.git' \
  .
gcloud storage cp /tmp/dis-repo.tar.gz "gs://$BUCKET/"

# ---- 2. Create A100 Spot VM with Deep Learning image (TF + CUDA included) --
echo "[2/5] Creating A100 Spot VM (CUDA 12.9 + nvidia drivers pre-installed) ..."
gcloud compute instances create "$VM_NAME" \
  --zone="$ZONE" \
  --machine-type=a2-highgpu-1g \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP \
  --accelerator=type=nvidia-tesla-a100,count=1 \
  --image-family=common-cu129-ubuntu-2204-nvidia-580 \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=100GB \
  --boot-disk-type=pd-ssd \
  --scopes=cloud-platform \
  --maintenance-policy=TERMINATE

echo "[2/5] Waiting 60 s for VM startup ..."
sleep 60

# ---- 3. Install deps and run Perch on the VM --------------------------------
echo "[3/5] Running Perch inference on the VM ..."
gcloud compute ssh "$VM_NAME" --zone="$ZONE" -- bash -s << REMOTE
set -euo pipefail
export BUCKET="${BUCKET}"
export KAGGLE_API_TOKEN="${KAGGLE_API_TOKEN}"

# Install Python deps (CUDA + nvidia drivers are pre-installed on this image)
pip install --quiet tensorflow[and-cuda] kagglehub google-cloud-storage \
  librosa soundfile pandas pyarrow tqdm scipy timm hdbscan

# Fetch repo and windows table
mkdir -p ~/dis && cd ~/dis
gcloud storage cp "gs://\$BUCKET/dis-repo.tar.gz" . && tar xzf dis-repo.tar.gz
mkdir -p data/processed data/embeddings
gcloud storage cp "gs://\$BUCKET/windows.parquet" data/processed/

export DIS_DATA_ROOT=./data

# Install the dislib package
pip install --quiet -e .

# Run Perch — streams raw audio from NOAA GCS, no waveform upload needed
# batch_size=512 saturates the A100; 16 GCS workers keep the GPU fed
python scripts/s3_embed_perch.py \
  --config configs/features.yaml \
  --mode gcs \
  --batch-size 512 \
  --gcs-workers 16 \
  2>&1 | tee ~/perch_embed.log

# Upload results back to GCS
gcloud storage cp data/embeddings/perch.npz "gs://\$BUCKET/"
gcloud storage cp ~/perch_embed.log "gs://\$BUCKET/"
echo "DONE — perch.npz uploaded to gs://\$BUCKET/"
REMOTE

# ---- 4. Download result locally ---------------------------------------------
echo "[4/5] Downloading perch.npz locally ..."
mkdir -p data/embeddings
gcloud storage cp "gs://$BUCKET/perch.npz" data/embeddings/
gcloud storage cp "gs://$BUCKET/perch_embed.log" outputs/logs/perch_embed.log 2>/dev/null || true

# ---- 5. Delete VM immediately (stop billing) --------------------------------
echo "[5/5] Deleting VM dis-perch ..."
gcloud compute instances delete "$VM_NAME" --zone="$ZONE" --quiet

echo ""
echo "perch.npz is at data/embeddings/perch.npz"
echo "Run evaluation:"
echo "  python scripts/evaluate.py --config configs/eval.yaml \\"
echo "    --embeddings data/embeddings/perch.npz --name perch --site-correction"
echo ""
echo "GCS bucket gs://$BUCKET still exists (costs ~\$0.02/day)."
echo "Delete it when done: gcloud storage rm -r gs://$BUCKET"
