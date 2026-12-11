#!/usr/bin/env bash
# Launch three GCP Spot VMs across three separate GCP projects — one per job.
#
#  dis-simclr-project  → n1-standard-8 + V100   S5 SimCLR   (~6–10 h, ~$0.90/hr)
#  dis-biosite-project → n1-standard-8 + V100   S7 BioSite  (~8–14 h, ~$0.90/hr)
#  dis-perch-project   → n1-standard-4 + T4     S3 Perch    (~1–3 h,  ~$0.35/hr)
#
# Separate projects = independent billing, quota, and teardown.
# Shared GCS bucket (dis-bioacoustics) in dis-simclr-project; all three VMs
# read/write it via their storage-full scope.
#
# Repo: https://github.com/shans15/bioacoustics-research
#
# Prerequisites (run scripts/upload_to_gcs.sh first for SimCLR + BioSite data):
#   gs://dis-bioacoustics/spectrograms/   (17 GB shards)
#   gs://dis-bioacoustics/windows.parquet
#
# On Spot preemption the VM STOPs (not deletes). Re-run this script — the startup
# script auto-detects last.pt and passes --resume; training continues from last epoch.
#
# Usage:
#   # Set your three project IDs (create them in GCP Console first):
#   export PROJECT_SIMCLR=dis-simclr-project
#   export PROJECT_BIOSITE=dis-biosite-project
#   export PROJECT_PERCH=dis-perch-project
#   bash scripts/gce_train.sh
set -euo pipefail

# ---- Per-job project IDs (fill these in) ------------------------------------
PROJECT_SIMCLR="${PROJECT_SIMCLR:-dis-simclr-project}"
PROJECT_BIOSITE="${PROJECT_BIOSITE:-dis-biosite-project}"
PROJECT_PERCH="${PROJECT_PERCH:-dis-perch-project}"

ZONE="us-central1-a"
BUCKET="gs://dis-bioacoustics"           # lives in PROJECT_SIMCLR
REPO_URL="https://github.com/shans15/bioacoustics-research.git"
REPO_BRANCH="main"
IMAGE_PROJECT="deeplearning-platform-release"
DISK_SIZE="100GB"

for var in PROJECT_SIMCLR PROJECT_BIOSITE PROJECT_PERCH; do
  val="${!var}"
  if [[ "${val}" == *"-project" && "${val}" == dis-*-project ]]; then
    echo "WARNING: ${var}=${val} looks like the placeholder. Edit the values above or"
    echo "         set the env vars before running. Continuing anyway — gcloud will"
    echo "         error if the project does not exist."
  fi
done

# Enable required APIs in each project (idempotent — safe to re-run)
for proj in "${PROJECT_SIMCLR}" "${PROJECT_BIOSITE}" "${PROJECT_PERCH}"; do
  echo "Enabling Compute + Storage APIs in ${proj} ..."
  gcloud services enable compute.googleapis.com storage.googleapis.com \
    --project="${proj}" --quiet 2>/dev/null || true
done

# ---- Startup-script generator ------------------------------------------------
# $1 = job tag (simclr|biosite), $2 = training command (runs from repo root).
# Writes the script to a temp file and echoes its path.
gen_startup() {
  local job="$1"; local train_cmd="$2"
  local f; f="$(mktemp "/tmp/startup_${job}.XXXX.sh")"
  cat > "${f}" <<STARTUP
#!/usr/bin/env bash
# GCE startup-script for job: ${job}. Runs as root on first boot.
set -euo pipefail
exec > >(tee -a /var/log/training.log) 2>&1
echo "===== [${job}] startup \$(date -u) ====="

BUCKET="${BUCKET}"
JOB="${job}"

# Mirror the log to GCS every 30 s so you can watch progress without SSH.
( while true; do gsutil cp /var/log/training.log "\${BUCKET}/logs/\${JOB}.log" 2>/dev/null || true; sleep 30; done ) &
LOG_MIRROR_PID=\$!

# 1. Clone the repo and install the package (PyTorch + CUDA already on the image)
echo "[${job}] cloning repo ..."
rm -rf /opt/dis-bioacoustics
git clone --branch "${REPO_BRANCH}" --depth 1 "${REPO_URL}" /opt/dis-bioacoustics
cd /opt/dis-bioacoustics
echo "[${job}] pip install -e . ..."
pip install --quiet -e .

# 2. Stage data from GCS (spectrograms 17 GB + windows.parquet)
echo "[${job}] downloading spectrograms + windows.parquet from GCS ..."
mkdir -p /data/features/spectrograms /data/processed
gsutil -m rsync -r "\${BUCKET}/spectrograms" /data/features/spectrograms
gsutil cp "\${BUCKET}/windows.parquet" /data/processed/windows.parquet
export DIS_DATA_ROOT=/data

# 3. Train. Outputs land in /opt/dis-bioacoustics/outputs/runs/<ts>_<name>/
echo "[${job}] starting training ..."
set +e
${train_cmd}
TRAIN_RC=\$?
set -e
echo "[${job}] training exited rc=\${TRAIN_RC}"

# 4. Upload run dirs (checkpoints + resolved config) to GCS
echo "[${job}] uploading outputs/runs to GCS ..."
gsutil -m cp -r /opt/dis-bioacoustics/outputs/runs "\${BUCKET}/runs/" 2>/dev/null || true

# Final log flush
kill \${LOG_MIRROR_PID} 2>/dev/null || true
gsutil cp /var/log/training.log "\${BUCKET}/logs/\${JOB}.log" || true
echo "===== [${job}] done \$(date -u) rc=\${TRAIN_RC} — shutting down ====="

# 5. Stop the VM to end billing (STOP, not DELETE — safe for Spot restart/inspection)
shutdown -h now
STARTUP
  echo "${f}"
}

# ---- Training commands — auto-resume from last.pt if present (Spot preemption) -
# The startup script finds the most recent last.pt in outputs/runs/ (left over from
# a prior run on this VM) and passes --resume so training continues from that epoch.
# On a fresh VM there is no last.pt, so RESUME_FLAG is empty and training starts fresh.
S5_CMD='LAST=$(find /opt/dis-bioacoustics/outputs/runs -name "last.pt" 2>/dev/null | sort | tail -1); \
  python scripts/s5_train_simclr.py --config configs/train/simclr.yaml ${LAST:+--resume "$LAST"}'

S7_CMD='LAST=$(find /opt/dis-bioacoustics/outputs/runs -name "last.pt" 2>/dev/null | sort | tail -1); \
  python scripts/s7_train_biosite.py --config configs/train/biosite.yaml ${LAST:+--resume "$LAST"}'

# S3 Perch: runs on a smaller n1-standard-4 + T4 with TF image (needs TF/JAX for Perch).
# Perch streams audio from NOAA GCS — no spectrogram upload needed.
S3_CMD='python scripts/s3_embed_perch.py --mode gcs --batch-size 256 --gcs-workers 4'

STARTUP_S5="$(gen_startup simclr "${S5_CMD}")"
STARTUP_S7="$(gen_startup biosite "${S7_CMD}")"

# Perch startup is different: uses TF image, installs TF + perch extras, no spectrogram pull
gen_startup_perch() {
  local f; f="$(mktemp /tmp/startup_perch.XXXX.sh)"
  cat > "${f}" <<STARTUP
#!/usr/bin/env bash
set -euo pipefail
exec > >(tee -a /var/log/training.log) 2>&1
echo "===== [perch] startup \$(date -u) ====="

BUCKET="${BUCKET}"
( while true; do gsutil cp /var/log/training.log "\${BUCKET}/logs/perch.log" 2>/dev/null || true; sleep 30; done ) &

echo "[perch] cloning repo ..."
rm -rf /opt/dis-bioacoustics
git clone --branch "${REPO_BRANCH}" --depth 1 "${REPO_URL}" /opt/dis-bioacoustics
cd /opt/dis-bioacoustics
echo "[perch] pip install (with perch extras) ..."
pip install --quiet -e ".[perch]"

mkdir -p /data/embeddings /data/processed
gsutil cp "${BUCKET}/windows.parquet" /data/processed/windows.parquet
export DIS_DATA_ROOT=/data

echo "[perch] embedding with Perch 2.0 (GCS streaming) ..."
set +e
${S3_CMD}
RC=\$?
set -e
echo "[perch] embed exited rc=\${RC}"

gsutil -m cp -r /data/embeddings "\${BUCKET}/embeddings/" 2>/dev/null || true
kill %1 2>/dev/null || true
gsutil cp /var/log/training.log "\${BUCKET}/logs/perch.log" || true
echo "===== [perch] done \$(date -u) rc=\${RC} — shutting down ====="
shutdown -h now
STARTUP
  echo "${f}"
}

create_vm() {
  local name="$1"; local startup_file="$2"; local machine="$3"; local accel="$4"
  local img_family="$5"; local img_proj="$6"; local project="$7"
  echo "Creating ${name} in project ${project} ..."
  gcloud compute instances create "${name}" \
    --project="${project}" \
    --zone="${ZONE}" \
    --machine-type="${machine}" \
    --accelerator="${accel}" \
    --provisioning-model=SPOT \
    --instance-termination-action=STOP \
    --maintenance-policy=TERMINATE \
    --image-family="${img_family}" \
    --image-project="${img_proj}" \
    --boot-disk-size="${DISK_SIZE}" \
    --boot-disk-type=pd-ssd \
    --scopes=storage-full \
    --metadata="install-nvidia-driver=True" \
    --metadata-from-file="startup-script=${startup_file}"
}

STARTUP_S3="$(gen_startup_perch)"

# ---- Create all three VMs — one per project ----------------------------------
echo "=================================================================="
echo " Launching three Spot VMs in ${ZONE}"
echo "  dis-simclr  → ${PROJECT_SIMCLR}   n1-standard-8 + V100  (~6–10 h, ~\$0.90/hr)"
echo "  dis-biosite → ${PROJECT_BIOSITE}  n1-standard-8 + V100  (~8–14 h, ~\$0.90/hr)"
echo "  dis-perch   → ${PROJECT_PERCH}    n1-standard-4 + T4    (~1–3 h,  ~\$0.35/hr)"
echo "=================================================================="
create_vm "dis-simclr"  "${STARTUP_S5}" "n1-standard-8" "type=nvidia-tesla-v100,count=1" "${IMAGE_FAMILY}" "${IMAGE_PROJECT}" "${PROJECT_SIMCLR}"
create_vm "dis-biosite" "${STARTUP_S7}" "n1-standard-8" "type=nvidia-tesla-v100,count=1" "${IMAGE_FAMILY}" "${IMAGE_PROJECT}" "${PROJECT_BIOSITE}"
create_vm "dis-perch"   "${STARTUP_S3}" "n1-standard-4" "type=nvidia-tesla-t4,count=1"   "tf-latest-gpu"   "${IMAGE_PROJECT}" "${PROJECT_PERCH}"

echo ""
echo "All three VMs are booting. They self-terminate when done."
echo ""
echo "Watch logs (mirrored to GCS every 30 s):"
echo "  gsutil cat ${BUCKET}/logs/simclr.log  | tail -n 40"
echo "  gsutil cat ${BUCKET}/logs/biosite.log | tail -n 40"
echo "  gsutil cat ${BUCKET}/logs/perch.log   | tail -n 40"
echo ""
echo "Or SSH + tail:"
echo "  gcloud compute ssh dis-simclr  --zone=${ZONE} -- 'tail -f /var/log/training.log'"
echo "  gcloud compute ssh dis-biosite --zone=${ZONE} -- 'tail -f /var/log/training.log'"
echo "  gcloud compute ssh dis-perch   --zone=${ZONE} -- 'tail -f /var/log/training.log'"
echo ""
echo "On Spot preemption: VM STOPs (not deletes). Re-run this script to restart;"
echo "each startup script auto-detects last.pt and passes --resume automatically."
echo ""
echo "Checkpoints → ${BUCKET}/runs/   Embeddings → ${BUCKET}/embeddings/"
