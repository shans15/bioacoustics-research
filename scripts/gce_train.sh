#!/usr/bin/env bash
# Create TWO V100 Spot VMs that train S5 (SimCLR) and S7 (BioSite) in parallel.
#
# Each VM boots the Deep Learning PyTorch image (CUDA + PyTorch preinstalled),
# runs a startup-script that: clones the repo, installs deps, pulls spectrograms
# + windows.parquet from GCS, trains, then uploads the run dir back to GCS and
# shuts itself down to stop billing.
#
# Prerequisites (run scripts/upload_to_gcs.sh first):
#   gs://dis-bioacoustics/spectrograms/   (17 GB shards)
#   gs://dis-bioacoustics/windows.parquet
#
# The startup-script runs as ROOT. Repo is cloned to /opt/dis-bioacoustics.
# Data is staged under /data. Logs stream to /var/log/training.log and are also
# mirrored to gs://dis-bioacoustics/logs/<job>.log while running.
#
# Spot VMs can be preempted. On preemption the VM STOPS (not deletes), so you can
# restart it; but training restarts from scratch (no mid-run checkpoint resume).
# V100 Spot in us-central1-a is usually reliable for a few-hour run.
#
# Estimated time:  S5 ~6–10 h, S7 ~8–14 h on one V100 (150 epochs each).
# Estimated cost:  n1-standard-8 + 1×V100 Spot ≈ $0.90/hr → ~$6–13 per VM per run.
#
# Usage (from repo root, on the local Mac):
#   export YOUR_PROJECT_ID=my-gcp-project      # or edit PROJECT below
#   bash scripts/gce_train.sh
set -euo pipefail

# ---- Config ------------------------------------------------------------------
PROJECT="${YOUR_PROJECT_ID:-YOUR_PROJECT_ID}"
ZONE="us-central1-a"                 # good V100 availability
BUCKET="gs://dis-bioacoustics"
REPO_URL="https://github.com/YOUR_GITHUB_USER/dis-bioacoustics.git"   # <-- replace
REPO_BRANCH="main"
MACHINE_TYPE="n1-standard-8"
IMAGE_FAMILY="pytorch-latest-gpu"
IMAGE_PROJECT="deeplearning-platform-release"
DISK_SIZE="100GB"

if [[ "${PROJECT}" == "YOUR_PROJECT_ID" ]]; then
  echo "ERROR: set YOUR_PROJECT_ID env var or edit PROJECT in this script." >&2
  exit 1
fi
gcloud config set project "${PROJECT}" >/dev/null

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

# ---- Training commands (run from /opt/dis-bioacoustics, DIS_DATA_ROOT=/data) -
S5_CMD='python scripts/s5_train_simclr.py --config configs/train/simclr.yaml'
S7_CMD='python scripts/s7_train_biosite.py --config configs/train/biosite.yaml'

STARTUP_S5="$(gen_startup simclr "${S5_CMD}")"
STARTUP_S7="$(gen_startup biosite "${S7_CMD}")"

create_vm() {
  local name="$1"; local startup_file="$2"
  echo "Creating ${name} ..."
  gcloud compute instances create "${name}" \
    --zone="${ZONE}" \
    --machine-type="${MACHINE_TYPE}" \
    --accelerator="type=nvidia-tesla-v100,count=1" \
    --provisioning-model=SPOT \
    --instance-termination-action=STOP \
    --maintenance-policy=TERMINATE \
    --image-family="${IMAGE_FAMILY}" \
    --image-project="${IMAGE_PROJECT}" \
    --boot-disk-size="${DISK_SIZE}" \
    --boot-disk-type=pd-ssd \
    --scopes=storage-full \
    --metadata="install-nvidia-driver=True" \
    --metadata-from-file="startup-script=${startup_file}"
}

# ---- Create both VMs ---------------------------------------------------------
echo "=================================================================="
echo " Launching two V100 Spot VMs in ${ZONE} (project ${PROJECT})"
echo "=================================================================="
create_vm "dis-simclr" "${STARTUP_S5}"
create_vm "dis-biosite" "${STARTUP_S7}"

echo ""
echo "Both VMs are booting. They will self-terminate when training finishes."
echo ""
echo "Watch progress (log is mirrored to GCS every 30 s):"
echo "  gsutil cat ${BUCKET}/logs/simclr.log  | tail -n 40"
echo "  gsutil cat ${BUCKET}/logs/biosite.log | tail -n 40"
echo ""
echo "Or SSH + tail the live log:"
echo "  gcloud compute ssh dis-simclr  --zone=${ZONE} -- 'tail -f /var/log/training.log'"
echo "  gcloud compute ssh dis-biosite --zone=${ZONE} -- 'tail -f /var/log/training.log'"
echo ""
echo "Checkpoints land in ${BUCKET}/runs/ when each job completes."
