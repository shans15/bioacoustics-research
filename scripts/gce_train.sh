#!/usr/bin/env bash
# =============================================================================
#  Launch GCE VMs for DIS bioacoustics training jobs.
# =============================================================================
#
#  Project:  dis-bioacoustics  (V100=1, T4=1, CPUS=200)
#  Bucket:   gs://dis-bioacoustics  (created by gcp_setup.sh)
#  Repo:     https://github.com/shans15/bioacoustics-research
#
#  QUOTA REALITY — what can run simultaneously in dis-bioacoustics today:
#    on-demand: 1×V100  +  1×T4  (different GPU pools → concurrent)
#    Spot:      BLOCKED (PREEMPTIBLE_CPUS=0 — request increase via gcp_setup.sh)
#
#  TWO-PHASE LAUNCH:
#    Phase 1 (now):              dis-perch (T4) + dis-simclr (V100) in parallel
#    Phase 2 (after simclr done):dis-biosite (V100)
#
#  Usage:
#    bash scripts/gce_train.sh --phase 1          # launch Perch + SimCLR
#    bash scripts/gce_train.sh --phase 2          # launch BioSite
#    bash scripts/gce_train.sh --phase 1 --spot   # Spot pricing (needs quota)
#
#  To use separate projects (requires GPU quota in each — see gcp_setup.sh):
#    export PROJECT_SIMCLR=dis-bioacoustics
#    export PROJECT_BIOSITE=dis-bio-biosite
#    export PROJECT_PERCH=dis-bio-perch
#    bash scripts/gce_train.sh --phase 1 --phase 2   # all three at once
# =============================================================================
set -euo pipefail

# ---- Config ------------------------------------------------------------------
PROJECT_SIMCLR="${PROJECT_SIMCLR:-dis-bioacoustics}"
PROJECT_BIOSITE="${PROJECT_BIOSITE:-dis-bioacoustics}"   # same project by default
PROJECT_PERCH="${PROJECT_PERCH:-dis-bioacoustics}"       # same project by default

ZONE="us-central1-a"
BUCKET="gs://dis-bioacoustics"
REPO_URL="https://github.com/shans15/bioacoustics-research.git"
REPO_BRANCH="main"
IMAGE_PROJECT="deeplearning-platform-release"
IMAGE_PYTORCH="pytorch-latest-gpu"    # CUDA + PyTorch pre-installed
IMAGE_TF="tf-latest-gpu"              # TF/JAX for Perch
DISK_SIZE="100GB"

# ---- Arg parsing -------------------------------------------------------------
PHASE=""
PROVISIONING="STANDARD"   # STANDARD = on-demand (works now); SPOT = cheaper but needs quota

for arg in "$@"; do
  case "${arg}" in
    --phase)   : ;;   # handled below with index
    --phase=1) PHASE="1" ;;
    --phase=2) PHASE="2" ;;
    --phase=12|--all) PHASE="12" ;;
    --spot)    PROVISIONING="SPOT" ;;
    1|2|12)    PHASE="${arg}" ;;
  esac
done

# Handle "--phase 1" (space-separated) by looking ahead
args=("$@")
for i in "${!args[@]}"; do
  if [[ "${args[$i]}" == "--phase" && $((i+1)) -lt ${#args[@]} ]]; then
    PHASE="${args[$((i+1))]}"
  fi
done

if [[ -z "${PHASE}" ]]; then
  echo "Usage: bash scripts/gce_train.sh --phase 1|2|12 [--spot]"
  echo ""
  echo "  --phase 1   Launch dis-perch (T4) + dis-simclr (V100) in parallel"
  echo "  --phase 2   Launch dis-biosite (V100)  [run after phase 1 finishes]"
  echo "  --phase 12  Launch all three            [requires V100=2 or separate projects]"
  echo "  --spot      Use Spot pricing (cheaper; needs PREEMPTIBLE_CPUS quota > 0)"
  echo ""
  echo "  Quota check:  bash scripts/gcp_setup.sh"
  exit 1
fi

if [[ "${PROVISIONING}" == "SPOT" ]]; then
  TERM_ACTION="--instance-termination-action=STOP"
  PROV_FLAG="--provisioning-model=SPOT"
else
  TERM_ACTION=""
  PROV_FLAG="--provisioning-model=STANDARD"
fi

# ---- Startup script generator ------------------------------------------------
# Args: $1=job_tag  $2=train_command  $3=image_family
gen_startup() {
  local job="$1"; local train_cmd="$2"; local img_family="$3"
  local f; f="$(mktemp "/tmp/startup_${job}.XXXX.sh")"
  cat > "${f}" <<STARTUP
#!/usr/bin/env bash
# GCE startup-script — job: ${job}. Runs as root on boot.
set -euo pipefail
exec > >(tee -a /var/log/training.log) 2>&1
echo "===== [${job}] startup \$(date -u) ====="
echo "===== provisioning: ${PROVISIONING} image: ${img_family} ====="

BUCKET="${BUCKET}"
JOB="${job}"

# Mirror log to GCS every 30 s so you can watch without SSH
( while true; do
    gsutil cp /var/log/training.log "\${BUCKET}/logs/\${JOB}.log" 2>/dev/null || true
    sleep 30
  done ) &
LOG_PID=\$!

# 1. Clone repo and install package
echo "[${job}] cloning https://github.com/shans15/bioacoustics-research ..."
rm -rf /opt/dis
git clone --branch "${REPO_BRANCH}" --depth 1 "${REPO_URL}" /opt/dis
cd /opt/dis

echo "[${job}] pip install ..."
pip install --quiet -e .

# 2. Stage data
echo "[${job}] staging data from GCS ..."
mkdir -p /data/features/spectrograms /data/processed /data/embeddings
gsutil -m rsync -r "\${BUCKET}/spectrograms" /data/features/spectrograms
gsutil cp "\${BUCKET}/windows.parquet" /data/processed/windows.parquet
export DIS_DATA_ROOT=/data

# 3. Train — auto-resume from last.pt if present (Spot preemption recovery)
LAST=\$(find /opt/dis/outputs/runs -name "last.pt" 2>/dev/null | sort | tail -1 || true)
RESUME_FLAG=\${LAST:+--resume "\${LAST}"}

echo "[${job}] starting: ${train_cmd} \${RESUME_FLAG:-}"
set +e
eval "${train_cmd} \${RESUME_FLAG:-}"
TRAIN_RC=\$?
set -e
echo "[${job}] training exited rc=\${TRAIN_RC}"

# 4. Upload outputs
echo "[${job}] uploading outputs to GCS ..."
gsutil -m cp -r /opt/dis/outputs/runs "\${BUCKET}/runs/" 2>/dev/null || true

# 5. Final log flush and shutdown
kill \${LOG_PID} 2>/dev/null || true
gsutil cp /var/log/training.log "\${BUCKET}/logs/\${JOB}.log" || true
echo "===== [${job}] done \$(date -u) rc=\${TRAIN_RC} — shutting down ====="
shutdown -h now
STARTUP
  echo "${f}"
}

# Perch: different install (TF/JAX), different data pull, no spectrogram cache
gen_startup_perch() {
  local f; f="$(mktemp /tmp/startup_perch.XXXX.sh)"
  cat > "${f}" <<STARTUP
#!/usr/bin/env bash
set -euo pipefail
exec > >(tee -a /var/log/training.log) 2>&1
echo "===== [perch] startup \$(date -u) ====="

BUCKET="${BUCKET}"

( while true; do
    gsutil cp /var/log/training.log "\${BUCKET}/logs/perch.log" 2>/dev/null || true
    sleep 30
  done ) &

echo "[perch] cloning repo ..."
rm -rf /opt/dis
git clone --branch "${REPO_BRANCH}" --depth 1 "${REPO_URL}" /opt/dis
cd /opt/dis

echo "[perch] pip install with perch extras ..."
pip install --quiet -e ".[perch]"

mkdir -p /data/embeddings /data/processed
gsutil cp "${BUCKET}/windows.parquet" /data/processed/windows.parquet
export DIS_DATA_ROOT=/data

echo "[perch] embedding (streams NOAA audio from GCS — no spectrogram upload needed) ..."
set +e
python scripts/s3_embed_perch.py \\
  --config configs/features.yaml \\
  --batch-size 256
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

# ---- VM creation helper ------------------------------------------------------
create_vm() {
  local name="$1"; local startup="$2"; local machine="$3"; local accel="$4"
  local img="$5"; local project="$6"

  echo ""
  echo "  Creating ${name} in project ${project} ..."
  echo "    machine=${machine}  accel=${accel}  image=${img}"
  echo "    provisioning=${PROVISIONING}"

  # shellcheck disable=SC2086
  gcloud compute instances create "${name}" \
    --project="${project}" \
    --zone="${ZONE}" \
    --machine-type="${machine}" \
    --accelerator="${accel}" \
    ${PROV_FLAG} \
    ${TERM_ACTION} \
    --maintenance-policy=TERMINATE \
    --image-family="${img}" \
    --image-project="${IMAGE_PROJECT}" \
    --boot-disk-size="${DISK_SIZE}" \
    --boot-disk-type=pd-ssd \
    --scopes=storage-full \
    --metadata="install-nvidia-driver=True" \
    --metadata-from-file="startup-script=${startup}"
  echo "  ${name} created."
}

# ---- Phase 1: Perch (T4) + SimCLR (V100) ------------------------------------
launch_phase1() {
  echo "=================================================================="
  echo " Phase 1: Perch (T4) + SimCLR (V100) — launching in parallel"
  echo "  T4   quota: 1  → Perch runs on T4"
  echo "  V100 quota: 1  → SimCLR runs on V100"
  echo "  Both fit simultaneously (different GPU pools)"
  echo "=================================================================="

  local S5_CMD="python scripts/s5_train_simclr.py --config configs/train/simclr.yaml"
  local S3_STARTUP; S3_STARTUP="$(gen_startup_perch)"
  local S5_STARTUP; S5_STARTUP="$(gen_startup simclr "${S5_CMD}" "${IMAGE_PYTORCH}")"

  create_vm "dis-perch"   "${S3_STARTUP}" "n1-standard-4" "type=nvidia-tesla-t4,count=1"   "${IMAGE_TF}"      "${PROJECT_PERCH}"
  create_vm "dis-simclr"  "${S5_STARTUP}" "n1-standard-8" "type=nvidia-tesla-v100,count=1" "${IMAGE_PYTORCH}" "${PROJECT_SIMCLR}"

  echo ""
  echo "Phase 1 VMs are booting. Watch logs:"
  echo "  gsutil cat ${BUCKET}/logs/perch.log  | tail -40"
  echo "  gsutil cat ${BUCKET}/logs/simclr.log | tail -40"
  echo ""
  echo "Or SSH:"
  echo "  gcloud compute ssh dis-perch  --zone=${ZONE} --project=${PROJECT_PERCH}  -- 'tail -f /var/log/training.log'"
  echo "  gcloud compute ssh dis-simclr --zone=${ZONE} --project=${PROJECT_SIMCLR} -- 'tail -f /var/log/training.log'"
  echo ""
  echo "When dis-simclr STOPS (STATUS=TERMINATED in 'gcloud compute instances list'),"
  echo "run Phase 2:  bash scripts/gce_train.sh --phase 2"
}

# ---- Phase 2: BioSite (V100) — after SimCLR frees the V100 ------------------
launch_phase2() {
  echo "=================================================================="
  echo " Phase 2: BioSite (V100) — SimCLR must have finished"
  echo "=================================================================="

  # Safety: check dis-simclr is TERMINATED before claiming the V100
  STATUS="$(gcloud compute instances describe dis-simclr \
    --zone="${ZONE}" --project="${PROJECT_SIMCLR}" \
    --format='value(status)' 2>/dev/null || echo "MISSING")"
  if [[ "${STATUS}" == "RUNNING" ]]; then
    echo ""
    warn() { echo "  ⚠ $*"; }
    warn "dis-simclr is still RUNNING. Wait for it to finish before Phase 2."
    warn "Check: gcloud compute instances list --zones=${ZONE} --project=${PROJECT_SIMCLR}"
    echo ""
    exit 1
  elif [[ "${STATUS}" == "TERMINATED" || "${STATUS}" == "MISSING" ]]; then
    echo "  dis-simclr status: ${STATUS} — V100 is free, launching BioSite."
  fi

  local S7_CMD="python scripts/s7_train_biosite.py --config configs/train/biosite.yaml"
  local S7_STARTUP; S7_STARTUP="$(gen_startup biosite "${S7_CMD}" "${IMAGE_PYTORCH}")"

  create_vm "dis-biosite" "${S7_STARTUP}" "n1-standard-8" "type=nvidia-tesla-v100,count=1" "${IMAGE_PYTORCH}" "${PROJECT_BIOSITE}"

  echo ""
  echo "Phase 2 VM is booting. Watch log:"
  echo "  gsutil cat ${BUCKET}/logs/biosite.log | tail -40"
  echo "  gcloud compute ssh dis-biosite --zone=${ZONE} --project=${PROJECT_BIOSITE} -- 'tail -f /var/log/training.log'"
}

# ---- Phase 1+2 together (requires V100=2 or separate projects) ---------------
launch_all() {
  echo "=================================================================="
  echo " Launching all three VMs simultaneously"
  echo " Requires: NVIDIA_V100_GPUS >= 2 OR separate projects with V100 quota"
  echo "  PROJECT_SIMCLR  = ${PROJECT_SIMCLR}"
  echo "  PROJECT_BIOSITE = ${PROJECT_BIOSITE}"
  echo "  PROJECT_PERCH   = ${PROJECT_PERCH}"
  echo "=================================================================="

  local S5_CMD="python scripts/s5_train_simclr.py --config configs/train/simclr.yaml"
  local S7_CMD="python scripts/s7_train_biosite.py --config configs/train/biosite.yaml"
  local S3_STARTUP; S3_STARTUP="$(gen_startup_perch)"
  local S5_STARTUP; S5_STARTUP="$(gen_startup simclr "${S5_CMD}" "${IMAGE_PYTORCH}")"
  local S7_STARTUP; S7_STARTUP="$(gen_startup biosite "${S7_CMD}" "${IMAGE_PYTORCH}")"

  create_vm "dis-perch"   "${S3_STARTUP}" "n1-standard-4" "type=nvidia-tesla-t4,count=1"   "${IMAGE_TF}"      "${PROJECT_PERCH}"
  create_vm "dis-simclr"  "${S5_STARTUP}" "n1-standard-8" "type=nvidia-tesla-v100,count=1" "${IMAGE_PYTORCH}" "${PROJECT_SIMCLR}"
  create_vm "dis-biosite" "${S7_STARTUP}" "n1-standard-8" "type=nvidia-tesla-v100,count=1" "${IMAGE_PYTORCH}" "${PROJECT_BIOSITE}"
}

# ---- Dispatch ----------------------------------------------------------------
echo ""
echo "  Project (SimCLR):  ${PROJECT_SIMCLR}"
echo "  Project (BioSite): ${PROJECT_BIOSITE}"
echo "  Project (Perch):   ${PROJECT_PERCH}"
echo "  Provisioning:      ${PROVISIONING}"
echo "  Bucket:            ${BUCKET}"
echo ""

case "${PHASE}" in
  1)  launch_phase1 ;;
  2)  launch_phase2 ;;
  12) launch_all ;;
  *)
    echo "Unknown phase '${PHASE}'. Use 1, 2, or 12."
    exit 1
    ;;
esac

echo ""
echo "Done. All outputs upload to ${BUCKET}/runs/ and ${BUCKET}/embeddings/ when complete."
echo "Retrieve with:  gsutil -m cp -r '${BUCKET}/runs/*' outputs/runs/"
