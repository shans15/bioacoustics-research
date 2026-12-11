#!/usr/bin/env bash
# ============================================================================
#  TONIGHT'S PLAN — three jobs in parallel, paper deadline Sat 2026-12-13.
# ============================================================================
#  Read this top-to-bottom. It is a RUNBOOK: the commands are grouped by phase
#  with estimated times + costs. You can copy-paste section by section, or set
#  RUN=1 to execute the local-Mac phases (upload + VM creation) straight through.
#
#  Jobs:
#    S3  Perch baseline      -> Kaggle free T4   (manual: notebooks/04_perch_kaggle.ipynb)
#    S5  SimCLR training      -> GCE V100 Spot    (dis-simclr)
#    S7  BioSite training     -> GCE V100 Spot    (dis-biosite)
#
#  Total GCP cost estimate: ~$15–30 (two V100 Spot VMs for ~6–14 h each).
#  Kaggle T4 is free.
# ============================================================================
set -euo pipefail

BUCKET="gs://dis-bioacoustics"
ZONE="us-central1-a"
# Three separate projects — set these env vars before running:
#   export PROJECT_SIMCLR=dis-simclr-project
#   export PROJECT_BIOSITE=dis-biosite-project
#   export PROJECT_PERCH=dis-perch-project
PROJECT_SIMCLR="${PROJECT_SIMCLR:-dis-simclr-project}"
PROJECT_BIOSITE="${PROJECT_BIOSITE:-dis-biosite-project}"
PROJECT_PERCH="${PROJECT_PERCH:-dis-perch-project}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN="${RUN:-0}"   # set RUN=1 to actually execute phases 1–2; default is dry print

run() { echo "+ $*"; if [[ "${RUN}" == "1" ]]; then "$@"; fi; }

cat <<'BANNER'
============================================================================
 PHASE 0 — one-time prerequisites (do these once per project)
============================================================================
  gcloud auth login
  # Create the three projects in GCP Console, then:
  export PROJECT_SIMCLR=<your-simclr-project-id>
  export PROJECT_BIOSITE=<your-biosite-project-id>
  export PROJECT_PERCH=<your-perch-project-id>
  # gce_train.sh will enable APIs and create VMs in each project automatically.
  # The GCS bucket lives in PROJECT_SIMCLR; all three VMs share it via storage-full scope.
----------------------------------------------------------------------------
BANNER

# ----------------------------------------------------------------------------
echo ""
echo "### SECTION 1 — Upload data to GCS (run from local Mac)  [~15–40 min]"
echo "### Cost: GCS storage ~\$0.40/mo for 17 GB; ingress free."
echo "----------------------------------------------------------------------------"
#  Uploads spectrograms (17 GB) + windows.parquet. Idempotent (rsync) — safe to
#  re-run. S3/Perch needs none of this (it streams from NOAA GCS).
run bash "${REPO_ROOT}/scripts/upload_to_gcs.sh"

# ----------------------------------------------------------------------------
echo ""
echo "### SECTION 2 — Launch both GCE V100 Spot VMs (run from local Mac)  [~2 min to create]"
echo "### Cost: n1-standard-8 + 1xV100 Spot ~\$0.90/hr/VM -> ~\$6–13 per VM per run."
echo "----------------------------------------------------------------------------"
#  Creates dis-simclr (S5) and dis-biosite (S7). Each self-installs, pulls data
#  from GCS, trains, uploads outputs/runs to GCS, then shuts itself down.
#  (Edit REPO_URL in gce_train.sh first.)
run env YOUR_PROJECT_ID="${PROJECT}" bash "${REPO_ROOT}/scripts/gce_train.sh"

echo ""
echo "### SECTION 2b — Start S3 (Perch) on Kaggle — MANUAL"
echo "----------------------------------------------------------------------------"
cat <<'KAGGLE'
  1. Open https://www.kaggle.com/code  -> New Notebook -> File -> Upload Notebook
  2. Upload notebooks/04_perch_kaggle.ipynb
  3. Settings: Accelerator = GPU T4 x1, Internet = On
  4. Edit the git clone URL cell to your repo, then Run All.
  5. When done, download perch.npz from the Output tab.
  Time: ~1–3 h on T4 (streaming audio is the bottleneck). Free.
KAGGLE

# ----------------------------------------------------------------------------
echo ""
echo "### SECTION 3 — Monitor the jobs (run anytime, from local Mac)"
echo "----------------------------------------------------------------------------"
cat <<MON
  # Logs are mirrored to GCS every 30 s — no SSH needed:
  gsutil cat ${BUCKET}/logs/simclr.log  | tail -n 40
  gsutil cat ${BUCKET}/logs/biosite.log | tail -n 40

  # Or tail the live log over SSH:
  gcloud compute ssh dis-simclr  --zone=${ZONE} -- 'tail -f /var/log/training.log'
  gcloud compute ssh dis-biosite --zone=${ZONE} -- 'tail -f /var/log/training.log'

  # Are the VMs still up? (they STOP themselves when finished or if preempted)
  gcloud compute instances list --zones=${ZONE}

  # Look for the kNN-monitor lines rising over epochs (the Stage 5/7 gate).
MON

# ----------------------------------------------------------------------------
echo ""
echo "### SECTION 4 — Retrieve results when done (run from local Mac)"
echo "----------------------------------------------------------------------------"
cat <<RETR
  # Pull all run dirs (checkpoints + resolved configs) from GCS:
  mkdir -p ${REPO_ROOT}/outputs/runs
  gsutil -m cp -r "${BUCKET}/runs/*" ${REPO_ROOT}/outputs/runs/

  # Identify the newest SimCLR / BioSite run dirs:
  ls -dt ${REPO_ROOT}/outputs/runs/*_simclr  | head -1
  ls -dt ${REPO_ROOT}/outputs/runs/*_biosite | head -1

  # Perch: download perch.npz from the Kaggle Output tab into:
  #   ${REPO_ROOT}/data/embeddings/perch.npz

  # Clean up the VMs if they didn't already self-delete (they only STOP):
  gcloud compute instances delete dis-simclr  --zone=${ZONE} --project=${PROJECT_SIMCLR}  --quiet
  gcloud compute instances delete dis-biosite --zone=${ZONE} --project=${PROJECT_BIOSITE} --quiet
  gcloud compute instances delete dis-perch   --zone=${ZONE} --project=${PROJECT_PERCH}   --quiet
RETR

# ----------------------------------------------------------------------------
echo ""
echo "### SECTION 5 — Embed + evaluate each encoder (run from local Mac, on MPS)"
echo "----------------------------------------------------------------------------"
cat <<EVAL
  # Set these to the pulled run dirs (bash picks the newest automatically):
  SIMCLR_RUN=\$(ls -dt ${REPO_ROOT}/outputs/runs/*_simclr  | head -1)
  BIOSITE_RUN=\$(ls -dt ${REPO_ROOT}/outputs/runs/*_biosite | head -1)

  # --- S3 Perch (already an embeddings file; evaluate directly) ---
  python scripts/evaluate.py --config configs/eval.yaml \\
      --embeddings data/embeddings/perch.npz --name perch --site-correction

  # --- S5 SimCLR: checkpoint -> embeddings -> evaluate ---
  python scripts/embed.py \\
      --checkpoint "\${SIMCLR_RUN}/best.pt" \\
      --config     "\${SIMCLR_RUN}/config.resolved.yaml" \\
      --name simclr
  python scripts/evaluate.py --config configs/eval.yaml \\
      --embeddings data/embeddings/simclr.npz --name simclr

  # --- S7 BioSite: checkpoint -> TWO embeddings (_bio/_site) -> evaluate each ---
  python scripts/embed.py \\
      --checkpoint "\${BIOSITE_RUN}/best.pt" \\
      --config     "\${BIOSITE_RUN}/config.resolved.yaml" \\
      --name biosite
  python scripts/evaluate.py --config configs/eval.yaml \\
      --embeddings data/embeddings/biosite_bio.npz  --name biosite_bio
  python scripts/evaluate.py --config configs/eval.yaml \\
      --embeddings data/embeddings/biosite_site.npz --name biosite_site

  # All rows are appended to outputs/results/summary.md — that is the paper table.
  # NOTE: only Perch gets --site-correction (it has no learned site invariance).
EVAL

echo ""
echo "Done printing runbook. Re-run with RUN=1 to execute Sections 1–2 (local phases)."
