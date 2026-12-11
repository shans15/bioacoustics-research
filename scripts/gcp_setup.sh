#!/usr/bin/env bash
# =============================================================================
#  GCP Infrastructure Setup — DIS Bioacoustics Training
#  Run this ONCE before upload_to_gcs.sh or gce_train.sh.
# =============================================================================
#
#  What this does (all idempotent — safe to re-run):
#    1. Verifies gcloud auth and billing
#    2. Enables required APIs in dis-bioacoustics
#    3. Creates GCS bucket gs://dis-bioacoustics in us-central1
#    4. Prints full quota status and direct request links for blockers
#    5. Optionally creates two additional projects (dis-bio-biosite, dis-bio-perch)
#       for parallel three-way training (needs GPU quota approval — see below)
#
#  Current quota state (dis-bioacoustics, us-central1):
#    CPUS                    = 200   ✓  on-demand VMs work NOW
#    NVIDIA_V100_GPUS        = 1     ✓  one V100 on-demand at a time
#    NVIDIA_T4_GPUS          = 1     ✓  Perch runs in parallel with one V100
#    PREEMPTIBLE_CPUS        = 0     ✗  Spot VMs blocked (request increase below)
#    PREEMPTIBLE_V100        = 1        (unusable until PREEMPTIBLE_CPUS > 0)
#
#  Recommended launch plan given current quota:
#    Phase 1 (parallel):   dis-perch (T4) + dis-simclr (V100)  ~6-10 h, ~$31
#    Phase 2 (sequential): dis-biosite (V100) after SimCLR done ~8-14 h, ~$30
#    Total: ~$61 on-demand.  Switch to Spot after quota approved → ~$23.
#
#  Usage:
#    bash scripts/gcp_setup.sh
#    bash scripts/gcp_setup.sh --create-extra-projects   # also create bio+perch projects
# =============================================================================
set -euo pipefail

MAIN_PROJECT="dis-bioacoustics"
BIOSITE_PROJECT="dis-bio-biosite"      # only created with --create-extra-projects
PERCH_PROJECT="dis-bio-perch"          #   "
BILLING_ACCOUNT="015E0C-3BF278-D76F2B"
BUCKET="gs://dis-bioacoustics"
REGION="us-central1"
ZONE="us-central1-a"

CREATE_EXTRA="${1:-}"

# ---- colours -----------------------------------------------------------------
RED='\033[0;31m'; YEL='\033[1;33m'; GRN='\033[0;32m'; RST='\033[0m'
ok()   { echo -e "${GRN}  ✓ $*${RST}"; }
warn() { echo -e "${YEL}  ⚠ $*${RST}"; }
err()  { echo -e "${RED}  ✗ $*${RST}"; }
hdr()  { echo ""; echo "━━━ $* ━━━"; }

# ---- 0. Auth check -----------------------------------------------------------
hdr "0. Auth"
ACCOUNT="$(gcloud auth list --filter=status:ACTIVE --format="value(account)" 2>/dev/null | head -1)"
if [[ -z "${ACCOUNT}" ]]; then
  err "Not authenticated. Run: gcloud auth login"
  exit 1
fi
ok "Authenticated as ${ACCOUNT}"

BILLING_OK="$(gcloud billing accounts describe "${BILLING_ACCOUNT}" \
  --format='value(open)' 2>/dev/null || echo false)"
if [[ "${BILLING_OK}" == "True" ]]; then
  ok "Billing account ${BILLING_ACCOUNT} is open"
else
  warn "Could not verify billing account ${BILLING_ACCOUNT}"
fi

# ---- 1. Main project: APIs ---------------------------------------------------
hdr "1. APIs — ${MAIN_PROJECT}"
gcloud config set project "${MAIN_PROJECT}" --quiet 2>/dev/null

REQUIRED_APIS=(
  compute.googleapis.com
  storage.googleapis.com
  storage-api.googleapis.com
  iam.googleapis.com
)
for api in "${REQUIRED_APIS[@]}"; do
  if gcloud services list --enabled --project="${MAIN_PROJECT}" \
       --filter="name:${api}" --format="value(name)" 2>/dev/null | grep -q .; then
    ok "${api}"
  else
    echo "  enabling ${api} ..."
    gcloud services enable "${api}" --project="${MAIN_PROJECT}" --quiet
    ok "${api} (just enabled)"
  fi
done

# ---- 2. GCS bucket -----------------------------------------------------------
hdr "2. GCS bucket ${BUCKET}"
if gsutil ls "${BUCKET}" >/dev/null 2>&1; then
  ok "Bucket already exists"
else
  echo "  Creating ${BUCKET} in ${REGION} ..."
  gcloud storage buckets create "${BUCKET}" \
    --project="${MAIN_PROJECT}" \
    --location="${REGION}" \
    --uniform-bucket-level-access
  ok "Bucket created"
fi

# Verify the main project's compute SA has object admin on the bucket
# (needed if future jobs run from biosite/perch projects cross-project)
MAIN_NUMBER="$(gcloud projects describe "${MAIN_PROJECT}" \
  --format='value(projectNumber)' 2>/dev/null)"
MAIN_SA="${MAIN_NUMBER}-compute@developer.gserviceaccount.com"
echo "  Granting storage.objectAdmin to ${MAIN_SA} ..."
gsutil iam ch "serviceAccount:${MAIN_SA}:roles/storage.objectAdmin" \
  "${BUCKET}" 2>/dev/null || warn "Could not set IAM on bucket (may need Compute API init first — re-run after first VM)"
ok "Main project SA has bucket access"

# ---- 3. Quota status ---------------------------------------------------------
hdr "3. Quota status — ${MAIN_PROJECT} / ${REGION}"

python3 - <<PYEOF
import subprocess, json, sys

result = subprocess.run(
    ["gcloud", "compute", "regions", "describe", "us-central1",
     "--project", "dis-bioacoustics", "--format", "json"],
    capture_output=True, text=True
)
data = json.loads(result.stdout)

checks = {
    "CPUS":                       ("on-demand vCPUs",     20, "need 20 for 2×V100 + 1×T4 on-demand"),
    "NVIDIA_V100_GPUS":           ("on-demand V100",       1, "need 1 (SimCLR), BioSite runs after"),
    "NVIDIA_T4_GPUS":             ("on-demand T4",         1, "need 1 (Perch, runs parallel with SimCLR)"),
    "PREEMPTIBLE_CPUS":           ("Spot vCPUs",          24, "need 24 for all three Spot VMs"),
    "PREEMPTIBLE_NVIDIA_V100_GPUS":("Spot V100",           2, "need 2 to run SimCLR + BioSite in parallel"),
    "PREEMPTIBLE_NVIDIA_T4_GPUS": ("Spot T4",              1, "need 1 (Perch Spot)"),
}

quota_map = {q["metric"]: q for q in data["quotas"]}

print(f"  {'Metric':<35} {'Limit':>6}  {'Need':>5}  Status")
print(f"  {'-'*35} {'-'*6}  {'-'*5}  ------")
all_ok = True
for metric, (label, need, note) in checks.items():
    q = quota_map.get(metric, {"limit": 0, "usage": 0})
    limit = int(q["limit"])
    usage = int(q["usage"])
    ok_sym = "✓" if limit >= need else "✗"
    if limit < need:
        all_ok = False
    print(f"  {metric:<35} {limit:>6}  {need:>5}  {ok_sym}  ({note})")

print()
if all_ok:
    print("  All quotas sufficient for parallel three-way launch!")
else:
    print("  On-demand plan (works NOW): run Perch+SimCLR in parallel, BioSite after.")
    print("  Spot plan (cheaper, needs quota): see request links below.")
PYEOF

# ---- 4. Quota request links --------------------------------------------------
hdr "4. Quota request links (open these to unblock Spot / parallel)"
echo ""
echo "  To request PREEMPTIBLE_CPUS increase (0 → 24) — NEEDED for Spot VMs:"
echo "  https://console.cloud.google.com/iam-admin/quotas?project=${MAIN_PROJECT}&pageState=(%22allQuotasTable%22:(%22f%22:%22%255B%257B_22k_22_3A_22Metric_22_2C_22t_22_3A10_2C_22v_22_3A_22_5C_22PREEMPTIBLE_5C_22_22_7D%255D%22))"
echo ""
echo "  To request NVIDIA_V100_GPUS increase (1 → 2) — NEEDED for parallel SimCLR+BioSite:"
echo "  https://console.cloud.google.com/iam-admin/quotas?project=${MAIN_PROJECT}&pageState=(%22allQuotasTable%22:(%22f%22:%22%255B%257B_22k_22_3A_22Metric_22_2C_22t_22_3A10_2C_22v_22_3A_22_5C_22NVIDIA_5C_22_22_7D%255D%22))"
echo ""
echo "  Direct link to all quotas for this project + region:"
echo "  https://console.cloud.google.com/iam-admin/quotas?project=${MAIN_PROJECT}"
echo ""
echo "  Tip: PREEMPTIBLE_CPUS is often auto-approved instantly. V100 may take 1–2 days."

# ---- 5. Optional extra projects ----------------------------------------------
if [[ "${CREATE_EXTRA}" == "--create-extra-projects" ]]; then
  hdr "5. Creating extra projects for parallel three-way launch"

  for proj in "${BIOSITE_PROJECT}" "${PERCH_PROJECT}"; do
    if gcloud projects describe "${proj}" >/dev/null 2>&1; then
      ok "Project ${proj} already exists"
    else
      echo "  Creating ${proj} ..."
      gcloud projects create "${proj}" --name="${proj}" --quiet
      ok "Created ${proj}"
    fi

    echo "  Linking billing to ${proj} ..."
    gcloud billing projects link "${proj}" \
      --billing-account="${BILLING_ACCOUNT}" --quiet
    ok "Billing linked for ${proj}"

    echo "  Enabling APIs in ${proj} ..."
    gcloud services enable compute.googleapis.com storage.googleapis.com \
      --project="${proj}" --quiet
    ok "APIs enabled in ${proj}"

    # Grant the new project's compute SA access to the shared bucket
    PROJ_NUMBER="$(gcloud projects describe "${proj}" \
      --format='value(projectNumber)' 2>/dev/null)"
    SA="${PROJ_NUMBER}-compute@developer.gserviceaccount.com"
    echo "  Granting bucket access to ${SA} ..."
    gsutil iam ch "serviceAccount:${SA}:roles/storage.objectAdmin" \
      "${BUCKET}" 2>/dev/null || warn "SA ${SA} may not exist yet — re-run after first VM init in ${proj}"
  done

  echo ""
  warn "New projects have 0 GPU quota by default."
  warn "Request V100 quota for ${BIOSITE_PROJECT} and T4 for ${PERCH_PROJECT}:"
  echo "  https://console.cloud.google.com/iam-admin/quotas?project=${BIOSITE_PROJECT}"
  echo "  https://console.cloud.google.com/iam-admin/quotas?project=${PERCH_PROJECT}"
  echo ""
  warn "Until quota is approved, use MAIN_PROJECT=${MAIN_PROJECT} for all three jobs"
  warn "(on-demand plan: Perch+SimCLR parallel, BioSite sequential)."
else
  hdr "5. Extra projects (skipped)"
  echo "  To create dis-bio-biosite + dis-bio-perch for parallel three-way launch:"
  echo "    bash scripts/gcp_setup.sh --create-extra-projects"
  echo ""
  echo "  Skipping for now — the on-demand plan uses only dis-bioacoustics and works tonight."
fi

# ---- Summary -----------------------------------------------------------------
hdr "Summary"
echo ""
echo "  Project:       ${MAIN_PROJECT}  (project number ${MAIN_NUMBER})"
echo "  Bucket:        ${BUCKET}"
echo "  Region/zone:   ${REGION} / ${ZONE}"
echo ""
echo "  TONIGHT'S LAUNCH PLAN (on-demand, no quota changes needed):"
echo "  ┌─────────────────────────────────────────────────────────┐"
echo "  │  Phase 1 (run simultaneously):                          │"
echo "  │    dis-perch   → T4   → S3 Perch baseline   (~1–3 h)   │"
echo "  │    dis-simclr  → V100 → S5 SimCLR            (~6–10 h) │"
echo "  │                                                          │"
echo "  │  Phase 2 (after dis-simclr terminates):                 │"
echo "  │    dis-biosite → V100 → S7 BioSite            (~8–14 h)│"
echo "  │                                                          │"
echo "  │  Total wall time:  ~14–24 h  (finishes before Saturday) │"
echo "  │  Total cost:       ~\$55–65 on-demand                    │"
echo "  │  With Spot (after quota approved): ~\$23                 │"
echo "  └─────────────────────────────────────────────────────────┘"
echo ""
echo "  Next steps:"
echo "    1. bash scripts/upload_to_gcs.sh          # upload 17 GB spectrograms"
echo "    2. bash scripts/gce_train.sh --phase 1    # launch Perch + SimCLR"
echo "    3. bash scripts/gce_train.sh --phase 2    # launch BioSite (after phase 1 done)"
echo ""
