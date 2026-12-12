"""RunPod REST v2 pod launcher — exec-form start command, no shell re-parsing.

Why this exists: every GraphQL `dockerArgs` attempt failed because RunPod
tokenizes that single string without honoring shell quoting. REST v2
(POST https://api.runpod.io/v2/pods) accepts `entrypoint`/`cmd` as JSON
arrays (Docker exec form), so the bootstrap script is delivered verbatim.

Bootstrap chain:
  entrypoint=["bash","-c"] + cmd=[BOOTSTRAP]
  → decode GCP_KEY_B64 → pip install google-cloud-storage
  → download gs://dis-bioacoustics/repo.tar.gz (repo is private; no git clone)
  → extract to /workspace/dis → exec scripts/runpod_entry.sh (handles the rest:
    gcloud install, status markers, log mirroring, checkpoint sync, training).

Usage:
    python scripts/runpod_v2.py trial                  # cheap pod, writes status/TRIAL.OK to GCS
    python scripts/runpod_v2.py launch perch           # real job pod
    python scripts/runpod_v2.py status                 # list my pods
    python scripts/runpod_v2.py terminate <pod_id>
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import requests

API = "https://api.runpod.io/v2"
BUCKET = "dis-bioacoustics"
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"

CRED = Path.home() / ".runpod"
API_KEY = (CRED / "api_key").read_text().strip()
GCP_KEY_B64 = (CRED / "dis-runpod-key.b64").read_text().strip()
KAGGLE_TOKEN_PATH = Path.home() / ".kaggle" / "access_token"

HEADERS = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

GPU_PREFERENCE = [
    "NVIDIA GeForce RTX 3090",
    "NVIDIA RTX A5000",
    "NVIDIA RTX A4500",
    "NVIDIA GeForce RTX 3090 Ti",
    "NVIDIA GeForce RTX 4090",
]

# Self-contained: must not depend on anything in the (not yet present) repo.
BOOTSTRAP = """set -e
echo "=== bootstrap $(date -u) JOB=${JOB:-unset} ==="
echo "$GCP_KEY_B64" | base64 -d > /gcp.json
export GOOGLE_APPLICATION_CREDENTIALS=/gcp.json
pip install -q google-cloud-storage
python - <<'PYEOF'
from google.cloud import storage
import os
# repo-v6.tar.gz: fix futures-dict memory leak + TF memory growth (perch OOM fix)
storage.Client().bucket("dis-bioacoustics").blob("repo-v6.tar.gz").download_to_filename("/tmp/repo.tar.gz")
sz = os.path.getsize("/tmp/repo.tar.gz")
assert sz > 400000, f"tarball too small ({sz} bytes) — wrong version"
print(f"repo-v6.tar.gz downloaded ({sz} bytes) OK")
PYEOF
mkdir -p /workspace/dis
tar xzf /tmp/repo.tar.gz -C /workspace/dis
cd /workspace/dis
exec bash scripts/runpod_entry.sh
"""

TRIAL_CMD = """set -e
echo "=== trial bootstrap $(date -u) ==="
echo "$GCP_KEY_B64" | base64 -d > /gcp.json
export GOOGLE_APPLICATION_CREDENTIALS=/gcp.json
pip install -q google-cloud-storage
python - <<'PYEOF'
from google.cloud import storage
storage.Client().bucket("dis-bioacoustics").blob("status/TRIAL.OK").upload_from_string("exec-form cmd works")
print("marker written")
PYEOF
sleep 1800
"""


def create_pod(name: str, cmd: str, env: dict[str, str], gpu: str, disk: int = 60) -> dict:
    # cloudType is NOT an accepted input field (REST v2 returns it as "cloud",
    # but setting it on input causes 422. Omit it; RunPod picks the cloud tier.
    body = {
        "name": name,
        "image": IMAGE,
        "gpu": {"id": gpu, "count": 1},
        "disk": disk,
        "entrypoint": ["bash", "-c"],
        "cmd": [cmd],
        "env": env,
    }
    r = requests.post(f"{API}/pods", headers=HEADERS, json=body, timeout=60)
    if r.status_code >= 400:
        raise RuntimeError(f"{r.status_code}: {r.text[:500]}")
    return r.json()


def create_with_fallback(name: str, cmd: str, env: dict[str, str]) -> dict:
    last_err: Exception | None = None
    for gpu in GPU_PREFERENCE:
        print(f"trying {gpu} ...", flush=True)
        try:
            pod = create_pod(name, cmd, env, gpu)
            print(f"CREATED {name}: {json.dumps(pod, indent=2)[:400]}")
            return pod
        except Exception as e:  # availability errors → next GPU
            last_err = e
            print(f"  failed: {e}")
    raise SystemExit(f"No GPU available for {name}: {last_err}")


def main() -> None:
    action = sys.argv[1] if len(sys.argv) > 1 else "status"

    if action == "status":
        r = requests.get(f"{API}/pods", headers=HEADERS, timeout=30)
        print(json.dumps(r.json(), indent=2))

    elif action == "terminate":
        pod_id = sys.argv[2]
        r = requests.delete(f"{API}/pods/{pod_id}", headers=HEADERS, timeout=30)
        print(r.status_code, r.text[:200])

    elif action == "trial":
        env = {"GCP_KEY_B64": GCP_KEY_B64}
        pod = create_with_fallback("dis-trial", TRIAL_CMD, env)
        pod_id = pod.get("id") or pod.get("podId")
        print(f"\nTrial pod {pod_id} created. Poll for the marker:")
        print("  gcloud storage ls gs://dis-bioacoustics/status/TRIAL.OK")
        print(f"Then: python scripts/runpod_v2.py terminate {pod_id}")

    elif action == "launch":
        job = sys.argv[2]
        assert job in ("simclr", "biosite", "perch")
        env = {"JOB": job, "GCP_KEY_B64": GCP_KEY_B64}
        if job == "perch":
            env["KAGGLE_API_TOKEN"] = KAGGLE_TOKEN_PATH.read_text().strip()
        pod = create_with_fallback(f"dis-{job}", BOOTSTRAP, env)
        pod_id = pod.get("id") or pod.get("podId")
        ids_file = CRED / "dis_pods.json"
        ids = json.loads(ids_file.read_text()) if ids_file.exists() else {}
        ids[job] = {"id": pod_id, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        ids_file.write_text(json.dumps(ids, indent=2))
        print(f"\nPod id saved to {ids_file}. Watch:")
        print(f"  gcloud storage ls gs://{BUCKET}/status/")
        print(f"  gcloud storage cat gs://{BUCKET}/logs/{job}.log | tail -30")

    else:
        raise SystemExit(f"unknown action {action}")


if __name__ == "__main__":
    main()
