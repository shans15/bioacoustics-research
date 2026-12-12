"""Create RunPod training pods for SimCLR, BioSite, and Perch jobs.

Usage:
    python scripts/runpod_launch.py --jobs simclr perch     # phase 1
    python scripts/runpod_launch.py --jobs biosite           # phase 2 (after phase 1 starts)
    python scripts/runpod_launch.py --jobs simclr biosite perch   # all at once

Credentials are read from files, never printed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
API_URL = "https://api.runpod.io/graphql"
REPO_URL = "https://github.com/shans15/bioacoustics-research.git"
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"

# GPUs with ≥16 GB VRAM, in cost order. More options = better availability.
GPU_PREFERENCE = [
    "NVIDIA RTX A5000",             # $0.16/hr, 24 GB — preferred
    "NVIDIA RTX A4000",             # $0.17/hr, 16 GB — fine for our batch sizes
    "NVIDIA RTX A4500",             # $0.19/hr, 20 GB
    "NVIDIA GeForce RTX 3090",      # $0.22/hr, 24 GB
    "NVIDIA GeForce RTX 3090 Ti",   # $0.27/hr, 24 GB
    "NVIDIA GeForce RTX 4080",      # $0.27/hr, 16 GB
    "NVIDIA GeForce RTX 4090",      # $0.34/hr, 24 GB
]

CONTAINER_DISK_GB = 60
# Don't over-constrain host — Community Cloud allocates what's available
MIN_VCPU = 2
MIN_MEMORY_GB = 15

CRED_DIR = Path.home() / ".runpod"
GCP_KEY_B64_PATH = CRED_DIR / "dis-runpod-key.b64"
KAGGLE_TOKEN_PATH = Path.home() / ".kaggle" / "access_token"
API_KEY_PATH = CRED_DIR / "api_key"
POD_ID_FILE = CRED_DIR / "dis_pods.json"

MUTATION = """
mutation($input: PodFindAndDeployOnDemandInput!) {
  podFindAndDeployOnDemand(input: $input) {
    id
    name
    desiredStatus
    machineId
    costPerHr
    imageName
  }
}
""".strip()

STATUS_QUERY = """
query {
  myself {
    pods {
      id
      name
      desiredStatus
      runtime {
        uptimeInSeconds
        gpus {
          gpuUtilPercent
          memoryUtilPercent
        }
      }
    }
  }
}
""".strip()


def gql(api_key: str, query: str, variables: dict | None = None) -> dict:
    payload: dict = {"query": query}
    if variables:
        payload["variables"] = variables
    r = requests.post(
        f"{API_URL}?api_key={api_key}",
        headers={"Content-Type": "application/json"},
        json=payload,
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    if "errors" in data:
        raise RuntimeError(f"GraphQL error: {data['errors']}")
    return data["data"]


def build_docker_args(job: str) -> str:
    return (
        f"bash -c '"
        f"git clone --depth 1 {REPO_URL} /tmp/boot "
        f"&& JOB={job} bash /tmp/boot/scripts/runpod_entry.sh'"
    )


def build_env(job: str, gcp_key_b64: str, kaggle_token: str) -> list[dict]:
    env = [
        {"key": "JOB", "value": job},
        {"key": "GCP_KEY_B64", "value": gcp_key_b64},
    ]
    if job == "perch":
        env.append({"key": "KAGGLE_API_TOKEN", "value": kaggle_token})
    return env


def create_pod(
    api_key: str,
    job: str,
    gcp_key_b64: str,
    kaggle_token: str,
    gpu_type: str,
) -> dict:
    variables = {
        "input": {
            "cloudType": "COMMUNITY",
            "gpuTypeId": gpu_type,
            "gpuCount": 1,
            "name": f"dis-{job}",
            "imageName": IMAGE,
            "containerDiskInGb": CONTAINER_DISK_GB,
            "volumeInGb": 0,
            "minVcpuCount": MIN_VCPU,
            "minMemoryInGb": MIN_MEMORY_GB,
            "dockerArgs": build_docker_args(job),
            "env": build_env(job, gcp_key_b64, kaggle_token),
            "ports": "",
        }
    }
    return gql(api_key, MUTATION, variables)


def launch_job(
    api_key: str,
    job: str,
    gcp_key_b64: str,
    kaggle_token: str,
) -> dict | None:
    for gpu in GPU_PREFERENCE:
        print(f"  [{job}] trying GPU: {gpu} ...", flush=True)
        try:
            result = create_pod(api_key, job, gcp_key_b64, kaggle_token, gpu)
            pod = result["podFindAndDeployOnDemand"]
            print(
                f"  [{job}] CREATED — id={pod['id']} "
                f"status={pod['desiredStatus']} "
                f"gpu={gpu} "
                f"cost=${pod.get('costPerHr', '?')}/hr"
            )
            return pod
        except Exception as e:
            msg = str(e)
            if "no instances" in msg.lower() or "unavailable" in msg.lower():
                print(f"  [{job}] no instances for {gpu}, trying next GPU...")
            else:
                print(f"  [{job}] unexpected error: {e}")
                # For unknown errors, also try the next GPU
    print(f"  [{job}] FAILED — no GPU available across all options")
    return None


def check_status(api_key: str, pod_ids: list[str]) -> None:
    data = gql(api_key, STATUS_QUERY)
    pods = {p["id"]: p for p in data["myself"]["pods"]}
    for pid in pod_ids:
        p = pods.get(pid)
        if p:
            runtime = p.get("runtime") or {}
            uptime = runtime.get("uptimeInSeconds", 0)
            print(f"  {p['name']:<15} id={pid[:12]}... status={p['desiredStatus']} uptime={uptime}s")
        else:
            print(f"  id={pid[:12]}... NOT FOUND (may have been deleted)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch RunPod training pods")
    parser.add_argument(
        "--jobs", nargs="+", choices=["simclr", "biosite", "perch"], required=True
    )
    parser.add_argument("--status-only", action="store_true", help="Show pod status and exit")
    args = parser.parse_args()

    # Read credentials
    if not API_KEY_PATH.exists():
        sys.exit(f"ERROR: RunPod API key not found at {API_KEY_PATH}")
    api_key = API_KEY_PATH.read_text().strip()

    if not GCP_KEY_B64_PATH.exists():
        sys.exit(f"ERROR: GCP key not found at {GCP_KEY_B64_PATH}. Run GCS setup first.")
    gcp_key_b64 = GCP_KEY_B64_PATH.read_text().strip()

    kaggle_token = ""
    if "perch" in args.jobs:
        if not KAGGLE_TOKEN_PATH.exists():
            sys.exit(f"ERROR: Kaggle token not found at {KAGGLE_TOKEN_PATH}")
        kaggle_token = KAGGLE_TOKEN_PATH.read_text().strip()

    # Status-only mode
    if args.status_only:
        if POD_ID_FILE.exists():
            pods = json.loads(POD_ID_FILE.read_text())
            print("Checking pod status:")
            check_status(api_key, [p["id"] for p in pods.values()])
        else:
            print("No pod ID file found.")
        return

    # Launch pods
    print(f"\nLaunching pods: {args.jobs}")
    print(f"GPU preference: {GPU_PREFERENCE}")
    print(f"Container disk: {CONTAINER_DISK_GB} GB  |  vCPU: {MIN_VCPU}  |  RAM: {MIN_MEMORY_GB} GB\n")

    launched: dict[str, dict] = {}
    if POD_ID_FILE.exists():
        launched = json.loads(POD_ID_FILE.read_text())

    for job in args.jobs:
        pod = launch_job(api_key, job, gcp_key_b64, kaggle_token)
        if pod:
            launched[job] = {"id": pod["id"], "name": pod["name"]}
        else:
            print(f"\nABORTING: could not create pod for {job}")
            break
        # Small gap between pod creations
        if len(args.jobs) > 1:
            time.sleep(3)

    # Save pod IDs for monitor script
    POD_ID_FILE.write_text(json.dumps(launched, indent=2))
    print(f"\nPod IDs saved to {POD_ID_FILE}")

    # Final status check
    if launched:
        print("\nCurrent pod status:")
        check_status(api_key, [p["id"] for p in launched.values()])

    print("\nMonitor with:")
    print("  python scripts/runpod_monitor.py")
    print("  gcloud storage ls gs://dis-bioacoustics/status/")
    print("  gcloud storage cat gs://dis-bioacoustics/logs/simclr.log | tail -20")


if __name__ == "__main__":
    main()
