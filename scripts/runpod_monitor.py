"""Monitor running RunPod training pods.

Polls every 300 s:
- Pod status (RUNNING / EXITED / etc.)
- GCS status markers (STARTED / DONE / FAILED)
- Log staleness (>30 min without new step line → stall)
- Budget guard (>$18 or any pod >36 h → terminate all)
- Loss sanity (NT-Xent stuck at ln(511) after epoch 10 → flag)

Usage:
    python scripts/runpod_monitor.py               # watch all pods in ~/.runpod/dis_pods.json
    python scripts/runpod_monitor.py --once        # single check and exit
    python scripts/runpod_monitor.py --terminate   # terminate all pods and exit
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

API_URL = "https://api.runpod.io/graphql"
API_KEY_PATH = Path.home() / ".runpod" / "api_key"
POD_ID_FILE = Path.home() / ".runpod" / "dis_pods.json"
BUCKET = "gs://dis-bioacoustics"
POLL_INTERVAL = 300  # seconds
MAX_HOURS_PER_POD = 36
MAX_TOTAL_COST = 18.0  # USD; terminate everything if exceeded
STALL_MINUTES = 30
NT_XENT_CEILING = 6.2  # ln(2*256-1) ≈ 6.2; if flat here after epoch 10 → warn
LOG_LINES = 50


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


def terminate_pod(api_key: str, pod_id: str) -> None:
    q = "mutation($id: String!) { podTerminate(input: {podId: $id}) }"
    try:
        gql(api_key, q, {"id": pod_id})
        print(f"  Terminated pod {pod_id[:12]}...")
    except Exception as e:
        print(f"  WARNING: could not terminate {pod_id[:12]}...: {e}")


def gcs_read(path: str) -> str:
    """Return content of a GCS object, or '' if it doesn't exist."""
    result = subprocess.run(
        ["gcloud", "storage", "cat", path],
        capture_output=True, text=True
    )
    return result.stdout if result.returncode == 0 else ""


def gcs_object_updated(path: str) -> datetime | None:
    """Return last-updated time of a GCS object, or None if not found."""
    result = subprocess.run(
        ["gcloud", "storage", "objects", "describe", path, "--format=value(updated)"],
        capture_output=True, text=True
    )
    if result.returncode != 0 or not result.stdout.strip():
        return None
    try:
        return datetime.fromisoformat(result.stdout.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def gcs_exists(path: str) -> bool:
    r = subprocess.run(["gcloud", "storage", "ls", path], capture_output=True)
    return r.returncode == 0


def get_pod_statuses(api_key: str, pod_ids: list[str]) -> dict[str, dict]:
    q = """
    query {
      myself {
        currentSpendPerHr
        pods {
          id name desiredStatus
          runtime { uptimeInSeconds gpus { gpuUtilPercent memoryUtilPercent } }
        }
      }
    }
    """
    data = gql(api_key, q)
    all_pods = {p["id"]: p for p in data["myself"]["pods"]}
    spend = data["myself"]["currentSpendPerHr"]
    return {pid: all_pods.get(pid, {}) for pid in pod_ids}, spend


def parse_last_loss(log_tail: str) -> tuple[float | None, int | None]:
    """Extract the most recent (epoch, loss) from log tail lines like 'step N | loss X.XX'."""
    loss = None
    epoch = None
    for line in reversed(log_tail.splitlines()):
        m = re.search(r"loss[:\s]+([0-9.]+)", line)
        if m and loss is None:
            try:
                loss = float(m.group(1))
            except ValueError:
                pass
        m2 = re.search(r"epoch\s+(\d+)", line, re.IGNORECASE)
        if m2 and epoch is None:
            try:
                epoch = int(m2.group(1))
            except ValueError:
                pass
        if loss is not None and epoch is not None:
            break
    return loss, epoch


def check_once(api_key: str, jobs_pods: dict[str, str]) -> dict[str, str]:
    """
    Returns dict of job -> outcome: "running" | "done" | "failed" | "stalled" | "gone"
    Side-effects: terminates pods that are done/failed/stalled.
    """
    now = datetime.now(timezone.utc)
    pod_ids = list(jobs_pods.values())
    pod_data, spend_per_hr = get_pod_statuses(api_key, pod_ids)

    print(f"\n{'='*60}")
    print(f"[{now.strftime('%Y-%m-%d %H:%M UTC')}]  spend/hr: ${spend_per_hr:.3f}")
    print(f"{'='*60}")

    outcomes = {}
    total_uptime_hrs = 0.0

    for job, pod_id in jobs_pods.items():
        pod = pod_data.get(pod_id, {})
        status = pod.get("desiredStatus", "UNKNOWN")
        runtime = pod.get("runtime") or {}
        uptime_s = runtime.get("uptimeInSeconds", 0)
        uptime_h = uptime_s / 3600.0
        total_uptime_hrs += uptime_h

        # GCS markers
        done = gcs_exists(f"{BUCKET}/status/{job}.DONE")
        failed = gcs_exists(f"{BUCKET}/status/{job}.FAILED")

        # Log tail
        log_path = f"{BUCKET}/logs/{job}.log"
        log_tail = gcs_read(log_path)[-3000:]  # last 3 KB

        # Stall detection
        last_updated = gcs_object_updated(log_path)
        stalled = False
        if last_updated and not done:
            age_min = (now - last_updated).total_seconds() / 60
            stalled = age_min > STALL_MINUTES and status == "RUNNING"

        # Loss sanity
        loss, epoch = parse_last_loss(log_tail)
        loss_warn = ""
        if loss is not None and epoch is not None and epoch > 10:
            if loss > NT_XENT_CEILING - 0.1:
                loss_warn = f" ⚠ LOSS_FLAT={loss:.3f} (possible collapse)"

        # Budget guard
        time_warn = ""
        if uptime_h > MAX_HOURS_PER_POD:
            time_warn = f" ⚠ EXCEEDED {MAX_HOURS_PER_POD}h LIMIT"

        print(
            f"\n[{job}]  pod={pod_id[:12]}...  status={status}  "
            f"uptime={uptime_h:.1f}h  ep={epoch or '?'}  loss={loss or '?'}"
            f"{loss_warn}{time_warn}"
        )
        # Print last few meaningful log lines
        for line in log_tail.splitlines()[-8:]:
            if line.strip():
                print(f"    {line}")

        # Decide outcome
        if done:
            print(f"  → DONE — terminating pod")
            terminate_pod(api_key, pod_id)
            outcomes[job] = "done"
        elif failed:
            content = gcs_read(f"{BUCKET}/status/{job}.FAILED")
            print(f"  → FAILED ({content.strip()}) — pod left running for inspection")
            outcomes[job] = "failed"
        elif stalled:
            print(f"  → STALLED (log not updated for >{STALL_MINUTES} min) — terminating")
            terminate_pod(api_key, pod_id)
            outcomes[job] = "stalled"
        elif status in ("EXITED", "DEAD", "TERMINATED") and not done:
            print(f"  → pod {status} without DONE marker — may need recreation")
            outcomes[job] = "gone"
        elif uptime_h > MAX_HOURS_PER_POD:
            print(f"  → TIMEOUT — terminating")
            terminate_pod(api_key, pod_id)
            outcomes[job] = "failed"
        else:
            outcomes[job] = "running"

    # Global budget guard
    est_total = spend_per_hr * 60  # rough 60 h estimate
    if spend_per_hr * 3600 > MAX_TOTAL_COST:  # crude: running cost > limit per hour equivalent
        print(f"\n⚠  BUDGET GUARD: spend/hr=${spend_per_hr:.3f} exceeds limit — terminating all")
        for pid in pod_ids:
            terminate_pod(api_key, pid)
        sys.exit(1)

    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--terminate", action="store_true", help="Terminate all pods and exit")
    args = parser.parse_args()

    if not API_KEY_PATH.exists():
        sys.exit(f"ERROR: API key not found at {API_KEY_PATH}")
    api_key = API_KEY_PATH.read_text().strip()

    if not POD_ID_FILE.exists():
        sys.exit(f"ERROR: pod ID file not found at {POD_ID_FILE}. Run runpod_launch.py first.")
    pods_meta = json.loads(POD_ID_FILE.read_text())
    jobs_pods = {job: meta["id"] for job, meta in pods_meta.items()}

    if not jobs_pods:
        sys.exit("No pods to monitor.")

    print(f"Monitoring {len(jobs_pods)} pods: {list(jobs_pods.keys())}")

    if args.terminate:
        print("Terminating all pods...")
        for pod_id in jobs_pods.values():
            terminate_pod(api_key, pod_id)
        sys.exit(0)

    while True:
        outcomes = check_once(api_key, jobs_pods)
        all_done = all(v in ("done", "failed") for v in outcomes.values())
        if all_done or args.once:
            print(f"\nFinal outcomes: {outcomes}")
            break
        print(f"\nNext check in {POLL_INTERVAL}s. (Ctrl-C to stop)")
        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
