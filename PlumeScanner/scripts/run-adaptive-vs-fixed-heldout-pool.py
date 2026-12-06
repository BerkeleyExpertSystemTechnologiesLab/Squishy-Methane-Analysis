"""Run sealed held-out shards through the study runner with a bounded worker pool.

Each shard is an ordinary ``run-adaptive-vs-fixed.py heldout --resume`` process, so
the runner's freeze check, manifest, causal replay and no-overwrite records apply
unchanged. The pool only chooses when to start the next shard. Worker count can be
changed while it runs by writing an integer to the control file. A failed shard
stops new launches; shards already running are allowed to finish. The pool never
reads case scores: its status counts recorded case files only.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/run-adaptive-vs-fixed.py"
SINGLE_THREAD = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def desired_workers(control, default):
    try:
        value = int(control.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return default
    return max(0, min(value, 16))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Root directory holding the freeze record.")
    parser.add_argument("--shards", type=int, default=32, help="Total number of shards (default: %(default)s).")
    parser.add_argument("--workers", type=int, default=4, help="Initial concurrent shards (default: %(default)s).")
    parser.add_argument("--poll-seconds", type=float, default=30.0, help="Status interval (default: %(default)s).")
    args = parser.parse_args()
    output = args.output.resolve()
    logs = output / "heldout-pool"
    logs.mkdir(parents=True, exist_ok=True)
    control = logs / "workers.txt"
    if not control.exists():
        control.write_text(f"{args.workers}\n", encoding="utf-8")
    status_path = logs / "status.json"
    pool_log = (logs / "pool.log").open("a", encoding="utf-8")
    environment = {**os.environ, **SINGLE_THREAD}
    priority = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)

    def log(message):
        pool_log.write(f"{now()} {message}\n")
        pool_log.flush()

    pending = list(range(args.shards))
    running, finished, failed = {}, [], []
    started_at = time.time()
    initial_cases = len(list((output / "heldout" / "cases").glob("*.json")))
    log(f"pool start shards={args.shards} workers={desired_workers(control, args.workers)} "
        f"existing_cases={initial_cases}")
    while pending or running:
        for shard, (process, handle) in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            handle.close()
            del running[shard]
            (finished if code == 0 else failed).append(shard)
            log(f"shard {shard} exit {code}")
        if failed and pending:
            log(f"stopping new launches after failed shards {failed}")
            pending.clear()
        target = desired_workers(control, args.workers)
        while pending and len(running) < target:
            shard = pending.pop(0)
            command = [sys.executable, str(RUNNER), "heldout", "--output", str(output),
                       "--shard", str(shard), "--shards", str(args.shards), "--resume"]
            handle = (logs / f"shard-{shard:02d}.log").open("a", encoding="utf-8")
            handle.write(f"{now()} {' '.join(command)}\n")
            handle.flush()
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=handle,
                                       stderr=subprocess.STDOUT, creationflags=priority)
            running[shard] = (process, handle)
            log(f"shard {shard} start pid={process.pid}")
        cases = len(list((output / "heldout" / "cases").glob("*.json")))
        elapsed = time.time() - started_at
        status = {
            "updated_at_utc": now(), "elapsed_seconds": round(elapsed), "target_workers": target,
            "running": sorted(running), "finished": sorted(finished), "failed": sorted(failed),
            "pending": pending, "recorded_case_files": cases,
            "new_case_files_per_hour": round(3600 * (cases - initial_cases) / elapsed, 2) if elapsed else None,
        }
        temporary = status_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        temporary.replace(status_path)
        if pending or running:
            time.sleep(args.poll_seconds)
    log(f"pool end finished={len(finished)} failed={sorted(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
