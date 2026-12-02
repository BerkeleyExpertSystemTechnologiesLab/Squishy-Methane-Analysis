"""Resume one legacy exploratory matrix with a shared two-to-four worker queue."""

import argparse
from collections import Counter
import ctypes
from ctypes import wintypes
from datetime import datetime
from hashlib import sha256
import importlib.metadata
import importlib.util
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
from time import sleep
from types import SimpleNamespace


SCRIPT = Path(__file__).with_name("run-adaptive-vs-fixed-exploratory.py")
SPEC = importlib.util.spec_from_file_location("adaptive_exploratory_base", SCRIPT)
base = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(base)
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
        (name, ctypes.c_ulonglong) for name in ("total", "available", "page_total", "page_available",
                                                "virtual_total", "virtual_available", "extended_available")
    ]


def memory_percent():
    result = MemoryStatus()
    result.length = ctypes.sizeof(result)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(result)):
        raise OSError("Windows physical memory use could not be queried.")
    return 100 * (1 - result.available / result.total)


class MemoryLimit(Exception):
    pass


def load_plan(output):
    plan = base.read(output / "shard-0-plan.json")
    other = base.read(output / "shard-1-plan.json")
    identity = {key: value for key, value in plan.items() if key != "signature"}
    if (plan != other or plan["signature"] != sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()):
        raise ValueError("The original signed exploratory plans differ.")
    for path, expected in plan["inputs"].items():
        if base.digest(base.ROOT / path) != expected:
            raise ValueError(f"Cannot resume after input changes: {path}")
    environment = {name: importlib.metadata.version(name) for name in plan["environment"] if name != "python"}
    environment["python"] = sys.version
    if environment != plan["environment"]:
        raise ValueError("Package versions differ from the original run.")
    changed = subprocess.check_output(["git", "diff", "--name-only", plan["options"]["development_grid_commit"],
                                       "--", "src", "scripts/adaptive_vs_fixed_experiment.py"], cwd=base.ROOT, text=True)
    if changed.strip():
        raise ValueError("Native simulation code differs from the original run.")
    return plan


def queue(plan):
    order = {"E4": 0, "E2+E3+E4": 1, "E3": 3, "E3 control": 4, "E2": 5,
             "E2 grid fallback": 6, "E2 window check": 7}
    speeds = {"r025": 0, "r400": 1, "r100": 2, "r1600": 3, "r800": 4}
    worlds = [item for shard in plan["shards"] for item in shard]
    def key(item):
        category = 2 if item["category"] == "E3" and item["recordings"] else order[item["category"]]
        return category, item["seed"], speeds[item["speed"]], item["scenario"], item["policies"]
    return sorted(worlds, key=key)


def case_paths(output, item):
    return [output / "cases" / (base.stem(policy, item) + ".json") for policy in item["policies"]]


def verify_cases(output, plan):
    expected = {}
    for item in queue(plan):
        for path, policy in zip(case_paths(output, item), item["policies"]):
            if path.name in expected:
                raise ValueError(f"Repeated planned case: {path.name}")
            expected[path.name] = (item, policy)
    old = {}
    for path in (output / "cases").glob("*.json"):
        item, policy = expected[path.name]
        row = base.read(path)
        for field in ("speed", "scenario", "seed", "duration_seconds"):
            if row[field] != item[field]:
                raise ValueError(f"Existing case mismatches {field}: {path}")
        if row["signature"] != plan["signature"] or row["policy"] != policy:
            raise ValueError(f"Wrong signed run or policy: {path}")
        if policy in item["recordings"]:
            if set(row["recording_sha256"]) != {".json", ".npz"}:
                raise ValueError(f"Incomplete recording hashes: {path}")
            for ext, expected_hash in row["recording_sha256"].items():
                recorded = output / "recordings" / path.with_suffix(ext).name
                if base.digest(recorded) != expected_hash:
                    raise ValueError(f"Recorded bytes changed: {recorded}")
        old[path.name] = base.digest(path)
    return old


def claims(output, items, guard):
    directory = output / "world-locks"
    directory.mkdir(exist_ok=True)
    while True:
        pending = False
        for index, item in enumerate(items):
            guard()
            paths = case_paths(output, item)
            if all(path.is_file() for path in paths):
                continue
            pending = True
            with (directory / f"{index:03}.lock").open("a+b") as lock:
                lock.seek(0)
                # Windows permits a byte lock past the file's logical end.
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError:
                    continue
                try:
                    if not all(path.is_file() for path in paths):
                        yield item
                finally:
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        if not pending:
            return
        sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", type=int, choices=range(4))
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(base.ROOT / "outputs/adaptive-vs-fixed-exploratory"):
        parser.error("Choose the independent exploratory output directory.")
    if any(os.getenv(var) != "1" for var in THREAD_VARS):
        parser.error("Each numeric thread variable must equal 1.")
    base.below_normal()
    plan = load_plan(output)
    jobs = queue(plan)
    limit = 80.0
    if args.prepare:
        complete = verify_cases(output, plan)
        launch_path = output / "elastic-launch.json"
        if launch_path.is_file():
            launch = base.read(launch_path)
            if any(complete.get(name) != value for name, value in launch["preserved_cases"].items()):
                raise ValueError("Previously completed cases changed after scheduling migration.")
        else:
            launch = dict(
                started=base.now().isoformat(), preserved_cases=complete,
                worker_limit=4, fallback_limit=2, memory_limit_percent=limit,
                thread_environment={var: os.environ[var] for var in THREAD_VARS},
                scheduler_sha256=base.digest(Path(__file__)), initial_memory_percent=memory_percent(),
                worlds=len(jobs), cases=sum(len(item["policies"]) for item in jobs),
                inherited_signature=plan["signature"], category_worlds=Counter(item["category"] for item in jobs),
            )
            base.write(launch_path, launch)
        current_memory = memory_percent()
        if current_memory > limit and not (output / "elastic-memory-fallback.json").exists():
            base.write(output / "elastic-memory-fallback.json", dict(time=base.now().isoformat(),
                       worker=None, memory_percent=current_memory))
        print(json.dumps(launch, indent=2))
        return
    if args.worker is None:
        parser.error("--worker is required.")
    launch = base.read(output / "elastic-launch.json")
    if (launch["scheduler_sha256"] != base.digest(Path(__file__)) or launch["inherited_signature"] != plan["signature"]):
        raise ValueError("Worker scheduler differs from migration receipt.")
    end = datetime.fromisoformat(base.read(output / "launch.json")["simulation_deadline"])
    memory_stop = output / "elastic-memory-fallback.json"
    status = output / f"elastic-worker-{args.worker}-status.json"
    started = base.now()
    receipt = dict(worker=args.worker, pid=os.getpid(), start=started.isoformat(), deadline=end.isoformat(),
                   priority="BelowNormal", command=[sys.executable, *sys.argv],
                   signature=plan["signature"], thread_environment=launch["thread_environment"])
    memo = {"last": 0.}
    def guard():
        if base.now() >= end:
            raise base.BudgetReached("Simulation budget reached.")
        if args.worker < 2:
            return
        if memory_stop.is_file():
            raise MemoryLimit("Extra workers disabled by the 80% physical RAM threshold.")
        # Sample at most once each second, including within truth and scoring.
        timestamp = base.perf_counter()
        if timestamp - memo["last"] > 1:
            memo["last"] = timestamp
            percent = memory_percent()
            if percent > limit:
                base.write(memory_stop, dict(time=base.now().isoformat(), worker=args.worker, memory_percent=percent))
                raise MemoryLimit(f"Physical RAM reached {percent:.2f}%.")

    lock_file = output / f"elastic-worker-{args.worker}.lock"
    with lock_file.open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        base.write(status, dict(receipt, state="running", memory_percent=memory_percent()))
        allocated = claims(output, jobs, guard)
        try:
            guard()
            study = base.load_base_study()
            study["speeds"].update(plan["options"]["new_speeds"])
            compiled = base.compile_windows(study, plan["options"])
            if compiled != plan["speeds"]:
                raise ValueError("Inherited mechanical plan differs.")
            assignments = [()] * 4
            assignments[args.worker] = allocated
            done = base.execute(study, plan["options"], assignments, compiled,
                                SimpleNamespace(output=output, shard=args.worker), plan["signature"], guard)
        except (base.BudgetReached, MemoryLimit) as error:
            state = "memory_fallback" if isinstance(error, MemoryLimit) else "budget_reached"
            base.write(status, dict(receipt, state=state, detail=str(error), end=base.now().isoformat()))
        except Exception as error:
            base.write(status, dict(receipt, state="failed", detail=str(error), end=base.now().isoformat()))
            raise
        else:
            base.write(status, dict(receipt, state="complete", cases_on_worker=done, end=base.now().isoformat()))
        finally:
            allocated.close()


if __name__ == "__main__":
    main()
