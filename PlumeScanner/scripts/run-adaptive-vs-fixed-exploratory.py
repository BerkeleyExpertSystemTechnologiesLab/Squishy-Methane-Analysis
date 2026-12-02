"""Run only the two opt-in exploratory shards with development seeds."""

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
import ctypes
from hashlib import sha256
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/adaptive-vs-fixed-exploratory/experiment.json"
GRID = ROOT / "outputs/adaptive-vs-fixed/development"
SCOPE = "EXPLORATORY – not pre-registered"


def below_normal():
    if os.name != "nt":
        raise RuntimeError("This launcher requires Windows process priority.")
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    handle = ctypes.c_void_p(kernel.GetCurrentProcess())
    if not kernel.SetPriorityClass(handle, 0x4000) or kernel.GetPriorityClass(handle) != 0x4000:
        raise OSError("Could not verify BelowNormal on the actual Python worker.")


def now():
    return datetime.now(timezone.utc)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_base_study():
    from adaptive_vs_fixed_experiment import ALLOCATION, DECLARATION, HASH_MANIFEST, REFERENCE, STUDY

    manifest = (ROOT / HASH_MANIFEST).read_bytes()
    inputs = {path: value for value, path in (line.split(maxsplit=1) for line in manifest.decode("ascii").splitlines())}
    if set(inputs) != {ALLOCATION, DECLARATION, REFERENCE, STUDY}:
        raise ValueError("Unexpected base study input manifest.")
    for path, value in inputs.items():
        if digest(ROOT / path) != value:
            raise ValueError(f"Base input hash mismatch: {path}")
    study = read(ROOT / STUDY)
    study.update(reference_config=read(ROOT / REFERENCE),
                 allocation_template=read(ROOT / ALLOCATION)["session"]["policy"],
                 input_sha256={**inputs, HASH_MANIFEST: sha256(manifest).hexdigest()})
    return study


def stem(policy, item):
    return f"{policy}--{item['speed']}--medium--{item['scenario']}--seed-{item['seed']}"


def world(speed, scenario, seed, duration, policies, *, category, recordings=(), fallback=False):
    return dict(speed=speed, scenario=scenario, seed=seed, duration_seconds=duration,
                policies=list(policies), category=category, recordings=list(recordings), fallback=fallback)


def matrix(options, short):
    seeds = options["seed_partitions"]["speed_axis"]
    drift = options["seed_partitions"]["drift"]
    if seeds != list(range(5)) or drift != list(range(8)):
        raise ValueError("This run accepts only the specified exploratory development seeds 0 through 7.")
    long = options["long_window_seconds"]
    demo_seed = options["fast_slow_recording_seed"]
    if demo_seed not in seeds or options["side_by_side_speed"] != "r400":
        raise ValueError("Invalid development recording setup.")
    batches = [
        [world("r025", "continuous", demo_seed, short, (p,), category="E4", recordings=(p,)) for p in ("P0", "P3")],
        [world("r1600", "continuous", demo_seed, long, ("P0", "P3", "P4"), category="E2+E3+E4",
               recordings=("P0", "P3"))],
        [world(speed, "drift", seed, long if speed == "r1600" else short, ("P0", "P3", "P4"), category="E3",
               recordings=("P0", "P3") if speed == options["side_by_side_speed"] else ())
         for seed in drift for speed in ("r400", "r100", "r1600")],
        [world(speed, "continuous", seed, long if speed == "r1600" else short, ("P0", "P3", "P4"),
               category="E3 control", fallback=speed != "r1600")
         for seed in drift for speed in ("r100", "r400", "r1600") if (speed, seed) != ("r1600", demo_seed)],
        [world(speed, scenario, seed, long, ("P0", "P3"), category="E2")
         for seed in seeds for scenario in ("continuous", "cessation") for speed in ("r800", "r1600")
         if not (speed == "r1600" and scenario == "continuous")],
        [world(speed, "cessation", seed, short, ("P0", "P3"), category="E2 grid fallback", fallback=True)
         for seed in seeds for speed in ("r100", "r400")],
        [world("r400", f"{scenario}_bridge", seed, long, ("P0", "P3"), category="E2 window check")
         for seed in seeds[:3] for scenario in ("continuous", "cessation")],
    ]
    # Split the display pair, then balance each batch by a coarse per-policy cost.
    cost = {"r025": 485, "r100": 90, "r400": 25, "r800": 14, "r1600": 8}
    shards = [[], []]
    for batch in batches:
        weights = [0, 0]
        for item in batch:
            shard = 0 if weights[0] <= weights[1] else 1
            shards[shard].append(item)
            seconds = item["duration_seconds"]
            weights[shard] += 1.2 * seconds + len(item["policies"]) * cost[item["speed"]] * seconds / short
    return shards


def compile_windows(study, options):
    import numpy as np
    from adaptive_vs_fixed_experiment import _instrument
    from plume_focus.evidence_gated_execution import EvidenceGatedRunConfig
    from plume_focus.physical_scan import compile_physical_scan

    base = EvidenceGatedRunConfig.from_dict(study["reference_config"])
    home = base.session.home_yx
    result = {}
    for speed, setting in study["speeds"].items():
        profile = _instrument(base.session.instrument, study, speed)
        mask = np.ones(profile.lattice_shape, dtype=bool)
        first = compile_physical_scan(mask, profile, scan_id="exploratory-startup", started_at_seconds=0.0,
                                      current_position=home)
        repeat = compile_physical_scan(
            mask, profile, scan_id="exploratory-repeat", started_at_seconds=first.completed_at_seconds,
            current_position=first.final_position_yx, return_home=home,
            last_reading_at_seconds=first.samples[-1].acquired_at_seconds,
        )
        ratio = first.duration_seconds / base.session.half_life_seconds
        duration = options["long_window_seconds"] if speed in options["new_speeds"] else study["duration_seconds"]
        if (len(first.samples) != mask.size or len(repeat.samples) != mask.size
                or repeat.completed_at_seconds > duration
                or not math.isclose(ratio, setting["target_ratio"], rel_tol=0.025)):
            raise ValueError(f"Compiled speed {speed} cannot complete its exploratory comparison.")
        result[speed] = dict(target_ratio=setting["target_ratio"], compiled_ratio=ratio,
                             first_full_seconds=first.duration_seconds, repeat_full_seconds=repeat.duration_seconds,
                             sample_count=len(first.samples), duration_seconds=duration,
                             instrument_sha256=profile.digest)
    return result


class BudgetReached(Exception):
    pass


class BudgetedSource:
    def __init__(self, source, deadline):
        self.source, self.deadline = source, deadline

    def signal_at(self, times, positions):
        self.deadline()
        return self.source.signal_at(times, positions)


class TruthCache:
    def __init__(self):
        self.items = OrderedDict()

    def get(self, config, identity, deadline):
        from adaptive_vs_fixed_experiment import _truth_parameters
        from plume_focus.sensing_counterfactual import TruthQuadrature

        if identity in self.items:
            self.items.move_to_end(identity)
            return self.items[identity], True
        self.items[identity] = TruthQuadrature(BudgetedSource(config.build_source(), deadline),
                                               **_truth_parameters(config))
        if len(self.items) > 6:
            self.items.popitem(last=False)
        return self.items[identity], False


def dev_record(policy, item, config, options):
    if item["scenario"] not in ("continuous", "cessation") or item["seed"] not in range(5):
        return None
    if not (path := GRID / "cases" / (stem(policy, item) + ".json")).is_file():
        return None
    manifest = read(GRID / "manifest.json")
    result = read(path)
    if (manifest["initial_invocation"]["head"] != options["development_grid_commit"]
            or result["study_signature"] != manifest["study_signature"]
            or result["configuration_sha256"] != config.digest
            or result["duration_seconds"] != config.duration_seconds):
        raise ValueError(f"Development-grid input is incompatible: {path}")
    return result, path


def run_one(config, item, policy, cache, deadline):
    from adaptive_exploratory_recording import observed_run
    from adaptive_vs_fixed_experiment import _startup_hash

    start = perf_counter()
    truth, cache_hit = cache.get(config, (item["seed"], item["scenario"].removesuffix("_bridge"),
                                        item["duration_seconds"]), deadline)
    truth_seconds = perf_counter() - start
    record, knots = observed_run(config, truth, deadline, policy in item["recordings"])
    if (not record["scans"] or not record["scans"][0]["startup_complete"]
            or record["scans"][0]["plan"]["mode"] != "FULL" or record["termination"] == "source_exhausted"
            or not math.isclose(sum(row["duration"] for row in record["quadrature_samples"]),
                                config.duration_seconds, abs_tol=1e-9)):
        raise ValueError("Failed shared FULL startup or complete causal scoring.")
    last_receipt = record["scans"][-1]["receipt"]["received_at_seconds"]
    if last_receipt > config.duration_seconds + 1e-9:
        raise ValueError("Observed a receipt outside the scoring window.")
    modes = [scan["plan"]["mode"] for scan in record["scans"]]
    if policy == "P0" and (set(modes) != {"FULL"} or record["completed_full_scans"] < 2):
        raise ValueError("Fixed raster failed to complete at least two full sweeps.")
    j, jt = record["J"], record["J_over_T"]
    if not math.isfinite(jt) or jt < 0 or not math.isclose(j / config.duration_seconds, jt, abs_tol=1e-12):
        raise ValueError("Invalid J/T.")
    return {
        "startup_sha256": _startup_hash(record), "configuration_sha256": config.digest,
        "j": j, "j_over_t": jt, "truth_seconds": truth_seconds, "truth_cache_hit": cache_hit,
        "simulate_seconds": record["offline_seconds"], "wall_seconds": perf_counter() - start,
        "completed_full_scans": record["completed_full_scans"], "last_receipt_seconds": last_receipt,
        "scan_modes": modes, "termination": record["termination"], "origin": "exploratory",
        "recovery_reserve_rejections": sum(event["operation"] == "plan_next"
            and event["plan"]["reason"] == "recovery_reserve_insufficient" for event in record["events"]),
    }, record, knots


def execute(study, options, shards, speeds, args, signature, deadline):
    from adaptive_exploratory_drift import WindDrift, with_wind_drift
    from adaptive_exploratory_recording import scanner_trace, write_knots
    from adaptive_vs_fixed_experiment import _build_case

    cache = TruthCache()
    completed = 0
    for item in shards[args.shard]:
        deadline()
        baseline = item["scenario"].removesuffix("_bridge")
        drift = WindDrift(**options["drift"]) if baseline == "drift" else None
        if drift:
            baseline = "continuous"
        sized = {**study, "duration_seconds": item["duration_seconds"]}
        startup_hashes = set()
        for policy in item["policies"]:
            deadline()
            name = stem(policy, item)
            path = args.output / "cases" / f"{name}.json"
            replay = args.output / "recordings" / f"{name}.json"
            recording = policy in item["recordings"]
            if path.is_file():
                row = read(path)
                if (row["signature"] != signature or row["policy"] != policy or row["scenario"] != item["scenario"]
                        or row["seed"] != item["seed"] or row["speed"] != item["speed"]
                        or row["duration_seconds"] != item["duration_seconds"]
                        or (recording and any(not replay.with_suffix(ext).is_file()
                            or digest(replay.with_suffix(ext)) != row["recording_sha256"][ext]
                            for ext in (".json", ".npz")))):
                    raise ValueError(f"Resumed record does not match this plan: {path}")
            else:
                config = with_wind_drift(_build_case(sized, policy, item["speed"], "medium", baseline, item["seed"]), drift)
                reused = dev_record(policy, item, config, options) if item["fallback"] else None
                if reused:
                    original, source_path = reused
                    keep = ("startup_sha256", "configuration_sha256", "j", "j_over_t", "completed_full_scans",
                            "last_receipt_seconds", "scan_modes", "termination", "recovery_reserve_rejections")
                    row = {key: original[key] for key in keep}
                    row.update(origin="development_grid", source_sha256=digest(source_path), wall_seconds=0.0)
                    record = knots = None
                else:
                    row, record, knots = run_one(config, item, policy, cache, deadline)
                row.update(
                    scope=SCOPE, signature=signature, policy=policy, size="medium", shard=args.shard,
                    speed=item["speed"], scenario=item["scenario"], seed=item["seed"],
                    duration_seconds=item["duration_seconds"], category=item["category"],
                    target_ratio=speeds[item["speed"]]["target_ratio"],
                    compiled_ratio=speeds[item["speed"]]["compiled_ratio"],
                    drift=drift.to_dict() if drift else None,
                )
                if knots is not None:
                    replay.parent.mkdir(parents=True, exist_ok=True)
                    write_knots(replay.with_suffix(".npz"), knots)
                    write(replay, {**row, **scanner_trace(record)})
                    row["recording_sha256"] = {ext: digest(replay.with_suffix(ext)) for ext in (".json", ".npz")}
                write(path, row)
            startup_hashes.add(row["startup_sha256"])
            completed += 1
            print(f"{now().isoformat()}  {name}  J/T={row['j_over_t']:.10g}  {row['wall_seconds']:.1f}s", flush=True)
        if len(startup_hashes) != 1:
            raise ValueError("Startup evidence differed across policies for one world.")
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    parser.add_argument("--deadline", type=datetime.fromisoformat)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if not args.plan:
        below_normal()
    options = read(CONFIG)
    study = load_base_study()
    study["speeds"].update(options["new_speeds"])
    speeds = compile_windows(study, options)
    shards = matrix(options, study["duration_seconds"])
    tracked = subprocess.check_output(["git", "diff", "--name-only", options["development_grid_commit"],
                                       "--", "src", "scripts/adaptive_vs_fixed_experiment.py"], cwd=ROOT, text=True)
    if tracked.strip():
        raise ValueError("Native simulation source differs from the development grid commit.")
    inputs = {**study["input_sha256"]}
    inputs.update({path.relative_to(ROOT).as_posix(): digest(path) for path in (
        CONFIG, Path(__file__).resolve(), ROOT / "scripts/adaptive_exploratory_recording.py",
        ROOT / "scripts/adaptive_exploratory_drift.py",
    )})
    environment = {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "opencv-python-headless",
                                                                         "matplotlib", "Pillow")}
    environment["python"] = sys.version
    identity = dict(scope=SCOPE, inputs=inputs, options=options, speeds=speeds, shards=shards, environment=environment)
    signature = sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
    plan = dict(**identity, signature=signature)
    if args.plan:
        print(json.dumps(plan, indent=2, ensure_ascii=True))
        return
    if args.deadline is None or args.deadline.utcoffset() is None:
        parser.error("--deadline must give the common UTC end time.")
    if not args.output.resolve().is_relative_to(ROOT / "outputs/adaptive-vs-fixed-exploratory"):
        parser.error("Use an independent exploratory output directory.")

    def deadline():
        if now() >= args.deadline:
            raise BudgetReached("Simulation budget reached.")

    import msvcrt
    args.output.mkdir(parents=True, exist_ok=True)
    status = args.output / f"shard-{args.shard}-status.json"
    with (args.output / f"shard-{args.shard}.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        plan_path = args.output / f"shard-{args.shard}-plan.json"
        if plan_path.exists() and read(plan_path)["signature"] != signature:
            raise ValueError(f"Configuration or code changed since the original run: {plan_path}")
        write(plan_path, plan)
        receipt = dict(pid=os.getpid(), priority="BelowNormal", signature=signature, command=[sys.executable, *sys.argv],
                       start=now().isoformat(), deadline=args.deadline.isoformat())
        write(status, dict(receipt, state="running"))
        try:
            completed = execute(study, options, shards, speeds, args, signature, deadline)
        except BudgetReached as error:
            write(status, dict(receipt, state="budget_reached", end=now().isoformat(), detail=str(error)))
        except Exception as error:
            write(status, dict(receipt, state="failed", end=now().isoformat(), detail=str(error)))
            raise
        else:
            write(status, dict(receipt, state="complete", end=now().isoformat(), cases=completed))


if __name__ == "__main__":
    main()
