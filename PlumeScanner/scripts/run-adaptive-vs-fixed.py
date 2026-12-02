"""Declare and run the opt-in adaptive versus fixed scanning study."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "adaptive-vs-fixed-s0-v2"
VERIFY_POLICIES = ("P0", "P3")
JOB_KEYS = ("policy", "speed", "size", "scenario", "seed")
WORLD_KEYS = JOB_KEYS[1:]
REPLAY_SELECTION = "lowest_seed_per_cell"
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def study_digest(study):
    canonical = json.dumps(study, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(canonical.encode("utf-8")).hexdigest()


def git(*args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", *args], cwd=ROOT, text=True, encoding="utf-8",
    ).strip()


def provenance(study):
    code = [Path(__file__).resolve(), ROOT / "scripts/adaptive_vs_fixed_experiment.py"]
    code.extend((ROOT / "src/plume_focus").rglob("*.py"))
    return {
        "study_sha256": study_digest(study),
        "input_sha256": study.get("input_sha256", {}),
        "code_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(code)},
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            name: metadata.version(name)
            for name in ("plume-focus", "numpy", "scipy", "opencv-python-headless", "pytest", "matplotlib")
        },
        "thread_environment": {key: os.environ.get(key) for key in THREAD_VARIABLES},
    }


def invocation():
    return {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "working_directory": str(Path.cwd()),
        "branch": git("branch", "--show-current"),
        "head": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain=v1", "--untracked-files=all"),
    }


def write_new_json(path, value):
    """Publish a complete record atomically, without replacing existing evidence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                            suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        except BaseException:
            handle.close()
            temporary.unlink()
            raise
    try:
        if os.name == "nt":
            temporary.rename(path)  # Windows rename fails when the destination exists.
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def verify_jobs(study):
    reference = {key: study["verify"][key] for key in WORLD_KEYS}
    return [{"policy": policy, **reference} for policy in VERIFY_POLICIES]


def world_key(job):
    return tuple(job[key] for key in WORLD_KEYS)


def replay_plan(study, groups, stage):
    """Select complete paired worlds from one phase without running any cases."""
    if stage not in ("verify", "development", "heldout"):
        raise ValueError(f"Unknown causal replay phase: {stage}.")
    if study.get("causal_replay") != {"selection": REPLAY_SELECTION}:
        raise ValueError(f"Study must declare causal replay selection {REPLAY_SELECTION}.")
    selected = {}
    for group in groups:
        world = world_key(group[0])
        cell, seed = world[:-1], world[-1]
        if cell not in selected or seed < selected[cell]["seed"]:
            selected[cell] = {
                **dict(zip(WORLD_KEYS, world)),
                "policies": sorted(job["policy"] for job in group),
            }
    worlds = [selected[cell] for cell in sorted(selected)]
    return {
        "selection": "reference_pair" if stage == "verify" else REPLAY_SELECTION,
        "planned_cases": sum(len(world["policies"]) for world in worlds),
        "worlds": worlds,
    }


def record_path(stage_path, job):
    labels = [job[key] for key in JOB_KEYS[:-1]]
    if any(re.fullmatch(r"[A-Za-z0-9_-]+", label) is None for label in labels):
        raise ValueError(f"Unsafe study identifier in {job}.")
    # A double separator is unambiguous even when a label itself contains a hyphen.
    if any("--" in label or label.startswith("-") or label.endswith("-") for label in labels):
        raise ValueError(f"Ambiguous study identifier in {job}.")
    name = "--".join([*labels, f"seed-{job['seed']}"])
    return stage_path / "cases" / f"{name}.json"


def check_result(result, job, replay):
    if not isinstance(result, dict) or any(result.get(key) != value for key, value in job.items()):
        raise ValueError(f"Result does not match its declared study coordinate: {job}.")
    wall = result.get("wall_seconds")
    if type(wall) not in (float, int) or not math.isfinite(wall) or wall < 0:
        raise ValueError(f"Invalid wall_seconds for {job}.")
    if result.get("replayed_causal_loss") is not replay:
        raise ValueError(f"Causal replay status differs from the phase plan for {job}.")


def read_result(path, job, signature, replay):
    record = read_json(path)
    if record.get("schema") != SCHEMA or record.get("study_signature") != signature:
        raise ValueError(f"Incompatible recorded case: {path}.")
    check_result(record, job, replay)
    return record


def stage_signature(identity, replay):
    return study_digest({"provenance": identity, "causal_replay": replay})


def stage_manifest(stage_path, stage, study, groups, shards, run):
    identity = provenance(study)
    replay = replay_plan(study, groups, stage)
    metadata_record = {
        "schema": SCHEMA, "stage": stage, "study_signature": stage_signature(identity, replay),
        "planned_cases": sum(map(len, groups)), "shards": shards, "provenance": identity,
        "causal_replay": replay,
    }
    path = stage_path / "manifest.json"
    try:
        write_new_json(path, {**metadata_record, "initial_invocation": run})
    except FileExistsError:
        prior = read_json(path)
        if any(prior.get(key) != value for key, value in metadata_record.items()):
            raise ValueError(f"Study, code, environment, shard count or replay plan differs from {path}.") from None
    return metadata_record


def execute_groups(stage_path, groups, study, manifest, run, *, resume, run_case, make_truth_cache):
    recorded = []
    signature = manifest["study_signature"]
    replay_worlds = {world_key(world) for world in manifest["causal_replay"]["worlds"]}
    verify = manifest["stage"] == "verify"
    if not resume:
        existing = next((record_path(stage_path, job) for group in groups for job in group
                         if record_path(stage_path, job).exists()), None)
        if existing is not None:
            raise FileExistsError(f"Existing case {existing}. Use --resume for development.")
    for group in groups:
        replay = world_key(group[0]) in replay_worlds
        cache = None
        for job in group:
            path = record_path(stage_path, job)
            if resume and path.exists():
                record = read_result(path, job, signature, replay)
            else:
                if cache is None:
                    cache = make_truth_cache()
                result = run_case(study, **job, verify=verify, truth_cache=cache, replay=replay)
                check_result(result, job, replay)
                record = {
                    **result, "schema": SCHEMA, "study_signature": signature, "invocation": run,
                }
                write_new_json(path, record)
            recorded.append(record)
    return recorded


def verification_error(records):
    if any(record.get("replayed_causal_loss") is not True for record in records):
        return "Causal-loss replay failed for the verification pair."
    if any(not isinstance(record.get("execution"), dict) for record in records):
        return "The verification pair is missing its full execution trace."
    startup = records[0].get("startup_sha256")
    if not isinstance(startup, str) or not startup or startup != records[1].get("startup_sha256"):
        return "P0 and P3 verification startup geometry, evidence or receipts differ."
    duration = records[0].get("duration_seconds")
    if (type(duration) not in (float, int) or not math.isfinite(duration) or duration <= 0
            or duration != records[1].get("duration_seconds")):
        return "P0 and P3 verification horizons differ."
    for record in records:
        loss = record.get("j_over_t")
        if type(loss) not in (float, int) or not math.isfinite(loss) or loss < 0:
            return f"Invalid verification J/T for {record['policy']}."
    return None


def verification_summary(stage_path, records):
    rows = []
    for record in records:
        path = record_path(stage_path, record)
        rows.append({
            **{key: record.get(key) for key in (*JOB_KEYS, "wall_seconds", "duration_seconds", "j_over_t",
                                                "startup_sha256", "replayed_causal_loss", "truth_cache_hit",
                                                "truth_seconds", "replay_seconds")},
            "artifact": str(path), "artifact_sha256": digest(path),
        })
    return rows


def verify_stage(study, output, run_case, make_truth_cache):
    output.mkdir(parents=True, exist_ok=False)
    stage_path = output / "verify"
    groups = [verify_jobs(study)]
    run = invocation()
    manifest = stage_manifest(stage_path, "verify", study, groups, 1, run)
    recorded = execute_groups(stage_path, groups, study, manifest, run, resume=False,
                              run_case=run_case, make_truth_cache=make_truth_cache)
    error = verification_error(recorded)
    if error:
        raise ValueError(error)
    return {"stage": "verify", "status": "complete", "output": str(stage_path),
            "cases": verification_summary(stage_path, recorded)}


def prepare_p5_smoke():
    """Enter BelowNormal in the actual worker before importing numeric code."""
    import ctypes

    if os.name != "nt":
        raise OSError("P5 smoke requires Windows BelowNormal process priority.")
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    handle = ctypes.c_void_p(kernel.GetCurrentProcess())
    below_normal = 0x4000
    if not kernel.SetPriorityClass(handle, below_normal) or kernel.GetPriorityClass(handle) != below_normal:
        raise OSError("Could not verify BelowNormal on the P5 smoke worker.")
    for key in THREAD_VARIABLES:
        os.environ[key] = "1"


def p5_smoke_stage(study, output, run_p5_smoke):
    allowed = ROOT / "outputs" / "p5-smoke"
    if not output.is_relative_to(allowed) or output == allowed:
        raise ValueError(f"Choose a new P5 smoke run directory beneath {allowed}.")
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    write_new_json(output / "manifest.json", {
        "schema": "adaptive-vs-fixed-p5-smoke-v1", "coordinate": study["verify"],
        "priority": "BelowNormal", "worker_processes": 1, "pid": os.getpid(),
        "invocation": invocation(), "provenance": provenance(study),
    })
    rows = []
    for record in run_p5_smoke(study):
        depth = record["lookahead_depth"]
        name = "p3.json" if depth is None else f"p5-depth{depth}.json"
        path = output / name
        write_new_json(path, record)
        rows.append({
            **{key: record[key] for key in (*JOB_KEYS, "lookahead_depth", "configuration_sha256",
                "startup_sha256", "j_over_t", "wall_seconds", "simulate_seconds", "replay_seconds",
                "mean_decision_compute_seconds", "last_receipt_seconds", "completed_full_scans",
                "duration_seconds", "scan_modes", "termination", "truth_cache_hit")},
            "decision_count": len(record["decision_timings"]),
            "artifact": str(path), "artifact_sha256": digest(path),
        })
    if [(row["policy"], row["lookahead_depth"]) for row in rows] != [("P3", None), ("P5", 1), ("P5", 2)]:
        raise ValueError("P5 smoke did not complete the three expected arms.")
    if len({row["startup_sha256"] for row in rows}) != 1:
        raise ValueError("P3 and P5 smoke startup geometry, evidence, or receipts differ.")
    baseline_loss = rows[0]["j_over_t"]
    for row in rows:
        row["j_over_t_difference_from_p3"] = row["j_over_t"] - baseline_loss
    summary = {
        "stage": "p5-smoke", "status": "complete", "output": str(output), "cases": rows,
        "wall_seconds": perf_counter() - started,
    }
    write_new_json(output / "summary.json", summary)
    return summary


def development_stage(study, output, args, run_case, make_truth_cache, groups):
    if args.shards > len(groups):
        raise ValueError(f"--shards exceeds the {len(groups)} paired development groups.")
    # Keep all policies for one paired world together when assigning shards.
    shard_groups = [group for index, group in enumerate(groups) if index % args.shards == args.shard]
    stage_path = output / "development"
    run = invocation()
    manifest = stage_manifest(stage_path, "development", study, groups, args.shards, run)
    recorded = execute_groups(stage_path, shard_groups, study, manifest, run, resume=args.resume,
                              run_case=run_case, make_truth_cache=make_truth_cache)
    return {
        "stage": "development", "status": "shard_complete", "output": str(stage_path),
        "shard": args.shard, "shards": args.shards, "shard_cases": len(recorded),
        "study_cases": manifest["planned_cases"],
        "recorded_case_wall_seconds": sum(row["wall_seconds"] for row in recorded),
        "recorded_replay_cases": sum(row["replayed_causal_loss"] for row in recorded),
    }


def report_stage(stage_path, stage, study, groups):
    planned = sum(map(len, groups))
    replay = replay_plan(study, groups, stage)
    manifest_path = stage_path / "manifest.json"
    summary = {"planned_cases": planned, "recorded_cases": 0, "status": "not_started",
               "causal_replay": {**replay, "recorded_cases": 0}}
    if not manifest_path.exists():
        return summary
    manifest = read_json(manifest_path)
    identity = manifest.get("provenance", {})
    signature = manifest.get("study_signature")
    if (manifest.get("schema") != SCHEMA or manifest.get("stage") != stage
            or manifest.get("planned_cases") != planned
            or not isinstance(identity, dict)
            or identity.get("study_sha256") != study_digest(study)
            or manifest.get("causal_replay") != replay
            or signature != stage_signature(identity, replay)):
        raise ValueError(f"Manifest does not match the declared study: {manifest_path}.")
    records = []
    replay_worlds = {world_key(world) for world in replay["worlds"]}
    for group in groups:
        replay_selected = world_key(group[0]) in replay_worlds
        for job in group:
            path = record_path(stage_path, job)
            if path.exists():
                records.append(read_result(path, job, signature, replay_selected))
    summary["causal_replay"]["recorded_cases"] = sum(row["replayed_causal_loss"] for row in records)
    summary.update(
        recorded_cases=len(records), status="complete" if len(records) == planned else "incomplete",
        recorded_case_wall_seconds=sum(row["wall_seconds"] for row in records),
    )
    if stage == "verify":
        summary["cases"] = verification_summary(stage_path, records)
        if len(records) == planned and (error := verification_error(records)):
            summary.update(status="failed_acceptance", error=error)
    return summary


def report(study, output, planned_groups):
    heldout = list(planned_groups(study, "heldout"))
    return {
        "output": str(output),
        "verify": report_stage(output / "verify", "verify", study, [verify_jobs(study)]),
        "development": report_stage(output / "development", "development", study,
                                    list(planned_groups(study, "development"))),
        "heldout": {
            "status": "locked_before_freeze",
            "planned_cases": sum(map(len, heldout)),
            "causal_replay": {**replay_plan(study, heldout, "heldout"), "recorded_cases": 0},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    phases.add_parser("declare", help="Validate configuration hashes and compile the declared mechanics.")
    verify = phases.add_parser("verify", help="Time the declared P0/P3 development pair once.")
    verify.add_argument("--output", type=Path, required=True, help="New directory for verification artifacts.")
    smoke = phases.add_parser("p5-smoke", help="Run P3 and P5 depths 1 and 2 on the seed 0 reference world.")
    smoke.add_argument("--output", type=Path, required=True, help="New run directory beneath outputs/p5-smoke/.")
    development = phases.add_parser("development", help="Run a shard of the declared development matrix.")
    development.add_argument("--output", type=Path, required=True, help="Directory shared by development shards.")
    development.add_argument("--shard", type=int, default=0, help="Zero-based shard index.")
    development.add_argument("--shards", type=int, default=4, help="Total number of shards (default: %(default)s).")
    development.add_argument("--resume", action="store_true", help="Reuse matching completed cases.")
    phases.add_parser("freeze", help="Reserved for a later author-approved freeze.")
    phases.add_parser("heldout", help="Locked until a later author-approved freeze.")
    report_parser = phases.add_parser("report", help="Inspect existing artifacts without running experiments.")
    report_parser.add_argument("--output", type=Path, required=True, help="Directory to inspect.")
    args = parser.parse_args()

    if args.phase in ("freeze", "heldout"):
        parser.error(f"{args.phase} is disabled before the author-approved freeze.")
    if args.phase == "development" and not 0 <= args.shard < args.shards:
        parser.error("--shards must be positive and --shard must be from 0 to --shards minus 1.")
    if args.phase == "p5-smoke":
        try:
            prepare_p5_smoke()
        except OSError as error:
            parser.error(str(error))

    from adaptive_vs_fixed_experiment import TruthCache, describe_study, load_study, planned_groups, run_case

    try:
        study = load_study()
        if args.phase == "declare":
            result = describe_study(study)
            result["causal_replay"] = {
                stage: replay_plan(study, planned_groups(study, stage), stage)
                for stage in ("development", "heldout")
            }
        elif args.phase == "report":
            result = report(study, args.output.resolve(), planned_groups)
        elif args.phase == "p5-smoke":
            from adaptive_vs_fixed_experiment import run_p5_smoke

            result = p5_smoke_stage(study, args.output.resolve(), run_p5_smoke)
        else:
            describe_study(study)
            output = args.output.resolve()
            if args.phase == "verify":
                result = verify_stage(study, output, run_case, TruthCache)
            else:
                groups = list(planned_groups(study, "development"))
                result = development_stage(study, output, args, run_case, TruthCache, groups)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
