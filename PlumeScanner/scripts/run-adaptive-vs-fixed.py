"""Declare and run the opt-in adaptive versus fixed scanning study."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
from itertools import product
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "adaptive-vs-fixed-s0-v1"
VERIFY_POLICIES = ("P0", "P3")
JOB_KEYS = ("policy", "speed", "size", "scenario", "seed")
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
    reference = {key: study["verify"][key] for key in JOB_KEYS[1:]}
    return [{"policy": policy, **reference} for policy in VERIFY_POLICIES]


def development_groups(study):
    # Keep all policies for one paired world together when assigning shards.
    for speed, size, scenario, seed in product(
        sorted(study["speeds"]), sorted(study["sizes"]), sorted(study["scenarios"]),
        study["development_seeds"],
    ):
        yield [
            {"policy": policy, "speed": speed, "size": size, "scenario": scenario, "seed": seed}
            for policy in sorted(study["policies"])
        ]


def record_path(stage_path, job):
    labels = [job[key] for key in JOB_KEYS[:-1]]
    if any(re.fullmatch(r"[A-Za-z0-9_-]+", label) is None for label in labels):
        raise ValueError(f"Unsafe study identifier in {job}.")
    # A double separator is unambiguous even when a label itself contains a hyphen.
    if any("--" in label or label.startswith("-") or label.endswith("-") for label in labels):
        raise ValueError(f"Ambiguous study identifier in {job}.")
    name = "--".join([*labels, f"seed-{job['seed']}"])
    return stage_path / "cases" / f"{name}.json"


def check_result(result, job):
    if not isinstance(result, dict) or any(result.get(key) != value for key, value in job.items()):
        raise ValueError(f"Result does not match its declared study coordinate: {job}.")
    wall = result.get("wall_seconds")
    if type(wall) not in (float, int) or not math.isfinite(wall) or wall < 0:
        raise ValueError(f"Invalid wall_seconds for {job}.")


def read_result(path, job, signature):
    record = read_json(path)
    if record.get("schema") != SCHEMA or record.get("study_signature") != signature:
        raise ValueError(f"Incompatible recorded case: {path}.")
    check_result(record, job)
    return record


def stage_manifest(stage_path, stage, study, planned, shards, run):
    identity = provenance(study)
    signature = study_digest(identity)
    metadata_record = {
        "schema": SCHEMA, "stage": stage, "study_signature": signature,
        "planned_cases": planned, "shards": shards, "provenance": identity,
    }
    path = stage_path / "manifest.json"
    try:
        write_new_json(path, {**metadata_record, "initial_invocation": run})
    except FileExistsError:
        prior = read_json(path)
        if any(prior.get(key) != value for key, value in metadata_record.items()):
            raise ValueError(f"Study, code, environment or shard count differs from {path}.") from None
    return signature


def execute_jobs(stage_path, jobs, signature, resume, run, run_case, study):
    recorded = []
    if not resume:
        existing = next((record_path(stage_path, job) for job in jobs
                         if record_path(stage_path, job).exists()), None)
        if existing is not None:
            raise FileExistsError(f"Existing case {existing}. Use --resume for development.")
    for job in jobs:
        path = record_path(stage_path, job)
        if resume and path.exists():
            record = read_result(path, job, signature)
        else:
            result = run_case(study, **job)
            check_result(result, job)
            record = {
                **result, "schema": SCHEMA, "study_signature": signature, "invocation": run,
            }
            write_new_json(path, record)
        recorded.append(record)
    return recorded


def verification_error(records):
    if any(record.get("replayed_causal_loss") is not True for record in records):
        return "Causal-loss replay failed for the verification pair."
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
                                                "startup_sha256", "replayed_causal_loss")},
            "artifact": str(path), "artifact_sha256": digest(path),
        })
    return rows


def verify_stage(study, output, run_case):
    output.mkdir(parents=True, exist_ok=False)
    stage_path = output / "verify"
    jobs = verify_jobs(study)
    run = invocation()
    signature = stage_manifest(stage_path, "verify", study, len(jobs), 1, run)
    def verify_case(study, **job):
        return run_case(study, **job, verify=True)

    recorded = execute_jobs(stage_path, jobs, signature, False, run, verify_case, study)
    error = verification_error(recorded)
    if error:
        raise ValueError(error)
    return {"stage": "verify", "status": "complete", "output": str(stage_path),
            "cases": verification_summary(stage_path, recorded)}


def development_stage(study, output, args, run_case):
    groups = list(development_groups(study))
    if args.shards > len(groups):
        raise ValueError(f"--shards exceeds the {len(groups)} paired development groups.")
    jobs = [job for index, group in enumerate(groups) if index % args.shards == args.shard
            for job in group]
    planned = sum(map(len, groups))
    stage_path = output / "development"
    run = invocation()
    signature = stage_manifest(stage_path, "development", study, planned, args.shards, run)
    recorded = execute_jobs(stage_path, jobs, signature, args.resume, run, run_case, study)
    return {
        "stage": "development", "status": "shard_complete", "output": str(stage_path),
        "shard": args.shard, "shards": args.shards, "shard_cases": len(recorded),
        "study_cases": planned, "recorded_case_wall_seconds": sum(row["wall_seconds"] for row in recorded),
    }


def report_stage(stage_path, stage, study, jobs):
    manifest_path = stage_path / "manifest.json"
    summary = {"planned_cases": len(jobs), "recorded_cases": 0, "status": "not_started"}
    if not manifest_path.exists():
        return summary
    manifest = read_json(manifest_path)
    identity = manifest.get("provenance", {})
    signature = manifest.get("study_signature")
    if (manifest.get("schema") != SCHEMA or manifest.get("stage") != stage
            or manifest.get("planned_cases") != len(jobs)
            or identity.get("study_sha256") != study_digest(study)
            or signature != study_digest(identity)):
        raise ValueError(f"Manifest does not match the declared study: {manifest_path}.")
    records = []
    for job in jobs:
        path = record_path(stage_path, job)
        if path.exists():
            records.append(read_result(path, job, signature))
    summary.update(
        recorded_cases=len(records), status="complete" if len(records) == len(jobs) else "incomplete",
        recorded_case_wall_seconds=sum(row["wall_seconds"] for row in records),
    )
    if stage == "verify":
        summary["cases"] = verification_summary(stage_path, records)
        if len(records) == len(jobs) and (error := verification_error(records)):
            summary.update(status="failed_acceptance", error=error)
    return summary


def report(study, output):
    return {
        "output": str(output),
        "verify": report_stage(output / "verify", "verify", study, verify_jobs(study)),
        "development": report_stage(output / "development", "development", study,
                                    [job for group in development_groups(study) for job in group]),
        "heldout": {"status": "locked_at_s0"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    phases.add_parser("declare", help="Validate configuration hashes and compile the declared mechanics.")
    verify = phases.add_parser("verify", help="Time the declared P0/P3 development pair once.")
    verify.add_argument("--output", type=Path, required=True, help="New directory for verification artifacts.")
    development = phases.add_parser("development", help="Run a shard of the declared development matrix.")
    development.add_argument("--output", type=Path, required=True, help="Directory shared by development shards.")
    development.add_argument("--shard", type=int, default=0, help="Zero-based shard index.")
    development.add_argument("--shards", type=int, default=1, help="Total number of shards.")
    development.add_argument("--resume", action="store_true", help="Reuse matching completed cases.")
    phases.add_parser("freeze", help="Reserved for a later author-approved freeze.")
    phases.add_parser("heldout", help="Locked until a later author-approved freeze.")
    report_parser = phases.add_parser("report", help="Inspect existing artifacts without running experiments.")
    report_parser.add_argument("--output", type=Path, required=True, help="Directory to inspect.")
    args = parser.parse_args()

    if args.phase in ("freeze", "heldout"):
        parser.error(f"{args.phase} is disabled in S0. A later author-approved freeze must enable held-out execution.")
    if args.phase == "development" and not 0 <= args.shard < args.shards:
        parser.error("--shards must be positive and --shard must be from 0 to --shards minus 1.")

    from adaptive_vs_fixed_experiment import describe_study, load_study, run_case

    try:
        study = load_study()
        if args.phase == "declare":
            result = describe_study(study)
        elif args.phase == "report":
            result = report(study, args.output.resolve())
        else:
            describe_study(study)
            output = args.output.resolve()
            if args.phase == "verify":
                result = verify_stage(study, output, run_case)
            else:
                result = development_stage(study, output, args, run_case)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
