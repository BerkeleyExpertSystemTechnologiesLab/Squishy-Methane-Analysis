"""Compute seed-paired descriptive ratios from saved exploratory development runs."""

from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPLORATORY_DOCS = ROOT / "docs/studies/adaptive-vs-fixed/exploratory"
GRID = ROOT / "outputs/adaptive-vs-fixed/development"
SPEEDS = {"r025": .25, "r100": 1., "r400": 4., "r800": 8., "r1600": 16.}
POLICIES = ("P0", "P3", "P4")
SCOPE = "EXPLORATORY – not pre-registered"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_cases(run, grid=GRID):
    plans = [read(run / f"shard-{i}-plan.json") for i in range(2)]
    plan = plans[0]
    if plan != plans[1] or plan["scope"] != SCOPE:
        raise ValueError("Exploratory plans disagree.")
    records = {}
    inputs = {}
    def accept(path, policy, speed, scenario, seed, duration, origin):
        row = read(path)
        wanted = (policy, speed, scenario, seed, "medium", duration)
        fields = ("policy", "speed", "scenario", "seed", "size", "duration_seconds")
        score = row["j_over_t"]
        if (tuple(row[k] for k in fields) != wanted or not math.isfinite(score) or score < 0
                or not math.isclose(row["j"] / duration, score, rel_tol=0, abs_tol=1e-12)
                or not row["startup_sha256"] or row["scan_modes"][0] != "FULL"):
            raise ValueError(f"Invalid analysis input {path}")
        if origin == "exploratory":
            if row["signature"] != plan["signature"] or row["scope"] != SCOPE:
                raise ValueError(f"Exploratory case signature mismatch: {path}")
            origin = row["origin"]
        elif row["study_signature"] != dev_manifest["study_signature"]:
            raise ValueError(f"Development case signature mismatch: {path}")
        key = (speed, scenario, seed, policy)
        checksum = digest(path)
        candidate = dict(row, origin=origin, input_sha256=checksum)
        if key in records:
            existing = records[key]
            for name in ("j_over_t", "startup_sha256", "configuration_sha256"):
                if existing[name] != candidate[name]:
                    raise ValueError(f"Exploratory and grid records disagree on {name}: {key}.")
        records[key] = candidate
        inputs[f"{'grid' if path.parent == grid / 'cases' else 'run'}/{path.name}"] = checksum

    expected = set()
    for shard in plan["shards"]:
        for item in shard:
            speed, scenario, seed = (item[k] for k in ("speed", "scenario", "seed"))
            for p in item["policies"]:
                name = f"{p}--{speed}--medium--{scenario}--seed-{seed}.json"
                expected.add(name)
                path = run / "cases" / name
                if path.is_file():
                    accept(path, p, speed, scenario, seed, item["duration_seconds"], "exploratory")

    dev_manifest = read(grid / "manifest.json")
    if dev_manifest["initial_invocation"]["head"] != plan["options"]["development_grid_commit"]:
        raise ValueError("Wrong development grid reference.")
    for speed in ("r025", "r100", "r400"):
        for scenario in ("continuous", "cessation"):
            for seed in range(5):
                for p in POLICIES if scenario == "continuous" else ("P0", "P3"):
                    path = grid / "cases" / f"{p}--{speed}--medium--{scenario}--seed-{seed}.json"
                    if path.is_file():
                        accept(path, p, speed, scenario, seed, 60., "development_grid")
    worlds = {}
    for (speed, scene, seed, _policy), row in records.items():
        key = speed, scene, seed
        if worlds.setdefault(key, row["startup_sha256"]) != row["startup_sha256"]:
            raise ValueError(f"Startup is not paired: {key}.")
    files = {p.name for p in (run / "cases").glob("*.json")}
    if files - expected:
        raise ValueError(f"Unexpected exploratory case names: {sorted(files - expected)}.")
    inputs["development_manifest"] = digest(grid / "manifest.json")
    return records, plan, inputs, len(files), len(expected)


def scores(records, speed, scenario, policy, seeds):
    return np.array([records[speed, scenario, seed, policy]["j_over_t"] for seed in seeds])


def paired_ratio(reference, candidate, draws, confidence):
    if len(reference) != len(candidate) or len(reference) == 0 or np.any(reference <= 0):
        raise ValueError("A paired ratio needs equal nonempty arrays and positive reference scores.")
    estimate = float(candidate.mean() / reference.mean())
    if len(reference) == 1:
        return estimate, None, None
    difference = candidate[draws].mean(axis=1) / reference[draws].mean(axis=1)
    alpha = (1. - confidence) / 2.
    return estimate, *(float(f) for f in np.quantile(difference, [alpha, 1 - alpha]))


def comparisons(records, plan):
    settings = plan["options"]["bootstrap"]
    rng = np.random.default_rng(settings["seed"])
    conf = settings["confidence"]
    def draws(seeds):
        return rng.integers(len(seeds), size=(settings["replicates"], len(seeds)))

    speed_rows = []
    for scenario in ("continuous", "cessation", "continuous_bridge", "cessation_bridge"):
        speed_set = ("r400",) if scenario.endswith("_bridge") else SPEEDS
        requested = 3 if scenario.endswith("_bridge") else 5
        for speed in speed_set:
            seeds = [s for s in range(requested) if all((speed, scenario, s, p) in records for p in ("P0", "P3"))]
            if not seeds:
                continue
            arrays = [scores(records, speed, scenario, policy, seeds) for policy in ("P0", "P3")]
            point, lo, hi = paired_ratio(*arrays, draws(seeds), conf)
            speed_rows.append(dict(scenario=scenario, speed=speed, target_ratio=SPEEDS[speed], candidate="P3",
                reference="P0", seeds=seeds, expected_pairs=requested, estimate=point, lower=lo, upper=hi,
                duration_seconds=records[speed, scenario, seeds[0], "P0"]["duration_seconds"],
                focus_runs=sum("FOCUS" in records[speed, scenario, s, "P3"]["scan_modes"] for s in seeds)))
    drift_rows = []
    alpha = (1. - conf) / 2.
    for speed in ("r100", "r400", "r1600"):
        for policy, reference in (("P3", "P0"), ("P4", "P0"), ("P4", "P3")):
            drift_seeds = [s for s in range(8) if all((speed, "drift", s, p) in records for p in (reference, policy))]
            both_seeds = [s for s in drift_seeds if all((speed, "continuous", s, p) in records for p in (reference, policy))]
            if not drift_seeds:
                continue
            arrays = [scores(records, speed, "drift", p, drift_seeds) for p in (reference, policy)]
            point, lo, hi = paired_ratio(*arrays, draws(drift_seeds), conf)
            row = dict(speed=speed, target_ratio=SPEEDS[speed], candidate=policy, reference=reference,
                       seeds=drift_seeds, expected_pairs=8, matched_seeds=both_seeds,
                       estimate=point, lower=lo, upper=hi, duration_seconds=records[speed, "drift", drift_seeds[0], "P0"]["duration_seconds"],
                       focus_runs=sum("FOCUS" in records[speed, "drift", s, policy]["scan_modes"] for s in drift_seeds),
                       reserve_rejections=sum(records[speed, "drift", s, policy]["recovery_reserve_rejections"] for s in drift_seeds))
            if both_seeds:
                for seed in both_seeds:
                    for arm in (reference, policy):
                        if records[speed, "continuous", seed, arm]["duration_seconds"] != row["duration_seconds"]:
                            raise ValueError("Drift and control time windows differ.")
                same_draws = draws(both_seeds)
                moving = [scores(records, speed, "drift", p, both_seeds) for p in (reference, policy)]
                stationary = [scores(records, speed, "continuous", p, both_seeds) for p in (reference, policy)]
                d_point, d_lower, d_upper = paired_ratio(*moving, same_draws, conf)
                s_point, s_lower, s_upper = paired_ratio(*stationary, same_draws, conf)
                delta = (moving[1][same_draws].mean(1) / moving[0][same_draws].mean(1)
                         - stationary[1][same_draws].mean(1) / stationary[0][same_draws].mean(1))
                delta_lo, delta_hi = np.quantile(delta, [alpha, 1 - alpha]) if len(both_seeds) > 1 else (None, None)
                row.update(drift_matched=[d_point, d_lower, d_upper], control_matched=[s_point, s_lower, s_upper],
                           ratio_change=[d_point - s_point, delta_lo, delta_hi])
            drift_rows.append(row)
    return speed_rows, drift_rows


def window_checks(records, speed_rows):
    checks = []
    for row in speed_rows:
        if not row["scenario"].endswith("_bridge"):
            continue
        speed, longer = row["speed"], row["scenario"]
        shorter = longer.removesuffix("_bridge")
        seeds = [s for s in row["seeds"] if all((speed, shorter, s, p) in records for p in ("P0", "P3"))]
        if not seeds:
            continue
        short, long = (float(scores(records, speed, scenario, "P3", seeds).mean()
                             / scores(records, speed, scenario, "P0", seeds).mean())
                       for scenario in (shorter, longer))
        long_ratios = {speed: long}
        for comparison_speed in ("r800", "r1600"):
            if all((comparison_speed, shorter, seed, policy) in records
                   for seed in seeds for policy in ("P0", "P3")):
                long_ratios[comparison_speed] = float(
                    scores(records, comparison_speed, shorter, "P3", seeds).mean()
                    / scores(records, comparison_speed, shorter, "P0", seeds).mean()
                )
        checks.append(dict(scenario=shorter, speed=speed, seeds=seeds, short=short, long=long,
                           change=long-short, matched_long_ratios=long_ratios))
    return checks


def write_csv(path, records):
    fields = ["scope", "origin", "speed", "scenario", "seed", "policy", "duration_seconds",
              "j", "j_over_t", "completed_full_scans", "last_receipt_seconds",
              "focus_scans", "recovery_reserve_rejections", "wall_seconds",
              "configuration_sha256", "startup_sha256", "input_sha256"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for _, row in sorted(records.items()):
            writer.writerow({**row, "scope": SCOPE, "focus_scans": row["scan_modes"].count("FOCUS")})


def snapshot(run, grid=GRID):
    records, plan, inputs, found, expected = read_cases(run, grid)
    speed, drift = comparisons(records, plan)
    elastic = run / "elastic-launch.json"
    scheduling = read(elastic) if elastic.is_file() else None
    status_paths = sorted(run.glob("elastic-worker-*-status.json")) if scheduling else [run / f"shard-{i}-status.json" for i in range(2)]
    return records, dict(
        scope=SCOPE, run=run.name, found=found, expected=expected,
        trial_origins=dict(Counter(row["origin"] for row in records.values())),
        plan_signature=plan["signature"], provisional_budget=plan["options"]["provisional_budget"],
        input_hashes=inputs, execution_inputs=plan["inputs"], environment=plan["environment"],
        speeds=plan["speeds"], seed_partitions=plan["options"]["seed_partitions"],
        bootstrap=plan["options"]["bootstrap"], drift_config=plan["options"]["drift"],
        near_unity_range=plan["options"]["near_unity_range"], speed_axis=speed, drift_axis=drift,
        window_checks=window_checks(records, speed),
        initial_launch=read(run / "launch.json"),
        scheduling=scheduling, status=[read(path) for path in status_paths],
    )
