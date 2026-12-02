"""Render completed exploratory recordings and add grid media when available."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

from adaptive_exploratory_animate import (
    digest, emit, read_json, regime_data, regime_frames, replay_jobs,
    replay_pair, replay_path, representative,
)
from adaptive_exploratory_hardware import write_annotated_map
from adaptive_exploratory_style import EXPLORATORY


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/studies/adaptive-vs-fixed/exploratory"
DEVELOPMENT = ROOT / "outputs/adaptive-vs-fixed/development"
BASE_STUDY = ROOT / "configs/adaptive-vs-fixed/study.json"
MAP_INPUTS = ("manifest.json", "summary.csv", "dev_regime_map.png")


def lower_priority():
    if os.name == "nt":
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        handle = ctypes.c_void_p(kernel.GetCurrentProcess())
        if not kernel.SetPriorityClass(handle, 0x4000) or kernel.GetPriorityClass(handle) != 0x4000:
            raise OSError("Could not verify BelowNormal rendering priority.")
    cv2.setNumThreads(1)


def run_plan(run):
    plans = [read_json(run / f"shard-{index}-plan.json") for index in (0, 1)]
    if plans[0] != plans[1] or plans[0]["scope"] != EXPLORATORY:
        raise ValueError("Expected a single exploratory plan shared by both shards.")
    return plans[0]


def has_pair(run, signature, speed, scenario, seed):
    completed = []
    for policy in ("P0", "P3"):
        recording = replay_path(run / "recordings", speed, scenario, seed, policy)
        case_path = run / "cases" / recording.name
        if not case_path.is_file():
            continue
        case = read_json(case_path)
        expected = {
            "scope": EXPLORATORY, "signature": signature, "speed": speed, "scenario": scenario,
            "seed": seed, "policy": policy, "size": "medium",
        }
        if any(case.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Case does not match the planned replay: {case_path}")
        if not case.get("recording_sha256"):
            raise ValueError(f"Completed replay case lacks recording checksums: {case_path}")
        for extension in (".json", ".npz"):
            published = recording.with_suffix(extension)
            if not published.is_file() or digest(published) != case["recording_sha256"].get(extension):
                raise ValueError(f"Completed recording checksum mismatch: {published}")
        saved = read_json(recording)
        fields = ("j_over_t", "startup_sha256", "target_ratio", "duration_seconds")
        if any(saved.get(key) != case[key] for key in [*expected, *fields]):
            raise ValueError(f"Recording metadata differs from the completed case: {recording}")
        completed.append(case)
    if len(completed) == 2 and completed[0]["startup_sha256"] != completed[1]["startup_sha256"]:
        raise ValueError(f"Replay does not share startup observations at {speed}, {scenario}, seed {seed}.")
    return len(completed) == 2


def availability(args, plan):
    options = plan["options"]
    seeds = options["seed_partitions"]["drift"]
    fast_seed = options["fast_slow_recording_seed"]
    drift_speed = options["side_by_side_speed"]
    if any(type(seed) is not int or seed not in range(8) for seed in seeds):
        raise ValueError("Unexpected drift seed partition.")
    if type(fast_seed) is not int or fast_seed not in range(5):
        raise ValueError("Unexpected fast-versus-slow seed.")
    drift_seeds = [seed for seed in seeds if has_pair(args.run, plan["signature"], drift_speed, "drift", seed)]
    fast_ready = {speed: has_pair(args.run, plan["signature"], speed, "continuous", fast_seed)
                  for speed in ("r025", "r1600")}
    missing_map = [name for name in MAP_INPUTS if not (args.development / name).is_file()]
    if not missing_map:
        manifest = read_json(args.development / "manifest.json")
        if manifest["initial_invocation"]["head"] != options["development_grid_commit"]:
            raise ValueError("The development figure belongs to a different study run.")
    return {
        "drift_speed": drift_speed, "drift_pair_seeds": drift_seeds,
        "drift_pending_seeds": [seed for seed in seeds if seed not in drift_seeds],
        "speed_pair_seed": fast_seed, "speed_pairs": fast_ready, "missing_grid_artifacts": missing_map,
    }


def store_receipt(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(encoded)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def media_key(sources, context, scripts):
    payload = json.dumps([sources, context, scripts], sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def reusable(previous, signature, paths):
    if previous.get("media_signature") != signature:
        return False
    entries = previous["files"]
    return all(path.is_file() and entries[extension]["path"] == str(path.resolve())
               and entries[extension]["sha256"] == digest(path) for extension, path in paths.items())


def render(args, plan, ready):
    lower_priority()
    hardware = read_json(args.hardware)
    if hardware.get("marking") != EXPLORATORY:
        raise ValueError("Expected exploratory hardware timing numbers.")
    prior = read_json(args.receipt) if args.receipt.is_file() else {}
    previous = prior.get("assets", {}) if prior.get("run_signature") == plan["signature"] else {}
    receipt = {
        "scope": EXPLORATORY, "run_signature": plan["signature"], "availability": ready,
        "assets": {name: {"state": "pending"} for name in
                   ("side_by_side", "fast_vs_slow", "hardware_position", "regime_map_build")},
    }
    scripts = {name: digest(ROOT / "scripts" / name) for name in (
        "adaptive_exploratory_animate.py", "adaptive_exploratory_hardware.py", "adaptive_exploratory_style.py",
    )}

    def finish(name, signature, result):
        receipt["assets"][name] = {"state": "complete", "media_signature": signature, **result}
        store_receipt(args.receipt, receipt)

    group, selection = {}, None
    path = args.run / "recordings"
    chosen_seeds = ready["drift_pair_seeds"]
    if chosen_seeds:
        speed = ready["drift_speed"]
        chosen, selection = representative(path, speed, "drift", chosen_seeds)
        group["side_by_side"] = [replay_pair(path, speed, "drift", chosen)]
    if all(ready["speed_pairs"].values()):
        group["fast_vs_slow"] = [replay_pair(path, speed, "continuous", ready["speed_pair_seed"])
                                 for speed in ready["speed_pairs"]]
    for name, frames, sources, details in replay_jobs(group, hardware, args.hardware, selection):
        signature = media_key(sources, details, scripts)
        paths = {extension: args.output / f"{name}.{extension}" for extension in ("mp4", "gif")}
        old = previous.get(name, {})
        result = old if reusable(old, signature, paths) else emit(frames, args.output, name, sources, details)
        finish(name, signature, result)

    if not ready["missing_grid_artifacts"]:
        cells, order, speeds, sizes, count, sources = regime_data(args.development)
        sources[args.hardware.name] = digest(args.hardware)
        name = "hardware_position"
        signature = media_key(sources, {"study_sha256": digest(BASE_STUDY)}, scripts)
        old = previous.get(name, {})
        if reusable(old, signature, {"png": args.overlay}):
            finish(name, signature, old)
        else:
            write_annotated_map(args.development / "dev_regime_map.png", args.overlay, hardware, BASE_STUDY)
            finish(name, signature, {"files": {"png": {"path": str(args.overlay.resolve()),
                                                       "sha256": digest(args.overlay)}}})
        name = "regime_map_build"
        details = {"cells": len(order), "development_runs": count}
        signature = media_key(sources, details, scripts)
        paths = {extension: args.output / f"{name}.{extension}" for extension in ("mp4", "gif")}
        old = previous.get(name, {})
        if reusable(old, signature, paths):
            finish(name, signature, old)
        else:
            frames = regime_frames(cells, order, speeds, sizes, count, hardware)
            finish(name, signature, emit(frames, args.output, name, sources, details))
    store_receipt(args.receipt, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--development", type=Path, default=DEVELOPMENT)
    parser.add_argument("--hardware", type=Path, default=DOCS / "hardware.json")
    parser.add_argument("--output", type=Path, default=DOCS / "figures")
    parser.add_argument("--overlay", type=Path, default=DOCS / "hardware_position.png")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.receipt is None:
        args.receipt = args.run / "media_receipt.json"
    if args.overlay.resolve() == (args.development / "dev_regime_map.png").resolve():
        parser.error("The annotated map requires a separate output path.")
    plan = run_plan(args.run)
    ready = availability(args, plan)
    result = ready if args.plan_only else render(args, plan, ready)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
