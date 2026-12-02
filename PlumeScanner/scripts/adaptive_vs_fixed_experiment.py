"""Validate the declared study matrix and run development cases on the common scanner."""

from dataclasses import fields, replace
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from plume_focus.adaptive_vs_fixed_policy import full_raster_config, shared_allocation_config
from plume_focus.evidence_gated_execution import EvidenceGatedRunConfig
from plume_focus.full_fov_execution import run_full_fov, verify_replay
from plume_focus.physical_scan import compile_physical_scan
from plume_focus.recovery_reserve import RECOVERY_RESERVE_POLICY_ID
from plume_focus.recovery_reserve_execution import recovery_reserve_config
from plume_focus.sensing_counterfactual import TruthQuadrature
from plume_focus.sensing_session import configuration_hash
from plume_focus.sensing_session_v2 import PolicyConfigV2
from plume_focus.signal_belief import grid_positions


ROOT = Path(__file__).resolve().parents[1]
STUDY = "configs/adaptive-vs-fixed/study.json"
HASH_MANIFEST = "configs/adaptive-vs-fixed/SHA256SUMS"
DECLARATION = "docs/studies/adaptive-vs-fixed/DECLARATION.md"
REFERENCE = "configs/evidence-gated-focus/coarse-demo.json"
ALLOCATION = "configs/sensing-v2/coarse-full-startup.json"
POLICIES = {
    "P0": "full_raster",
    "P1": "static_corridor_segment_v2",
    "P2": "mass90_segment_v2",
    "P3": "evidence_gated_focus_loop_v3_candidate",
    "P4": RECOVERY_RESERVE_POLICY_ID,
}
WORLD_AXES = ("speeds", "sizes", "scenarios")
DEVELOPMENT_SEEDS = tuple(range(5))
HELDOUT_POLICIES = {"P0", "P3", "P4"}
P5_SMOKE_COORDINATE = {"speed": "r100", "size": "medium", "scenario": "continuous", "seed": 0}


def planned_groups(study, stage):
    """Enumerate paired worlds for planning, including the locked held-out matrix."""
    if stage == "development":
        seeds = study["development_seeds"]
        policies = set(study["policies"])
    elif stage == "heldout":
        low, high = study["sealed_seed_range_inclusive"]
        seeds = range(low, high + 1)
        policies = HELDOUT_POLICIES
    else:
        raise ValueError(f"Unknown matrix stage: {stage}.")
    groups = study["matrix"][stage]
    if not isinstance(groups, list) or not groups:
        raise ValueError(f"{stage}: expected a nonempty list of matrix groups.")
    allowed = {axis: set(study[axis]) for axis in WORLD_AXES}
    allowed["policies"] = policies
    seen = set()
    for group in groups:
        if not isinstance(group, dict) or set(group) - {"seed_count"} != set(allowed):
            raise ValueError(f"{stage}: matrix group must specify each axis and its policies.")
        for axis, values in allowed.items():
            selection = group[axis]
            if (not isinstance(selection, list) or not selection
                    or any(not isinstance(value, str) or value not in values for value in selection)
                    or len(set(selection)) != len(selection)):
                raise ValueError(f"{stage}: invalid or duplicate {axis} values.")
        seed_count = group.get("seed_count", len(seeds))
        if type(seed_count) is not int or not 1 <= seed_count <= len(seeds):
            raise ValueError(f"{stage}: seed_count is outside the declared partition.")
        worlds = product(*(group[axis] for axis in WORLD_AXES), seeds[:seed_count])
        for speed, size, scenario, seed in worlds:
            world = (speed, size, scenario, seed)
            if world in seen:
                raise ValueError(f"{stage}: repeated paired world {world}.")
            seen.add(world)
            yield [
                {"policy": policy, "speed": speed, "size": size, "scenario": scenario, "seed": seed}
                for policy in group["policies"]
            ]


def _heldout_counts(study):
    groups = list(planned_groups(study, "heldout"))
    count = sum(map(len, groups))
    pending = study["matrix"].get("heldout_added_after_s3", [])
    if pending not in ([], ["P5"]):
        raise ValueError("Only P5 may be projected after S3.")
    # P5 is planned on the main and mismatch worlds, and the blank diagnostic
    # remains a P0/P3 pair.
    additional = len(pending) * sum(group[0]["scenario"] != "blank" for group in groups)
    return count, count + additional


def load_study():
    """Read and validate the exact study input files listed in the manifest."""
    manifest_bytes = (ROOT / HASH_MANIFEST).read_bytes()
    recorded = {}
    for line in manifest_bytes.decode("ascii").splitlines():
        digest, path = line.split(maxsplit=1)
        if path in recorded:
            raise ValueError(f"Duplicate manifest entry: {path}")
        recorded[path] = digest
    if set(recorded) != {DECLARATION, STUDY, REFERENCE, ALLOCATION}:
        raise ValueError("Study hash manifest must identify the declaration, study and both reference configs.")
    payloads = {path: (ROOT / path).read_bytes() for path in recorded}
    for path, payload in payloads.items():
        if sha256(payload).hexdigest() != recorded[path]:
            raise ValueError(f"SHA-256 mismatch: {path}")
    study = json.loads(payloads[STUDY])
    if study["schema_version"] != 1 or study["artifact_type"] != "adaptive_vs_fixed_study_v1":
        raise ValueError("Unrecognized adaptive versus fixed study schema.")
    if study["policies"] != POLICIES:
        raise ValueError("Study policy identities differ from the declared adapters.")
    if study["development_seeds"] != list(DEVELOPMENT_SEEDS) or study["sealed_seed_range_inclusive"] != [1000, 1019]:
        raise ValueError("Study seed partitions differ from the reduced declaration.")
    reserve = study["recovery_reserve_seconds"]
    if type(reserve) not in (int, float) or not math.isfinite(reserve) or reserve < 0:
        raise ValueError("The study recovery reserve must be finite and nonnegative.")
    matrix = study.get("matrix")
    if (not isinstance(matrix, dict)
            or set(matrix) - {"heldout_added_after_s3"} != {"development", "heldout"}):
        raise ValueError("Study must declare the development and held-out matrices.")
    for _ in planned_groups(study, "development"):
        pass
    _heldout_counts(study)
    verify = study["verify"]
    for policy in ("P0", "P3"):
        _check_case(study, policy, verify["speed"], verify["size"], verify["scenario"], verify["seed"])
    study["reference_config"] = json.loads(payloads[REFERENCE])
    study["allocation_template"] = json.loads(payloads[ALLOCATION])["session"]["policy"]
    study["input_sha256"] = {**recorded, HASH_MANIFEST: sha256(manifest_bytes).hexdigest()}
    return study


def _check_case(study, policy, speed, size, scenario, seed):
    seeds = study["development_seeds"]
    if type(seed) is not int or seed not in DEVELOPMENT_SEEDS or seed not in seeds:
        raise ValueError("Execution accepts declared development seeds only.")
    if policy not in POLICIES or not any(
        policy in group["policies"] and speed in group["speeds"] and size in group["sizes"]
        and scenario in group["scenarios"] and seed in seeds[:group.get("seed_count")]
        for group in study["matrix"]["development"]
    ):
        raise ValueError("Case is outside the declared development matrix.")


def _instrument(reference, study, speed):
    scale = study["speeds"][speed]["mechanics_scale"]
    mechanics = reference.mechanics
    acquisition = reference.acquisition
    return replace(
        reference,
        profile_id=f"synthetic_adaptive_vs_fixed_{speed}_v1",
        provenance=replace(reference.provenance, note="Synthetic S0 speed axis with a shared detector; no hardware characterization."),
        mechanics=replace(
            mechanics,
            sweep_vertical_fov_per_second=mechanics.sweep_vertical_fov_per_second * scale,
            move_vertical_fov_per_second=mechanics.move_vertical_fov_per_second * scale,
            move_horizontal_fov_per_second=mechanics.move_horizontal_fov_per_second * scale,
        ),
        acquisition=replace(
            acquisition, cadence_hz=acquisition.cadence_hz * scale, **study["instrument"],
        ),
    )


def describe_study(study):
    """Compile full rasters and the fixed corridor without using study seeds."""
    config = EvidenceGatedRunConfig.from_dict(study["reference_config"])
    speeds = {}
    for speed, level in study["speeds"].items():
        profile = _instrument(config.session.instrument, study, speed)
        shape = profile.lattice_shape
        mask = np.ones(shape, dtype=bool)
        home = config.session.home_yx
        full = compile_physical_scan(mask, profile, scan_id="axis-full", started_at_seconds=0.0, current_position=home)
        next_full = compile_physical_scan(
            mask, profile, scan_id="axis-next-full", started_at_seconds=full.completed_at_seconds,
            current_position=full.final_position_yx, last_reading_at_seconds=full.samples[-1].acquired_at_seconds,
            return_home=home,
        )
        ratio = full.duration_seconds / config.session.half_life_seconds
        if len(full.samples) != math.prod(shape) or not math.isclose(ratio, level["target_ratio"], rel_tol=0.025):
            raise ValueError(f"{speed}: incomplete raster or compiled ratio outside 2.5% of the declared target.")
        if next_full.completed_at_seconds > study["duration_seconds"]:
            raise ValueError(f"{speed}: horizon cannot accommodate a post-startup fixed raster.")

        # Match the historical V2 named corridor mask and test it from the
        # same ending pose that all arms have after the startup raster.
        points = grid_positions(shape).reshape(*shape, 2)
        y0, x0, y1, x1 = study["allocation_template"]["corridor_yxyx"]
        corridor = (
            (points[..., 0] >= y0) & (points[..., 0] <= y1)
            & (points[..., 1] >= x0) & (points[..., 1] <= x1)
        )
        corridor_path = compile_physical_scan(
            corridor, profile, scan_id="axis-corridor", started_at_seconds=full.completed_at_seconds,
            current_position=full.final_position_yx, last_reading_at_seconds=full.samples[-1].acquired_at_seconds,
        )
        if (len(corridor_path.samples) < config.session.settings.minimum_readings
                or corridor_path.duration_seconds > config.session.settings.focus_seconds):
            raise ValueError(f"{speed}: fixed corridor is infeasible immediately after common startup.")
        speeds[speed] = {
            "target_ratio": level["target_ratio"],
            "compiled_ratio": ratio,
            "first_full_seconds": full.duration_seconds,
            "repeat_full_with_return_seconds": next_full.duration_seconds,
            "corridor_after_startup_seconds": corridor_path.duration_seconds,
            "full_readings": len(full.samples),
            "cadence_hz": profile.acquisition.cadence_hz,
            "sweep_vertical_fov_per_second": profile.mechanics.sweep_vertical_fov_per_second,
            "instrument_sha256": profile.digest,
        }
    sizes = {
        size: {
            "model_source_sigma_fov": config.session.model.source_sigma * scale,
            "truth_base_sigma_pixels": config.source.base_sigma * scale,
            "truth_diffusion_pixels_per_frame": config.source.diffusion_per_frame * scale,
        }
        for size, scale in study["sizes"].items()
    }
    heldout_cases, heldout_after_s3 = _heldout_counts(study)
    return {
        "input_sha256": study["input_sha256"],
        "duration_seconds": study["duration_seconds"],
        "model_decay_half_life_seconds": config.session.half_life_seconds,
        "policies": study["policies"],
        "recovery_reserve_seconds": study["recovery_reserve_seconds"],
        "speeds": speeds,
        "sizes": sizes,
        "verify": study["verify"],
        "planned_development_cases": sum(map(len, planned_groups(study, "development"))),
        "planned_heldout_cases": heldout_cases,
        "planned_heldout_cases_after_s3": heldout_after_s3,
    }


def _build_case(study, policy, speed, size, scenario, seed):
    base = EvidenceGatedRunConfig.from_dict(study["reference_config"])
    scene = study["scenarios"][scenario]
    scale = study["sizes"][size]
    instrument = _instrument(base.session.instrument, study, speed)
    model = replace(base.model, source_sigma=base.model.source_sigma * scale)
    session = replace(base.session, instrument=instrument, model=model)
    theta = math.radians(scene["rotation_degrees"])
    y, x = base.source.wind_velocity
    factor = scene["wind_scale"]
    velocity = (
        factor * (y * math.cos(theta) + x * math.sin(theta)),
        factor * (x * math.cos(theta) - y * math.sin(theta)),
    )
    phases = {}
    if seed != 0:
        names = ("lateral_phase", "amplitude_phase", "shimmer_phase")
        phases = dict(zip(names, np.random.default_rng(seed).uniform(0, 2 * math.pi, len(names)).tolist()))
    source = replace(
        base.source, wind_velocity=velocity, base_sigma=base.source.base_sigma * scale,
        diffusion_per_frame=base.source.diffusion_per_frame * scale, signal_scale=scene["signal_scale"], **phases,
    )
    wind = base.wind
    if scene["matched_wind"]:
        wind = replace(wind, velocity_yx=tuple(v * source.fps / (n - 1) for v, n in zip(velocity, source.shape)))
    config = replace(
        base, session=session, source=source, wind=wind, seed=seed, duration_seconds=study["duration_seconds"],
        simulated_noise_std=study["simulated_noise_std"], cessation_seconds=scene["cessation_seconds"],
    )
    if policy == "P0":
        return full_raster_config(config)
    if policy == "P3":
        return config
    if policy == "P4":
        return recovery_reserve_config(config, reserve_seconds=study["recovery_reserve_seconds"])
    allocation = {field.name: study["allocation_template"][field.name] for field in fields(PolicyConfigV2)}
    allocation["policy_id"] = POLICIES[policy]
    return shared_allocation_config(config, PolicyConfigV2._from_fields(allocation))


def _startup_hash(record):
    plan = record["scans"][0]["plan"]
    geometry = (
        "started_at_seconds", "completed_at_seconds", "start_position_yx", "final_position_yx",
        "segments", "samples", "requested_cells", "swept_cells", "instrument_hash",
    )
    startup_events = []
    for event in record["events"][1:]:
        startup_events.append(event)
        if event["operation"] == "finish_scan":
            break
    return configuration_hash({"path": {name: plan[name] for name in geometry}, "events": startup_events})


def _truth_parameters(config):
    return {
        "start": 0.0,
        "horizon": config.duration_seconds,
        "latent_shape": config.model.grid_shape,
        "shape": config.evaluation_shape,
        "step": config.evaluation_step_seconds,
        "temporal_rule": "left_endpoint_v1",
        "breakpoints": (),
    }


def _build_truth(config):
    return TruthQuadrature(config.build_source(), **_truth_parameters(config))


class TruthCache:
    """Retain evaluator truth for one paired world inside a shard."""

    def __init__(self):
        self._entry = None
        self.hits = 0
        self.misses = 0

    def get(self, world, config):
        # The current policy bindings share the inherited source builder. Check
        # both implementations and all its inputs before reusing evaluator truth.
        contract = (
            type(config).build_source,
            type(config.source).build,
            configuration_hash({
                "source": config.source.to_dict(),
                "cessation_seconds": config.cessation_seconds,
                "active_windows": config.active_windows,
                "quadrature": _truth_parameters(config),
            }),
        )
        if self._entry is not None:
            cached_world, cached_contract, cached_truth = self._entry
            if world == cached_world:
                if contract != cached_contract:
                    raise ValueError(f"Evaluator truth differs among policies in paired world {world}.")
                self.hits += 1
                return cached_truth, True

        truth = _build_truth(config)
        self._entry = (world, contract, truth)
        self.misses += 1
        return truth, False


def run_case(study, policy, speed, size, scenario, seed, *, verify=False, truth_cache=None, replay=False):
    """Run one declared development case and optionally replay its causal evidence."""
    _check_case(study, policy, speed, size, scenario, seed)
    if verify and (policy not in ("P0", "P3") or study["verify"] != {
        "speed": speed, "size": size, "scenario": scenario, "seed": seed,
    }):
        raise ValueError("Replay verification is restricted to the declared reference pair.")
    start = perf_counter()
    config = _build_case(study, policy, speed, size, scenario, seed)
    return _execute_case(config, policy, speed, size, scenario, seed, start,
                         verify=verify, truth_cache=truth_cache, replay=replay)


def run_p5_smoke(study):
    """Run only the opt-in seed-0 P3/P5 engineering comparison."""
    from plume_focus.info_gain_execution import info_gain_config
    from plume_focus.info_gain_policy import InfoGainSettings

    if study["verify"] != P5_SMOKE_COORDINATE:
        raise ValueError("P5 smoke requires the r100/medium/continuous/seed 0 reference coordinate.")
    coordinate = P5_SMOKE_COORDINATE
    _check_case(study, "P3", **coordinate)
    cache = TruthCache()
    for policy, depth in (("P3", None), ("P5", 1), ("P5", 2)):
        start = perf_counter()
        config = _build_case(study, "P3", **coordinate)
        if depth is not None:
            config = info_gain_config(config, settings=InfoGainSettings(
                tau_seconds=config.session.half_life_seconds / math.log(2),
                concentration_threshold=config.session.settings.threshold,
                lookahead_depth=depth,
            ), reserve_seconds=study["recovery_reserve_seconds"])
        result = _execute_case(config, policy, **coordinate, start=start, verify=True,
                               truth_cache=cache, capture_decisions=True)
        if not math.isfinite(result["j_over_t"]) or result["j_over_t"] < 0:
            raise ValueError(f"Invalid P5 smoke J/T for {policy} depth {depth}.")
        yield {**result, "lookahead_depth": depth}


def _execute_case(config, policy, speed, size, scenario, seed, start, *, verify=False,
                  truth_cache=None, replay=False, capture_decisions=False):
    truth_start = perf_counter()
    if truth_cache is None:
        truth = _build_truth(config)
        truth_cache_hit = None
    else:
        truth, truth_cache_hit = truth_cache.get((seed, scenario, size, speed), config)
    truth_seconds = perf_counter() - truth_start
    run_args = {"truth": truth, "reuse_clean_readings": True}
    decision_timings = []
    if capture_decisions:
        run_args["decision_timings"] = decision_timings
    record = run_full_fov(config, **run_args)
    scans = record["scans"]
    if not scans or not scans[0]["startup_complete"] or scans[0]["plan"]["mode"] != "FULL":
        raise ValueError("Case failed its shared complete FULL startup.")
    end = scans[-1]["receipt"]["received_at_seconds"]
    if end > config.duration_seconds + 1e-9 or record["termination"] == "source_exhausted":
        raise ValueError("Case violated the common horizon or lost truth coverage.")
    if not math.isclose(sum(row["duration"] for row in record["quadrature_samples"]), config.duration_seconds, abs_tol=1e-9):
        raise ValueError("Causal loss did not cover the common horizon.")
    startup_hash = _startup_hash(record)
    replay_seconds = None
    replayed = verify or replay
    if replayed:
        replay_start = perf_counter()
        verify_replay(record, truth=truth)
        replay_seconds = perf_counter() - replay_start
    result = {
        "policy": policy, "speed": speed, "size": size, "scenario": scenario, "seed": seed,
        "configuration_sha256": record["configuration_hash"],
        "startup_sha256": startup_hash,
        "duration_seconds": config.duration_seconds,
        "j_over_t": record["J_over_T"],
        "j": record["J"],
        "truth_seconds": truth_seconds,
        "truth_cache_hit": truth_cache_hit,
        "simulate_seconds": record["offline_seconds"],
        "replay_seconds": replay_seconds,
        "replayed_causal_loss": replayed,
        "scan_modes": [scan["plan"]["mode"] for scan in scans],
        "delivered_readings": sum(len(scan["readings"]) for scan in scans),
        "completed_full_scans": record["completed_full_scans"],
        "last_receipt_seconds": end,
        "idle_tail_seconds": max(0.0, config.duration_seconds - end),
        "termination": record["termination"],
        "recovery_reserve_rejections": sum(
            event["operation"] == "plan_next" and event["plan"]["reason"] == "recovery_reserve_insufficient"
            for event in record["events"]
        ),
    }
    result["wall_seconds"] = perf_counter() - start
    if verify:
        result["execution"] = record
    if capture_decisions:
        result["decision_timings"] = decision_timings
        result["mean_decision_compute_seconds"] = (
            sum(row["compute_seconds"] for row in decision_timings) / len(decision_timings)
        )
    return result
