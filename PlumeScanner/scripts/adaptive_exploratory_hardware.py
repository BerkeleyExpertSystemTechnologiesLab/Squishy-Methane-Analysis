"""Place a documented, unmeasured hardware timing proxy on the development axis."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import time

import numpy as np

from plume_focus.physical_scan import compile_physical_scan
from plume_focus.sensing_session import (
    FovMapping,
    InstrumentProfileV1,
    ProfileAcquisition,
    ProfileFootprint,
    ProfileMechanics,
    ProfileProvenance,
    ProfileRetrieval,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/adaptive-vs-fixed-exploratory/hardware.json"
EXPLORATORY = ROOT / "docs/studies/adaptive-vs-fixed/exploratory"
DEVELOPMENT = ROOT / "outputs/adaptive-vs-fixed/development"
WATERMARK = "EXPLORATORY – not pre-registered"


def compile_hardware(config, profile_name, maximum_pitch):
    """Compile a complete mask from study home, excluding a subsequent return home."""
    height = config["fov_height_degrees"]
    width = config["fov_width_degrees"]
    diameter = config["footprint_diameter_degrees"]
    rows, columns = math.ceil(height / maximum_pitch), math.ceil(width / maximum_pitch)
    vertical_speed = 1 / config["full_height_pass_seconds"]
    horizontal_speed = 1 / (columns * config["horizontal_adjacent_column_seconds"])
    cadence = rows * vertical_speed
    slot = 1 / cadence
    profile = InstrumentProfileV1(
        profile_id=f"exploratory_hardware_{profile_name}_v1",
        provenance=ProfileProvenance(
            "synthetic", "User-supplied field of view and footprint, with unmeasured timing assumptions."
        ),
        coordinate_frame="normalized_fov_yx",
        mapping=FovMapping("degree", (-height / 2, -width / 2), (height, width)),
        lattice_shape=(rows, columns),
        footprint=ProfileFootprint(diameter / height, diameter / width, "clipped_fov"),
        scan_mode="column",
        mechanics=ProfileMechanics(vertical_speed, vertical_speed, horizontal_speed,
                                   config["settling_seconds_per_visit"]),
        acquisition=ProfileAcquisition(cadence, cadence, slot * config["exposure_fraction_of_slot"]),
        retrieval=ProfileRetrieval(
            "beam_integrated_concentration", "synthetic_concentration_path", "unused by timing-only compilation",
            "timing_assumptions_v1", "exposure_midpoint_approximation",
            "The compiler uses a clipped rectangular bounding footprint. No readings are acquired or calibrated."
        ),
    )
    plan = compile_physical_scan(
        np.ones(profile.lattice_shape, dtype=bool), profile, scan_id=profile_name,
        started_at_seconds=0, current_position=tuple(config["home_yx"]),
    )
    if len(plan.samples) != rows * columns or plan.requested_cells != plan.swept_cells:
        raise ValueError("Compiled frame did not cover the entire requested lattice.")
    elapsed_by_kind = defaultdict(float)
    for segment in plan.segments:
        elapsed_by_kind[segment.kind] += segment.completed_at_seconds - segment.started_at_seconds
    return {
        "profile": profile.to_dict(),
        "profile_sha256": profile.digest,
        "compiled_frame_seconds": plan.duration_seconds,
        "seconds_by_segment_kind": dict(elapsed_by_kind),
        "row_pitch_degrees": height / rows,
        "column_pitch_degrees": width / columns,
        "sample_count": len(plan.samples),
        "slot_seconds": slot,
        "integration_seconds": profile.acquisition.integration_seconds,
        "r_by_half_life_seconds": {str(tau): plan.duration_seconds / tau for tau in config["half_lives_seconds"]},
    }


def build_result(config_path):
    started = time.perf_counter()
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    diameter = config["footprint_diameter_degrees"]
    nominal = compile_hardware(config, "nominal", diameter)
    fine_pitch = compile_hardware(config, "circular_pitch", diameter / math.sqrt(2))
    return {
        "marking": WATERMARK,
        "status": "documented_basis_for_assumption_only_not_hardware_characterization",
        "geometry": {key: config[key] for key in (
            "fov_height_degrees", "fov_width_degrees", "footprint_diameter_degrees"
        )},
        "provenance": {
            "geometry": "User supplied 340° × 90° travel and an approximately 8° footprint. No calibrated hardware profile was found.",
            "timing_basis": "docs/specs/instrument-profile-v1.md (Historical mapping): the May simulation used a 1 s full-height pass and 0.05 s adjacent-column step. The code transfers these two durations to the new angular lattice as assumptions.",
            "dwell": "No characterized stationary dwell found. The column sweep samples continuously. The commanded time per sample follows from the row pitch and pass time. The assumed detector just sustains that cadence, with integration of half a slot.",
            "motion": "Constant speed, zero settling/acceleration, vertical transit at sweep speed, no horizontal wrap. Corner home matches the synthetic study start. Excludes repositioning for the next frame.",
            "footprint": "Nominal pitch at most 8° in both axes. The compiler uses a rectangular bounding footprint. The denser sensitivity caps center spacing at 8°/√2 to cover the corners of each cell for ideal circular footprints in the angular plane; every new adjacent column still costs an assumed 0.05 s.",
            "ratio": "T_full / tau, using the whole compiled duration from home. The 6 s half-life is the synthetic estimator setting. The 60 and 300 s denominators are sensitivity values.",
        },
        "config_sha256": sha256(config_bytes).hexdigest(),
        "compiler_source_sha256": sha256((ROOT / "src/plume_focus/physical_scan.py").read_bytes()).hexdigest(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "nominal": nominal,
        "circular_pitch_sensitivity": fine_pitch,
        "elapsed_seconds": time.perf_counter() - started,
    }


def write_annotated_map(source, output, result, study_path):
    """Keep the source image intact and add the hardware positions on a log-scale strip."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FixedLocator, NullFormatter
    from PIL import Image

    from adaptive_exploratory_style import COLORS, apply_style, stamp

    apply_style()
    with Image.open(source) as original:
        source_image = original.convert("RGB")
    study = json.loads(study_path.read_bytes())
    grid_ratios = sorted(level["target_ratio"] for level in study["speeds"].values())
    ratios = result["nominal"]["r_by_half_life_seconds"]
    pixel_width, pixel_height = source_image.size
    dpi = 165
    footer_height = 310
    figure = Figure(figsize=(pixel_width / dpi, (pixel_height + footer_height) / dpi), facecolor="white")
    FigureCanvasAgg(figure)
    height_fraction = footer_height / (pixel_height + footer_height)
    image_axis = figure.add_axes((0, height_fraction, 1, 1 - height_fraction))
    image_axis.imshow(source_image, interpolation="none")
    image_axis.set_axis_off()
    axis = figure.add_axes((0.115, height_fraction * 0.34, 0.825, height_fraction * 0.35))
    axis.set_xscale("log")
    axis.set_xlim(min(float(value) for value in ratios.values()) * .73,
                  max(float(value) for value in ratios.values()) * 1.37)
    axis.set_ylim(0, 1)
    axis.axvspan(grid_ratios[0], grid_ratios[-1], color=COLORS["fixed_light"], alpha=.25)
    axis.axhline(.42, color=COLORS["muted"], linewidth=1)
    axis.set_yticks([])
    axis.xaxis.set_major_locator(FixedLocator(grid_ratios))
    axis.set_xticklabels([f"{ratio:g}" for ratio in grid_ratios])
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.tick_params(axis="x", length=0, which="minor")
    axis.spines[["left", "top", "right"]].set_visible(False)
    axis.set_xlabel("r = compiled full-frame time / assumed half-life τ")
    for (tau, ratio), color in zip(sorted(ratios.items(), key=lambda pair: int(pair[0])),
                                   (COLORS["fixed"], COLORS["adaptive"], COLORS["advantage"])):
        axis.scatter(ratio, .42, color=color, marker="D", s=53, zorder=3)
        axis.annotate(f"τ = {tau} s\nr = {ratio:.3g}", (ratio, .42), xytext=(0, 10),
                      textcoords="offset points", ha="center", va="bottom", color=color, fontsize=9)
    figure.text(.115, height_fraction * .86,
                f"Hardware timing proxy  |  {result['nominal']['compiled_frame_seconds']:.3f} s per frame",
                fontsize=14, fontweight="bold", color=COLORS["ink"])
    figure.text(.94, height_fraction * .86, "Shaded span   Development speed grid",
                fontsize=9, color=COLORS["muted"], ha="right")
    stamp(figure)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=dpi, metadata={"Title": WATERMARK, "SourceSHA256": sha256(source.read_bytes()).hexdigest()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--numbers", type=Path, default=EXPLORATORY / "hardware.json")
    parser.add_argument("--development-map", type=Path, default=DEVELOPMENT / "dev_regime_map.png")
    parser.add_argument("--overlay", type=Path, default=EXPLORATORY / "hardware_position.png")
    parser.add_argument("--map-only", action="store_true", help="Annotate the map using already compiled numbers.")
    args = parser.parse_args()
    if len({path.resolve() for path in (args.config, args.numbers, args.development_map, args.overlay)}) != 4:
        parser.error("Configuration, numbers, source map, and annotated map must have separate paths.")
    if args.map_only:
        result = json.loads(args.numbers.read_bytes())
    else:
        result = build_result(args.config)
        args.numbers.parent.mkdir(parents=True, exist_ok=True)
        args.numbers.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Compiled timing and assumptions: {args.numbers}")
    if args.development_map.is_file():
        write_annotated_map(args.development_map, args.overlay, result, ROOT / "configs/adaptive-vs-fixed/study.json")
        print(f"Annotated map: {args.overlay}")
    else:
        print(f"Development map is pending: {args.development_map}")


if __name__ == "__main__":
    main()
