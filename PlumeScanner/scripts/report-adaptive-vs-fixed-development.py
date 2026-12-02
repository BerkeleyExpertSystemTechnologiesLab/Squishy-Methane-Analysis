"""Summarize only a complete, paired adaptive-versus-fixed development run."""

import argparse
from collections import defaultdict
import csv
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
import math
import os
from pathlib import Path
import re
from statistics import mean, median
from tempfile import NamedTemporaryFile

import numpy as np

import adaptive_vs_fixed_experiment as study_engine


WATERMARK = "DEVELOPMENT SET – not a result"


def load_runner():
    spec = spec_from_file_location("adaptive_development_runner", Path(__file__).with_name("run-adaptive-vs-fixed.py"))
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def read_development(stage, study, runner):
    groups = list(study_engine.planned_groups(study, "development"))
    progress = runner.report_stage(stage, "development", study, groups)
    if progress["status"] != "complete":
        raise ValueError(f"Development is {progress['status']} ({progress['recorded_cases']}/{progress['planned_cases']}).")
    manifest = runner.read_json(stage / "manifest.json")
    identity = runner.provenance(study)
    for key in ("input_sha256", "code_sha256"):
        if manifest["provenance"].get(key) != identity[key]:
            raise ValueError(f"Development {key} differs from the study and source tree being reported.")
    expected_paths = {runner.record_path(stage, job) for group in groups for job in group}
    if set((stage / "cases").glob("*.json")) != expected_paths:
        raise ValueError("Case files differ from the declared development matrix.")

    replay_keys = {runner.world_key(world) for world in progress["causal_replay"]["worlds"]}
    cells = defaultdict(list)
    for group in groups:
        world = runner.world_key(group[0])
        paired = {}
        for job in group:
            path = runner.record_path(stage, job)
            record = runner.read_result(path, job, manifest["study_signature"], world in replay_keys)
            if record.get("configuration_sha256") != study_engine._build_case(study, **job).digest:
                raise ValueError(f"Case configuration hash differs from the declared inputs: {path}.")
            check_case(record, study["duration_seconds"], path)
            paired[job["policy"]] = record
        if len({record["startup_sha256"] for record in paired.values()}) != 1:
            raise ValueError(f"Policies do not have identical startup evidence in {world}.")
        cells[world[:-1]].append(paired)
    return manifest, cells


def check_case(record, duration, path):
    j, loss = record.get("j"), record.get("j_over_t")
    if (
        record.get("duration_seconds") != duration
        or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in (j, loss))
        or not math.isclose(loss, j / duration, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise ValueError(f"Invalid causal loss or common scoring duration: {path}.")
    modes = record.get("scan_modes")
    end, idle = record.get("last_receipt_seconds"), record.get("idle_tail_seconds")
    counts = ("delivered_readings", "completed_full_scans", "recovery_reserve_rejections")
    if (
        not re.fullmatch(r"[0-9a-f]{64}", str(record.get("startup_sha256")))
        or not isinstance(modes, list) or not modes or modes[0] != "FULL"
        or any(type(record.get(key)) is not int or record[key] < 0 for key in counts)
        or record["completed_full_scans"] == 0 or record["delivered_readings"] == 0
        or any(type(value) not in (int, float) or not math.isfinite(value) for value in (end, idle))
        or not 0 <= end <= duration + 1e-9
        or not math.isclose(idle, max(0.0, duration - end), rel_tol=0.0, abs_tol=1e-9)
    ):
        raise ValueError(f"Invalid causal execution diagnostics: {path}.")


def summarize(cells, study, manifest):
    analysis = study["analysis"]
    candidates = analysis["development"]["candidates"]
    references = analysis["development"]["references"]
    fraction = analysis["practical_fraction_of_mean_baseline"]
    alpha = (1 - analysis["confidence_level"]) / 2
    rng = np.random.default_rng(analysis["bootstrap_rng_seed"])
    rows = []
    for (speed, size, scenario), worlds in sorted(cells.items()):
        draws = rng.integers(len(worlds), size=(analysis["paired_bootstrap_replicates"], len(worlds)))
        comparisons = (
            [("P3", "P0", "blank_diagnostic")] if scenario == "blank" else
            [(candidate, reference, "declared_baseline") for candidate in candidates for reference in references]
            + [("P4", "P3", "recovery_contrast")]
        )
        for candidate, reference, role in comparisons:
            arms = [world[candidate] for world in worlds], [world[reference] for world in worlds]
            scores = [np.array([record["j_over_t"] for record in arm]) for arm in arms]
            differences = scores[0] - scores[1]
            lower, upper = np.quantile(differences[draws].mean(axis=1), (alpha, 1 - alpha))
            reference_mean = float(scores[1].mean())
            paired_mean = float(differences.mean())
            threshold = fraction * reference_mean if role == "declared_baseline" else None
            status = "descriptive"
            if threshold is not None:
                if upper < -threshold:
                    status = "improved"
                elif lower > threshold:
                    status = "worsened"
                else:
                    status = "unresolved"
            row = {
                "scope": "development_only",
                "study_signature": manifest["study_signature"],
                "run_commit": manifest["initial_invocation"]["head"],
                "speed": speed, "target_time_ratio": study["speeds"][speed]["target_ratio"],
                "size": size, "width_multiplier": study["sizes"][size], "scenario": scenario,
                "candidate": candidate, "reference": reference, "comparison_role": role,
                "paired_seeds": " ".join(str(record["seed"]) for record in arms[0]),
                "pairs": len(worlds), "candidate_mean_j_over_t": float(scores[0].mean()),
                "reference_mean_j_over_t": reference_mean, "mean_paired_delta_j_over_t": paired_mean,
                "relative_mean_paired_delta_percent": 100 * paired_mean / reference_mean if reference_mean else None,
                "paired_fraction_lower": float(np.mean(differences < 0)),
                "paired_interval_lower": float(lower), "paired_interval_upper": float(upper),
                "practical_threshold_j_over_t": threshold, "classification": status,
            }
            for label, arm in zip(("candidate", "reference"), arms):
                row[f"{label}_focus_runs"] = sum("FOCUS" in record["scan_modes"] for record in arm)
                for mode in ("FULL", "FOCUS"):
                    row[f"{label}_{mode.lower()}_actions"] = sum(
                        record["scan_modes"].count(mode) for record in arm
                    )
                for key in ("delivered_readings", "completed_full_scans", "last_receipt_seconds", "idle_tail_seconds"):
                    row[f"{label}_mean_{key}"] = mean(record[key] for record in arm)
                row[f"{label}_reserve_rejections"] = sum(record["recovery_reserve_rejections"] for record in arm)
            rows.append(row)
    return rows


def observations(rows):
    mechanism = [row for row in rows if row["comparison_role"] == "recovery_contrast"]
    p4_fixed = defaultdict(list)
    for row in rows:
        if row["comparison_role"] == "declared_baseline" and row["candidate"] == "P4":
            p4_fixed[row["speed"], row["size"], row["scenario"]].append(row["classification"])
    improved_both = sum(statuses == ["improved", "improved"] for statuses in p4_fixed.values())
    cessation = [row for row in mechanism if row["scenario"] == "cessation"]
    blank = [row for row in rows if row["comparison_role"] == "blank_diagnostic"]
    blank_pairs = sum(row["pairs"] for row in blank)
    if not mechanism or not cessation or not blank_pairs:
        raise ValueError("Missing recovery, cessation or blank development observations.")
    return "\n".join([
        f"- 开发集的 {len(mechanism)} 个非空白格中，P4 对 P3 的平均配对 J/T 在 "
        f"{sum(row['mean_paired_delta_j_over_t'] < 0 for row in mechanism)} 格较低。"
        f"P4 同时满足两项固定基线改善判据的格数为 {improved_both}/{len(p4_fixed)}。",
        f"- cessation 的 {len(cessation)} 格中，P4 相对 P3 的平均配对 J/T 差的中位数为 "
        f"{median(row['mean_paired_delta_j_over_t'] for row in cessation):+.6g}，"
        f"P4 合计触发 {sum(row['candidate_reserve_rejections'] for row in cessation)} 次恢复预留拒绝。",
        f"- 空白诊断中，P3 有 {sum(row['candidate_focus_runs'] for row in blank)}/{blank_pairs} 次运行出现聚焦，"
        f"P0 有 {sum(row['reference_focus_runs'] for row in blank)}/{blank_pairs} 次。",
    ]) + "\n"


def render_regime(rows, study):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    comparisons = {
        ("P2", "P0"): "Signal-driven path",
        ("P3", "P0"): "Evidence-triggered focus",
        ("P4", "P0"): "Recovery reserve",
        ("P4", "P3"): "Incremental reserve effect",
    }
    lookup = {
        (row["scenario"], row["size"], row["speed"], row["candidate"], row["reference"]): row
        for row in rows if row["comparison_role"] != "blank_diagnostic"
    }
    scenes = [scene for scene in study["scenarios"] if any(key[0] == scene for key in lookup)]
    speeds = sorted(study["speeds"], key=lambda speed: study["speeds"][speed]["target_ratio"])
    sizes = sorted(study["sizes"], key=study["sizes"].get, reverse=True)
    magnitudes = [
        abs(row["relative_mean_paired_delta_percent"]) for key, row in lookup.items()
        if key[-2:] in comparisons and row["relative_mean_paired_delta_percent"] is not None
    ]
    limit = max([1.0, *magnitudes])
    fig = Figure(figsize=(13.5, 2.1 * len(scenes) + 1.7), layout="constrained", facecolor="#ffffff")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(scenes), len(comparisons), sharex=True, sharey=True, squeeze=False)
    fig.suptitle(f"{WATERMARK}\nPaired reconstruction error by scene, plume width and scan timing",
                 fontsize=16, fontweight="bold", color="#182632")
    for scene_index, scene in enumerate(scenes):
        for column, ((candidate, reference), description) in enumerate(comparisons.items()):
            axis = axes[scene_index, column]
            axis.set_facecolor("#e9eef2")
            values = np.full((len(sizes), len(speeds)), np.nan)
            image = axis.imshow(values, vmin=-limit, vmax=limit, cmap="RdBu_r",
                                aspect="auto", interpolation="none")
            for iy, size in enumerate(sizes):
                for ix, speed in enumerate(speeds):
                    key = (scene, size, speed, candidate)
                    row = lookup.get((*key, reference))
                    value = row["relative_mean_paired_delta_percent"] if row else None
                    label = "—"
                    color = "#182632"
                    if value is not None:
                        values[iy, ix] = value
                        label = "0.0%" if abs(value) < 0.05 else f"{value:+.1f}%"
                        red, green, blue, _ = image.cmap(image.norm(value))
                        if 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.45:
                            color = "#ffffff"
                    elif row:
                        label = f"Δ {row['mean_paired_delta_j_over_t']:+.2g}"
                    if reference == "P0" and all(
                        lookup.get((*key, fixed), {}).get("classification") == "improved"
                        for fixed in ("P0", "P1")
                    ):
                        label += "*"
                    axis.text(ix, iy, label, ha="center", va="center", fontsize=10, color=color)
            image.set_data(values)
            for spine in axis.spines.values():
                spine.set_color("#bac6cf")
            axis.tick_params(axis="both", which="both", length=0, colors="#46515b")
            if scene_index == 0:
                axis.set_title(f"{candidate} vs {reference}\n{description}",
                               fontsize=11, color="#182632", fontweight="bold")
            if column == 0:
                title = scene.replace("_", " ").capitalize()
                axis.set_ylabel(title, fontsize=10, color="#182632", fontweight="bold")
                axis.set_yticks(range(len(sizes)), [key.capitalize() for key in sizes])
            if scene_index == len(scenes) - 1:
                axis.set_xticks(range(len(speeds)), [f"{study['speeds'][key]['target_ratio']:g}" for key in speeds])
    fig.colorbar(image, ax=list(axes.ravel()), fraction=0.025, pad=0.02,
                 label="Mean paired J/T change relative to reference (%)")
    fig.supylabel("Plume width", fontsize=10, color="#46515b")
    fig.supxlabel("Nominal full-sweep time ratio (r)\n"
                  "Lower J/T is better. * Meets the improvement criterion against P0 and P1. "
                  "— Undeclared cell. Δ Absolute difference if the reference is zero.",
                  fontsize=10, color="#46515b")
    data = io.BytesIO()
    fig.savefig(data, format="png", dpi=165, metadata={"Title": WATERMARK})
    return data.getvalue()


def publish(path, content):
    if path.exists():
        if path.read_bytes() == content:
            return
        raise FileExistsError(f"Existing report has different content: {path}.")
    with NamedTemporaryFile(mode="wb", dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        if os.name == "nt":
            temporary.rename(path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/adaptive-vs-fixed"),
                        help="Root directory shared by the development shards.")
    args = parser.parse_args()
    try:
        stage = args.output.resolve() / "development"
        study = study_engine.load_study()
        manifest, cells = read_development(stage, study, load_runner())
        rows = summarize(cells, study, manifest)
        remarks = observations(rows)
        table = io.StringIO(newline="")
        writer = csv.DictWriter(table, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        summaries = {
            "summary.csv": table.getvalue().encode("utf-8"),
            "dev_regime_map.png": render_regime(rows, study),
            "observations.md": remarks.encode("utf-8"),
        }
        for name, content in summaries.items():
            publish(stage / name, content)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"cases": manifest["planned_cases"], "comparison_rows": len(rows),
                      "output": str(stage), "files": list(summaries)}, indent=2))


if __name__ == "__main__":
    main()
