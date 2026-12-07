"""Score the sealed adaptive-versus-fixed run with only the declared held-out analysis.

Rules come from ``study.json`` ``analysis.heldout`` and DECLARATION.md "评分和判定":
candidates P3 and P4 against the fixed reference P0 in every paired non-blank cell,
per-seed paired J/T differences, one set of 10,000 paired percentile bootstrap seed
indices per cell (NumPy RNG seed 271828, cells in sorted order), a 95% interval and a
practical threshold of 1% of the fixed arm's mean loss. Blank cells report the declared
P3-versus-P0 diagnostic only. Nothing else is computed.

The report refuses to run unless every one of the 1,818 sealed cases is recorded, every
selected causal replay passed, and the stage manifest, current study, code and
environment equal the recorded freeze.
"""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path

import numpy as np

import adaptive_vs_fixed_experiment as study_engine


LABEL = "HELD-OUT · sealed seeds 1000–1019 · declared analysis only"
SCOPE = "heldout_declared"


def load_module(name, filename):
    spec = spec_from_file_location(name, Path(__file__).with_name(filename))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_runner():
    return load_module("adaptive_heldout_runner", "run-adaptive-vs-fixed.py")


def load_development_report():
    # Reuses the development report's case validation and no-overwrite publisher.
    return load_module("adaptive_heldout_devreport", "report-adaptive-vs-fixed-development.py")


def require_committed(runner, script):
    """The declared report must be committed before any held-out score is read."""
    relative = script.relative_to(runner.ROOT).as_posix()
    if runner.tracked_changes():
        raise ValueError("Tracked files differ from HEAD; commit the held-out report before reading scores.")
    if runner.git("ls-files", "--", relative) != relative:
        raise ValueError(f"{relative} is not committed; commit it before reading held-out scores.")
    return relative


def read_heldout(output, study, runner, check_case):
    stage = output / "heldout"
    groups = list(study_engine.planned_groups(study, "heldout"))
    progress = runner.report_stage(stage, "heldout", study, groups)
    if progress["status"] != "complete":
        raise ValueError(f"Held-out is {progress['status']} ({progress['recorded_cases']}/{progress['planned_cases']}).")
    replay = progress["causal_replay"]
    if replay["recorded_cases"] != replay["planned_cases"]:
        raise ValueError(f"Causal replay passed for {replay['recorded_cases']}/{replay['planned_cases']} selected cases.")
    freeze, freeze_sha256 = runner.load_freeze(output, study)
    manifest = runner.read_json(stage / "manifest.json")
    if manifest.get("freeze_sha256") != freeze_sha256 or manifest.get("provenance") != freeze["provenance"]:
        raise ValueError("Held-out manifest does not match the recorded freeze.")
    expected_paths = {runner.record_path(stage, job) for group in groups for job in group}
    if set((stage / "cases").glob("*.json")) != expected_paths:
        raise ValueError("Case files differ from the declared held-out matrix.")

    replay_keys = {runner.world_key(world) for world in replay["worlds"]}
    cells = defaultdict(list)
    heads = Counter()
    case_digest = sha256()
    for group in groups:
        world = runner.world_key(group[0])
        paired = {}
        for job in group:
            path = runner.record_path(stage, job)
            content = path.read_bytes()
            case_digest.update(path.name.encode("utf-8") + b"\0" + sha256(content).digest())
            record = runner.read_result(path, job, manifest["study_signature"], world in replay_keys)
            if record.get("configuration_sha256") != study_engine._build_case(study, **job).digest:
                raise ValueError(f"Case configuration hash differs from the declared inputs: {path}.")
            check_case(record, study["duration_seconds"], path)
            heads[record.get("invocation", {}).get("head")] += 1
            paired[job["policy"]] = record
        if len({record["startup_sha256"] for record in paired.values()}) != 1:
            raise ValueError(f"Policies do not have identical startup evidence in {world}.")
        cells[world[:-1]].append(paired)
    evidence = {
        "freeze_sha256": freeze_sha256,
        "freeze_commit": freeze.get("commit"),
        "study_signature": manifest["study_signature"],
        "recorded_cases": progress["recorded_cases"],
        "causal_replay_cases": replay["recorded_cases"],
        "case_set_sha256": case_digest.hexdigest(),
        "case_invocation_heads": dict(sorted(heads.items(), key=lambda item: str(item[0]))),
    }
    return evidence, cells


def summarize(cells, study, evidence):
    analysis = study["analysis"]
    candidates = analysis["heldout"]["candidates"]
    references = analysis["heldout"]["references"]
    fraction = analysis["practical_fraction_of_mean_baseline"]
    alpha = (1 - analysis["confidence_level"]) / 2
    rng = np.random.default_rng(analysis["bootstrap_rng_seed"])
    rows = []
    for (speed, size, scenario), worlds in sorted(cells.items()):
        # One set of seed indices per cell, shared by every comparison in that cell.
        draws = rng.integers(len(worlds), size=(analysis["paired_bootstrap_replicates"], len(worlds)))
        comparisons = (
            [("P3", "P0", "blank_diagnostic")] if scenario == "blank" else
            [(candidate, reference, "declared_baseline") for candidate in candidates for reference in references]
        )
        for candidate, reference, role in comparisons:
            arms = [world[candidate] for world in worlds], [world[reference] for world in worlds]
            if [record["seed"] for record in arms[0]] != [record["seed"] for record in arms[1]]:
                raise ValueError(f"Unpaired seeds in {(speed, size, scenario)}.")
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
                "scope": SCOPE, "study_signature": evidence["study_signature"],
                "freeze_sha256": evidence["freeze_sha256"],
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
                    row[f"{label}_{mode.lower()}_actions"] = sum(record["scan_modes"].count(mode) for record in arm)
                for key in ("delivered_readings", "completed_full_scans", "last_receipt_seconds", "idle_tail_seconds"):
                    row[f"{label}_mean_{key}"] = float(np.mean([record[key] for record in arm]))
                row[f"{label}_reserve_rejections"] = sum(record["recovery_reserve_rejections"] for record in arm)
            rows.append(row)
    return rows


def tallies(rows):
    counts = defaultdict(Counter)
    for row in rows:
        if row["comparison_role"] == "declared_baseline":
            counts[row["candidate"], row["scenario"]][row["classification"]] += 1
            counts[row["candidate"], "all"][row["classification"]] += 1
    return counts


def observations(rows, evidence):
    counts = tallies(rows)
    scenarios = sorted({row["scenario"] for row in rows if row["comparison_role"] == "declared_baseline"})
    lines = [f"# 封存结果（{LABEL}）", "",
             f"- 案例 {evidence['recorded_cases']} 个全部登记，因果回放 {evidence['causal_replay_cases']} 个全部通过；"
             f"冻结记录 SHA-256 `{evidence['freeze_sha256']}`，案例集合摘要 `{evidence['case_set_sha256']}`。",
             "- 判定：区间上界 < −阈值为改善，下界 > +阈值为劣化，其余为未分辨；阈值为该格 P0 平均 J/T 的 1%。"
             "逐格描述，未校正跨格多重比较。", "",
             "| 候选 vs P0 | 场景 | 改善 | 未分辨 | 劣化 | 格数 |", "|---|---|---:|---:|---:|---:|"]
    for candidate in sorted({key[0] for key in counts}):
        for scenario in [*scenarios, "all"]:
            tally = counts.get((candidate, scenario))
            if tally:
                lines.append(f"| {candidate} | {scenario} | {tally['improved']} | {tally['unresolved']} | "
                             f"{tally['worsened']} | {sum(tally.values())} |")
    blank = [row for row in rows if row["comparison_role"] == "blank_diagnostic"]
    if blank:
        pairs = sum(row["pairs"] for row in blank)
        lines += ["", f"- 空白诊断：P3 在 {sum(row['candidate_focus_runs'] for row in blank)}/{pairs} 次运行中出现聚焦，"
                      f"P0 为 {sum(row['reference_focus_runs'] for row in blank)}/{pairs}；"
                      "各格平均配对 J/T 差（P3−P0）："
                      + "，".join(f"{row['speed']} {row['mean_paired_delta_j_over_t']:+.4g}" for row in blank) + "。"]
    return "\n".join(lines) + "\n"


def render_regime(rows, study):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    comparisons = {("P3", "P0"): "Evidence-triggered focus", ("P4", "P0"): "Recovery reserve"}
    lookup = {(row["scenario"], row["size"], row["speed"], row["candidate"], row["reference"]): row
              for row in rows if row["comparison_role"] == "declared_baseline"}
    scenes = [scene for scene in study["scenarios"] if any(key[0] == scene for key in lookup)]
    speeds = sorted(study["speeds"], key=lambda speed: study["speeds"][speed]["target_ratio"])
    sizes = sorted(study["sizes"], key=study["sizes"].get, reverse=True)
    magnitudes = [abs(row["relative_mean_paired_delta_percent"]) for row in lookup.values()
                  if row["relative_mean_paired_delta_percent"] is not None]
    limit = max([1.0, *magnitudes])
    fig = Figure(figsize=(9.5, 2.1 * len(scenes) + 1.8), layout="constrained", facecolor="#ffffff")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(scenes), len(comparisons), sharex=True, sharey=True, squeeze=False)
    fig.suptitle(f"{LABEL}\nPaired reconstruction error change vs fixed full sweep (P0)",
                 fontsize=13, fontweight="bold", color="#333333")
    image = None
    for scene_index, scene in enumerate(scenes):
        for column, ((candidate, reference), description) in enumerate(comparisons.items()):
            axis = axes[scene_index, column]
            axis.set_facecolor("#eeeeee")
            values = np.full((len(sizes), len(speeds)), np.nan)
            image = axis.imshow(values, vmin=-limit, vmax=limit, cmap="RdBu_r", aspect="auto", interpolation="none")
            for iy, size in enumerate(sizes):
                for ix, speed in enumerate(speeds):
                    row = lookup.get((scene, size, speed, candidate, reference))
                    label, color = "—", "#333333"
                    if row is not None:
                        value = row["relative_mean_paired_delta_percent"]
                        if value is None:
                            label = f"Δ {row['mean_paired_delta_j_over_t']:+.2g}"
                        else:
                            values[iy, ix] = value
                            label = "0.0%" if abs(value) < 0.05 else f"{value:+.1f}%"
                            red, green, blue, _ = image.cmap(image.norm(value))
                            if 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.45:
                                color = "#ffffff"
                        label += {"improved": "*", "worsened": "†"}.get(row["classification"], "")
                    axis.text(ix, iy, label, ha="center", va="center", fontsize=10, color=color)
            image.set_data(values)
            axis.tick_params(axis="both", which="both", length=0, colors="#555555")
            if scene_index == 0:
                axis.set_title(f"{candidate} vs {reference}\n{description}", fontsize=11, color="#333333")
            if column == 0:
                axis.set_ylabel(scene.replace("_", " ").capitalize(), fontsize=10, color="#333333")
                axis.set_yticks(range(len(sizes)), [key.capitalize() for key in sizes])
            if scene_index == len(scenes) - 1:
                axis.set_xticks(range(len(speeds)), [f"{study['speeds'][key]['target_ratio']:g}" for key in speeds])
    fig.colorbar(image, ax=list(axes.ravel()), fraction=0.035, pad=0.02,
                 label="Mean paired J/T change relative to P0 (%)")
    fig.supxlabel("Nominal full-sweep time ratio (r). Lower J/T is better.\n"
                  "* improved, † worsened (95% paired bootstrap vs 1% of P0 mean); — undeclared cell.",
                  fontsize=9, color="#555555")
    data = io.BytesIO()
    fig.savefig(data, format="png", dpi=165, metadata={"Title": LABEL})
    return data.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=Path("outputs/adaptive-vs-fixed"),
                        help="Root directory holding freeze/ and heldout/.")
    args = parser.parse_args()
    development = load_development_report()
    try:
        output = args.output.resolve()
        study = study_engine.load_study()
        runner = load_runner()
        script = Path(__file__).resolve()
        relative = require_committed(runner, script)
        evidence, cells = read_heldout(output, study, runner, development.check_case)
        rows = summarize(cells, study, evidence)
        table = io.StringIO(newline="")
        writer = csv.DictWriter(table, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        files = {
            "heldout_summary.csv": table.getvalue().encode("utf-8"),
            "heldout_regime_map.png": render_regime(rows, study),
            "heldout_observations.md": observations(rows, evidence).encode("utf-8"),
        }
        manifest = {
            **evidence, "label": LABEL, "comparison_rows": len(rows),
            "report_script": relative,
            "report_script_sha256": runner.digest(script),
            "report_commit": runner.git("rev-parse", "HEAD"),
            "outputs_sha256": {name: sha256(content).hexdigest() for name, content in files.items()},
        }
        files["heldout_report_manifest.json"] = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        for name, content in files.items():
            development.publish(output / "heldout" / name, content)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"cases": evidence["recorded_cases"], "comparison_rows": len(rows),
                      "output": str(output / "heldout"), "files": list(files)}, indent=2))


if __name__ == "__main__":
    main()
