import csv
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


def load_report(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = spec_from_file_location("heldout_report", scripts / "report-adaptive-vs-fixed-heldout.py")
    report = module_from_spec(spec)
    spec.loader.exec_module(report)
    return scripts, report


def fixture_study():
    return {
        "speeds": {"r100": {"target_ratio": 1}},
        "sizes": {"medium": 1.0},
        "scenarios": {"continuous": {}, "cessation": {}, "blank": {}},
        "duration_seconds": 60,
        "sealed_seed_range_inclusive": [1000, 1002],
        "policies": ["P0", "P1", "P2", "P3", "P4"],
        "causal_replay": {"selection": "lowest_seed_per_cell"},
        "matrix": {"heldout": [
            {"speeds": ["r100"], "sizes": ["medium"], "scenarios": ["continuous", "cessation"],
             "policies": ["P0", "P3", "P4"]},
            {"speeds": ["r100"], "sizes": ["medium"], "scenarios": ["blank"], "policies": ["P0", "P3"],
             "seed_count": 2},
        ]},
        "analysis": {
            "heldout": {"candidates": ["P3", "P4"], "references": ["P0"]},
            "practical_fraction_of_mean_baseline": 0.01, "confidence_level": 0.95,
            "bootstrap_rng_seed": 271828, "paired_bootstrap_replicates": 10000,
        },
    }


def test_heldout_report_requires_freeze_completion_and_commit(monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    image_module = pytest.importorskip("PIL.Image")
    scripts, report = load_report(monkeypatch)
    runner = report.load_runner()
    study = fixture_study()
    identity = {"study_sha256": runner.study_digest(study), "input_sha256": {}, "code_sha256": {"x": "1"}}
    monkeypatch.setattr(report, "load_runner", lambda: runner)
    monkeypatch.setattr(report.study_engine, "load_study", lambda: study)
    monkeypatch.setattr(report.study_engine, "_build_case", lambda study, **job: SimpleNamespace(digest="config"))
    monkeypatch.setattr(runner, "provenance", lambda study: identity)
    committed = {"state": False}
    monkeypatch.setattr(runner, "tracked_changes", lambda: "")
    monkeypatch.setattr(runner, "git", lambda *args: (
        ("scripts/report-adaptive-vs-fixed-heldout.py" if committed["state"] else "")
        if args[0] == "ls-files" else "fixture-head"))
    monkeypatch.setattr(runner, "ROOT", scripts.parent)

    runner.write_new_json(tmp_path / runner.FREEZE_RECORD, {
        "schema": runner.FREEZE_SCHEMA, "provenance": identity, "commit": "freeze-commit"})
    freeze_sha256 = runner.digest(tmp_path / runner.FREEZE_RECORD)
    stage = tmp_path / "heldout"
    groups = list(report.study_engine.planned_groups(study, "heldout"))
    manifest = runner.stage_manifest(stage, "heldout", study, groups, 2, {"head": "fixture"},
                                     extra={"freeze_sha256": freeze_sha256})
    check_case = report.load_development_report().check_case
    with pytest.raises(ValueError, match="incomplete"):
        report.read_heldout(tmp_path, study, runner, check_case)

    scores = {"P0": 1.0, "P3": 0.8, "P4": 1.3}
    for group in groups:
        for job in group:
            policy, seed = job["policy"], job["seed"]
            loss = scores[policy] + 0.5 * (seed - 1000)
            runner.write_new_json(runner.record_path(stage, job), {
                **job, "schema": runner.SCHEMA, "study_signature": manifest["study_signature"],
                "replayed_causal_loss": seed == 1000, "wall_seconds": 0.5, "duration_seconds": 60,
                "configuration_sha256": "config", "startup_sha256": str(seed % 10) * 64,
                "j": loss * 60, "j_over_t": loss,
                "scan_modes": ["FULL", *(["FOCUS"] if policy != "P0" and seed == 1001 else [])],
                "delivered_readings": 640, "completed_full_scans": 1,
                "recovery_reserve_rejections": int(policy == "P4"), "last_receipt_seconds": 50,
                "idle_tail_seconds": 10, "invocation": {"head": "run-head"},
            })

    argv = [str(scripts / "report-adaptive-vs-fixed-heldout.py"), "--output", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        report.main()  # Refuses before reading scores while the report is uncommitted.
    assert not (stage / "heldout_summary.csv").exists()

    committed["state"] = True
    report.main()
    report.main()  # Identical derived files can be revalidated.
    with (stage / "heldout_summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["scenario"], row["candidate"], row["reference"], row["classification"]) for row in rows] == [
        ("blank", "P3", "P0", "descriptive"),
        ("cessation", "P3", "P0", "improved"),
        ("cessation", "P4", "P0", "worsened"),
        ("continuous", "P3", "P0", "improved"),
        ("continuous", "P4", "P0", "worsened"),
    ]
    assert {row["pairs"] for row in rows} == {"2", "3"}
    assert float(rows[1]["mean_paired_delta_j_over_t"]) == pytest.approx(-0.2)
    evidence = json.loads((stage / "heldout_report_manifest.json").read_text(encoding="utf-8"))
    assert evidence["freeze_sha256"] == freeze_sha256
    assert evidence["freeze_commit"] == "freeze-commit"
    assert evidence["recorded_cases"] == 22 and evidence["causal_replay_cases"] == 8
    assert evidence["case_invocation_heads"] == {"run-head": 22}
    assert "| P3 | all | 2 | 0 | 0 | 2 |" in (stage / "heldout_observations.md").read_text(encoding="utf-8")
    with image_module.open(stage / "heldout_regime_map.png") as image:
        assert "HELD-OUT" in image.info["Title"]

    case_path = runner.record_path(stage, groups[0][1])
    record = runner.read_json(case_path)
    case_path.write_text(json.dumps({**record, "replayed_causal_loss": False}), encoding="utf-8")
    with pytest.raises(ValueError):
        report.read_heldout(tmp_path, study, runner, check_case)


def test_heldout_report_rejects_manifest_from_another_freeze(monkeypatch, tmp_path):
    _, report = load_report(monkeypatch)
    runner = report.load_runner()
    study = fixture_study()
    identity = {"study_sha256": runner.study_digest(study), "input_sha256": {}, "code_sha256": {}}
    monkeypatch.setattr(report.study_engine, "_build_case", lambda study, **job: SimpleNamespace(digest="config"))
    monkeypatch.setattr(runner, "provenance", lambda study: identity)
    runner.write_new_json(tmp_path / runner.FREEZE_RECORD, {"schema": runner.FREEZE_SCHEMA, "provenance": identity})
    stage = tmp_path / "heldout"
    groups = list(report.study_engine.planned_groups(study, "heldout"))
    manifest = runner.stage_manifest(stage, "heldout", study, groups, 2, {"head": "fixture"},
                                     extra={"freeze_sha256": "0" * 64})
    for group in groups:
        for job in group:
            runner.write_new_json(runner.record_path(stage, job), {
                **job, "schema": runner.SCHEMA, "study_signature": manifest["study_signature"],
                "replayed_causal_loss": job["seed"] == 1000, "wall_seconds": 0.5,
            })
    with pytest.raises(ValueError, match="recorded freeze"):
        report.read_heldout(tmp_path, study, runner, report.load_development_report().check_case)
