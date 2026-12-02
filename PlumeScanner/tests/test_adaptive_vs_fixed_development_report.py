import csv
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


def test_development_report_validates_pairs_and_writes_stamped_outputs(monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    image_module = pytest.importorskip("PIL.Image")
    from matplotlib.figure import Figure

    original_savefig = Figure.savefig

    def check_plot(figure, *args, **kwargs):
        panels = figure.axes[:-1]
        assert len(panels) == 8
        assert [axis.get_title().splitlines()[0] for axis in panels[:4]] == [
            "P2 vs P0", "P3 vs P0", "P4 vs P0", "P4 vs P3",
        ]
        assert [axis.get_ylabel() for axis in panels[::4]] == ["Continuous", "Cessation"]
        assert [axis.texts[0].get_text() for axis in panels[:4]] == [
            "+16.0%", "-16.0%*", "-24.0%*", "-9.5%",
        ]
        return original_savefig(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", check_plot)
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = spec_from_file_location("development_report", scripts / "report-adaptive-vs-fixed-development.py")
    report = module_from_spec(spec)
    spec.loader.exec_module(report)
    runner = report.load_runner()
    policies = ["P0", "P1", "P2", "P3", "P4"]
    study = {
        "speeds": {"r100": {"target_ratio": 1}},
        "sizes": {"medium": 1.0},
        "scenarios": {"continuous": {}, "cessation": {}, "blank": {}},
        "duration_seconds": 60,
        "development_seeds": [0, 1],
        "policies": policies,
        "causal_replay": {"selection": "lowest_seed_per_cell"},
        "matrix": {"development": [
            {"speeds": ["r100"], "sizes": ["medium"], "scenarios": ["continuous", "cessation"], "policies": policies},
            {"speeds": ["r100"], "sizes": ["medium"], "scenarios": ["blank"], "policies": ["P0", "P3"]},
        ]},
        "analysis": {
            "development": {"candidates": ["P2", "P3", "P4"], "references": ["P0", "P1"]},
            "practical_fraction_of_mean_baseline": 0.01, "confidence_level": 0.95,
            "bootstrap_rng_seed": 271828, "paired_bootstrap_replicates": 10000,
        },
    }
    monkeypatch.setattr(report, "load_runner", lambda: runner)
    monkeypatch.setattr(report.study_engine, "load_study", lambda: study)
    monkeypatch.setattr(report.study_engine, "_build_case", lambda study, **job: SimpleNamespace(digest="config"))
    monkeypatch.setattr(runner, "provenance", lambda study: {
        "study_sha256": runner.study_digest(study), "input_sha256": {}, "code_sha256": {},
    })
    stage = tmp_path / "development"
    groups = list(report.study_engine.planned_groups(study, "development"))
    manifest = runner.stage_manifest(stage, "development", study, groups, 4, {"head": "fixture"})
    with pytest.raises(ValueError, match="incomplete"):
        report.read_development(stage, study, runner)

    scores = {"P0": 1.0, "P1": 0.9, "P2": 1.2, "P3": 0.8, "P4": 0.7}
    for group in groups:
        for job in group:
            policy, seed = job["policy"], job["seed"]
            loss = scores[policy] + 0.5 * seed
            focus = policy == "P3" and seed == 1
            runner.write_new_json(runner.record_path(stage, job), {
                **job, "schema": runner.SCHEMA, "study_signature": manifest["study_signature"],
                "replayed_causal_loss": seed == 0, "wall_seconds": 0.5, "duration_seconds": 60,
                "configuration_sha256": "config", "startup_sha256": str(seed) * 64,
                "j": loss * 60, "j_over_t": loss, "scan_modes": ["FULL", *(["FOCUS"] if focus else [])],
                "delivered_readings": 640, "completed_full_scans": 1,
                "recovery_reserve_rejections": int(policy == "P4"), "last_receipt_seconds": 50,
                "idle_tail_seconds": 10,
            })
    monkeypatch.setattr(sys, "argv", [str(scripts / "report-adaptive-vs-fixed-development.py"), "--output", str(tmp_path)])
    report.main()
    report.main()  # Deterministic derived files can be safely revalidated.
    with (stage / "summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 15
    contrast = next(row for row in rows if row["comparison_role"] == "recovery_contrast")
    assert float(contrast["mean_paired_delta_j_over_t"]) == pytest.approx(-0.1)
    assert contrast["classification"] == "descriptive"
    assert len((stage / "observations.md").read_text(encoding="utf-8").splitlines()) == 3
    with image_module.open(stage / "dev_regime_map.png") as image:
        assert image.info["Title"] == "DEVELOPMENT SET – not a result"

    case_path = runner.record_path(stage, groups[0][0])
    record = runner.read_json(case_path)
    case_path.write_text(json.dumps({**record, "startup_sha256": "f" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="identical startup evidence"):
        report.read_development(stage, study, runner)
