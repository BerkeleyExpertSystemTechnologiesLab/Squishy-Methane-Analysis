from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = spec_from_file_location("adaptive_vs_fixed_cli", SCRIPTS / "run-adaptive-vs-fixed.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unexpected_execution(*args, **kwargs):
    pytest.fail("S0 validation reached case execution")


def call_cli(runner, monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", [str(SCRIPTS / "run-adaptive-vs-fixed.py"), *argv])
    runner.main()


def test_declare_compiles_mechanics_without_running_cases(runner, monkeypatch, capsys):
    import adaptive_vs_fixed_experiment as experiment

    monkeypatch.setattr(experiment, "_build_case", unexpected_execution)
    monkeypatch.setattr(experiment, "run_case", unexpected_execution)
    call_cli(runner, monkeypatch, "declare")

    result = json.loads(capsys.readouterr().out)
    assert len(result["speeds"]) == 5
    assert len(result["sizes"]) == 3
    assert result["planned_development_cases"] == 7500
    assert result["planned_heldout_cases"] == 11250
    half_life = result["model_decay_half_life_seconds"]
    for level in result["speeds"].values():
        assert level["full_readings"] == 640
        assert level["compiled_ratio"] == pytest.approx(level["first_full_seconds"] / half_life)
        assert level["compiled_ratio"] == pytest.approx(level["target_ratio"], rel=.025)
        assert level["corridor_after_startup_seconds"] > 0


@pytest.mark.parametrize("stage", ["freeze", "heldout"])
def test_sealed_cli_stages_fail_before_importing_execution(runner, monkeypatch, capsys, stage):
    monkeypatch.setitem(sys.modules, "adaptive_vs_fixed_experiment", None)
    with pytest.raises(SystemExit) as error:
        call_cli(runner, monkeypatch, stage)
    assert error.value.code == 2
    assert f"{stage} is disabled in S0" in capsys.readouterr().err


def test_engine_rejects_sealed_seed_before_building_case(runner, monkeypatch):
    import adaptive_vs_fixed_experiment as experiment

    monkeypatch.setattr(experiment, "_build_case", unexpected_execution)
    study = experiment.load_study()
    coordinate = {**study["verify"], "seed": study["sealed_seed_range_inclusive"][0]}
    with pytest.raises(ValueError, match="declared development seeds only"):
        experiment.run_case(study, "P0", **coordinate)


def test_development_cli_shards_paired_worlds_and_resumes(runner, monkeypatch, capsys, tmp_path):
    import adaptive_vs_fixed_experiment as experiment

    study = {
        "speeds": {"speed": {}},
        "sizes": {"size": 1},
        "scenarios": {"scene": {}},
        "development_seeds": [200, 201],
        "policies": {"P0": "fixed", "P3": "adaptive"},
    }
    calls = []

    def fake_case(_study, **job):
        calls.append((job["seed"], job["policy"]))
        return {**job, "wall_seconds": .25}

    monkeypatch.setattr(experiment, "load_study", lambda: study)
    monkeypatch.setattr(experiment, "describe_study", lambda _study: {})
    monkeypatch.setattr(experiment, "run_case", fake_case)
    monkeypatch.setattr(runner, "invocation", lambda: {})
    monkeypatch.setattr(runner, "provenance", lambda _study: {})
    common = ("development", "--output", str(tmp_path), "--shards", "2", "--shard")

    call_cli(runner, monkeypatch, *common, "0")
    first = json.loads(capsys.readouterr().out)
    call_cli(runner, monkeypatch, *common, "1")
    second = json.loads(capsys.readouterr().out)
    assert calls == [(200, "P0"), (200, "P3"), (201, "P0"), (201, "P3")]
    assert (first["shard"], second["shard"]) == (0, 1)
    assert first["shard_cases"] == second["shard_cases"] == 2

    monkeypatch.setattr(experiment, "run_case", unexpected_execution)
    call_cli(runner, monkeypatch, *common, "0", "--resume")
    assert json.loads(capsys.readouterr().out) == first
