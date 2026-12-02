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
    pytest.fail("Study validation reached case execution")


def call_cli(runner, monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", [str(SCRIPTS / "run-adaptive-vs-fixed.py"), *argv])
    runner.main()


def test_declare_compiles_mechanics_without_running_cases(runner, monkeypatch, capsys):
    import adaptive_vs_fixed_experiment as experiment

    monkeypatch.setattr(experiment, "_build_case", unexpected_execution)
    monkeypatch.setattr(experiment, "run_case", unexpected_execution)
    call_cli(runner, monkeypatch, "declare")

    result = json.loads(capsys.readouterr().out)
    assert set(result["speeds"]) == {"r025", "r100", "r400"}
    assert len(result["sizes"]) == 3
    assert result["planned_development_cases"] == 768
    assert result["planned_heldout_cases"] == 1818
    assert result["planned_heldout_cases_after_s3"] == 2418
    assert result["policies"]["P4"] == "full_fov_recovery_reserve_v1_candidate"
    assert result["recovery_reserve_seconds"] == 5
    assert result["causal_replay"]["development"]["planned_cases"] == 156
    assert result["causal_replay"]["heldout"]["planned_cases"] == 96
    half_life = result["model_decay_half_life_seconds"]
    for level in result["speeds"].values():
        assert level["full_readings"] == 640
        assert level["compiled_ratio"] == pytest.approx(level["first_full_seconds"] / half_life)
        assert level["compiled_ratio"] == pytest.approx(level["target_ratio"], rel=.025)
        assert level["corridor_after_startup_seconds"] > 0


def test_p4_uses_declared_reserve_and_common_p3_world(runner):
    import adaptive_vs_fixed_experiment as experiment

    study = experiment.load_study()
    world = ("r400", "medium", "cessation", 0)
    reference = experiment._build_case(study, "P3", *world)
    reserve = experiment._build_case(study, "P4", *world)
    assert reserve.session.reserve_seconds == study["recovery_reserve_seconds"] == 5
    assert reserve.session.instrument.digest == reference.session.instrument.digest
    assert reserve.session.settings == reference.session.settings
    assert reserve.source == reference.source
    assert reserve.wind == reference.wind
    assert reserve.cessation_seconds == reference.cessation_seconds


@pytest.mark.parametrize("stage", ["freeze", "heldout"])
def test_sealed_cli_stages_fail_before_importing_execution(runner, monkeypatch, capsys, stage):
    monkeypatch.setitem(sys.modules, "adaptive_vs_fixed_experiment", None)
    with pytest.raises(SystemExit) as error:
        call_cli(runner, monkeypatch, stage)
    assert error.value.code == 2
    assert f"{stage} is disabled before the author-approved freeze" in capsys.readouterr().err


@pytest.mark.parametrize("seed", [5, 1000, 1019, 1020])
def test_engine_rejects_non_development_seed_before_building_case(runner, monkeypatch, seed):
    import adaptive_vs_fixed_experiment as experiment

    monkeypatch.setattr(experiment, "_build_case", unexpected_execution)
    study = experiment.load_study()
    coordinate = {**study["verify"], "seed": seed}
    with pytest.raises(ValueError, match="declared development seeds only"):
        experiment.run_case(study, "P0", **coordinate)


def test_reduced_matrix_keeps_blank_pairs_and_limits_mismatch(runner, monkeypatch):
    import adaptive_vs_fixed_experiment as experiment

    monkeypatch.setattr(experiment, "_build_case", unexpected_execution)
    study = experiment.load_study()
    for stage, first_seed, policy_count in (("development", 0, 5), ("heldout", 1000, 3)):
        blank_count = 0
        for group in experiment.planned_groups(study, stage):
            coordinate = group[0]
            if coordinate["scenario"] == "blank":
                assert coordinate["size"] == "medium"
                assert first_seed <= coordinate["seed"] < first_seed + 3
                assert {case["policy"] for case in group} == {"P0", "P3"}
                blank_count += 1
            else:
                assert len(group) == policy_count
                if coordinate["scenario"] == "wind_mismatch":
                    assert coordinate["speed"] == "r100"
                if stage == "heldout":
                    assert {case["policy"] for case in group} == {"P0", "P3", "P4"}
        assert blank_count == 9
    with pytest.raises(ValueError, match="outside the declared development matrix"):
        experiment.run_case(study, "P4", "r100", "medium", "blank", 0)
    with pytest.raises(ValueError, match="outside the declared development matrix"):
        experiment.run_case(study, "P0", "r025", "medium", "wind_mismatch", 0)


@pytest.fixture
def small_study(runner, monkeypatch):
    import adaptive_vs_fixed_experiment as experiment

    study = {
        "speeds": {"speed": {}},
        "sizes": {"size": 1},
        "scenarios": {"scene": {}},
        "development_seeds": [4, 1, 3, 2],
        "policies": {"P0": "fixed", "P3": "adaptive"},
        "verify": {"speed": "speed", "size": "size", "scenario": "scene", "seed": 1},
        "causal_replay": {"selection": "lowest_seed_per_cell"},
        "matrix": {"development": [
            {"speeds": ["speed"], "sizes": ["size"], "scenarios": ["scene"], "policies": ["P0", "P3"]},
        ]},
    }
    monkeypatch.setattr(experiment, "load_study", lambda: study)
    monkeypatch.setattr(experiment, "describe_study", lambda _study: {})
    monkeypatch.setattr(runner, "invocation", lambda: {})
    monkeypatch.setattr(runner, "provenance", lambda _study: {"study_sha256": runner.study_digest(_study)})
    return study


def test_replay_selection_uses_lowest_eligible_seed_by_cell_and_phase(runner):
    import adaptive_vs_fixed_experiment as experiment

    study = experiment.load_study()
    for stage, expected_seed, expected_cases in (("development", 0, 156), ("heldout", 1000, 96)):
        groups = list(experiment.planned_groups(study, stage))
        plan = runner.replay_plan(study, groups, stage)
        assert plan == runner.replay_plan(study, reversed(groups), stage)
        assert plan["planned_cases"] == expected_cases
        assert {world["seed"] for world in plan["worlds"]} == {expected_seed}
        assert len(plan["worlds"]) == 33
        assert all(world["policies"] == ["P0", "P3"] for world in plan["worlds"] if world["scenario"] == "blank")

        excluded_cell = runner.world_key(plan["worlds"][0])
        trimmed = [group for group in groups if runner.world_key(group[0]) != excluded_cell]
        changed = runner.replay_plan(study, trimmed, stage)
        assert changed["worlds"][0]["seed"] == expected_seed + 1
        assert changed["worlds"][1:] == plan["worlds"][1:]


def test_development_cli_shards_paired_worlds_and_resumes(runner, monkeypatch, capsys, tmp_path, small_study):
    import adaptive_vs_fixed_experiment as experiment

    calls = []

    def fake_case(_study, *, verify, truth_cache, replay, **job):
        assert not verify
        calls.append((job["seed"], job["policy"], replay, truth_cache))
        return {**job, "wall_seconds": .25, "replayed_causal_loss": replay}

    monkeypatch.setattr(experiment, "run_case", fake_case)
    common = ("development", "--output", str(tmp_path), "--shard")

    call_cli(runner, monkeypatch, *common, "0")
    first = json.loads(capsys.readouterr().out)
    call_cli(runner, monkeypatch, *common, "1")
    second = json.loads(capsys.readouterr().out)
    assert [call[:3] for call in calls] == [
        (4, "P0", False), (4, "P3", False), (1, "P0", True), (1, "P3", True),
    ]
    assert calls[0][3] is calls[1][3]
    assert calls[2][3] is calls[3][3]
    assert calls[0][3] is not calls[2][3]
    assert (first["shard"], second["shard"]) == (0, 1)
    assert first["shards"] == second["shards"] == 4
    assert first["shard_cases"] == second["shard_cases"] == 2
    assert (first["recorded_replay_cases"], second["recorded_replay_cases"]) == (0, 2)

    monkeypatch.setattr(experiment, "run_case", unexpected_execution)
    monkeypatch.setattr(experiment, "TruthCache", unexpected_execution)
    call_cli(runner, monkeypatch, *common, "0", "--resume")
    assert json.loads(capsys.readouterr().out) == first


def test_partial_world_resume_builds_only_for_first_missing_policy(runner, monkeypatch, capsys, tmp_path, small_study):
    import adaptive_vs_fixed_experiment as experiment

    calls = []
    should_interrupt = True

    class FakeTruthCache:
        used = False

    def fake_case(_study, *, verify, truth_cache, replay, **job):
        assert not verify and replay
        hit = truth_cache.used
        truth_cache.used = True
        calls.append((job["policy"], hit, truth_cache))
        if should_interrupt and job["policy"] == "P3":
            raise ValueError("Fixture interruption")
        return {**job, "wall_seconds": .25, "replayed_causal_loss": True, "truth_cache_hit": hit}

    monkeypatch.setattr(experiment, "run_case", fake_case)
    monkeypatch.setattr(experiment, "TruthCache", FakeTruthCache)
    args = ("development", "--output", str(tmp_path), "--shard", "1")
    stage_path = tmp_path / "development"
    groups = list(experiment.planned_groups(small_study, "development"))
    with pytest.raises(SystemExit):
        call_cli(runner, monkeypatch, *args)
    assert "Fixture interruption" in capsys.readouterr().err
    assert runner.report_stage(stage_path, "development", small_study, groups)["recorded_cases"] == 1
    should_interrupt = False
    call_cli(runner, monkeypatch, *args, "--resume")
    assert json.loads(capsys.readouterr().out)["recorded_replay_cases"] == 2
    assert [call[:2] for call in calls] == [("P0", False), ("P3", True), ("P3", False)]
    assert calls[0][2] is calls[1][2] and calls[1][2] is not calls[2][2]

    persisted_case = runner.record_path(stage_path, groups[1][0])
    record = runner.read_json(persisted_case)
    persisted_case.write_text(json.dumps({**record, "replayed_causal_loss": False}), encoding="utf-8")
    with pytest.raises(ValueError, match="Causal replay status differs"):
        runner.report_stage(stage_path, "development", small_study, groups)
    with pytest.raises(SystemExit):
        call_cli(runner, monkeypatch, *args, "--resume")
    assert "Causal replay status differs" in capsys.readouterr().err
    persisted_case.write_text(json.dumps(record), encoding="utf-8")

    manifest_path = stage_path / "manifest.json"
    manifest = runner.read_json(manifest_path)
    manifest["causal_replay"]["worlds"][0]["seed"] = 4
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Manifest does not match"):
        runner.report_stage(stage_path, "development", small_study, groups)
    with pytest.raises(SystemExit):
        call_cli(runner, monkeypatch, *args, "--resume")
    assert "replay plan differs" in capsys.readouterr().err


def test_verify_shares_truth_and_retains_full_trace(runner, monkeypatch, capsys, tmp_path, small_study):
    import adaptive_vs_fixed_experiment as experiment

    caches = []

    def fake_case(_study, *, truth_cache, verify, replay, **job):
        assert verify and replay
        cache_hit = bool(caches)
        caches.append(truth_cache)
        return {**job, "wall_seconds": .25, "duration_seconds": 5.0, "j_over_t": .125,
                "startup_sha256": "fixture", "replayed_causal_loss": True,
                "truth_cache_hit": cache_hit, "execution": {"trace": "fixture"}}

    monkeypatch.setattr(experiment, "run_case", fake_case)
    call_cli(runner, monkeypatch, "verify", "--output", str(tmp_path / "verify-pair"))
    result = json.loads(capsys.readouterr().out)
    assert len(caches) == 2 and caches[0] is caches[1]
    assert [case["policy"] for case in result["cases"]] == ["P0", "P3"]
    assert [case["truth_cache_hit"] for case in result["cases"]] == [False, True]
    for case in result["cases"]:
        assert runner.read_json(Path(case["artifact"]))["execution"] == {"trace": "fixture"}
