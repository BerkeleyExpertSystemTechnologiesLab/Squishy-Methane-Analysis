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


def test_heldout_cli_requires_recorded_freeze_before_execution(runner, monkeypatch, capsys, tmp_path):
    import adaptive_vs_fixed_experiment as experiment

    monkeypatch.setattr(experiment, "run_case", unexpected_execution)
    monkeypatch.setattr(experiment, "TruthCache", unexpected_execution)
    monkeypatch.setattr(runner, "tracked_changes", lambda: "")
    with pytest.raises(SystemExit) as error:
        call_cli(runner, monkeypatch, "heldout", "--output", str(tmp_path))
    assert error.value.code == 2
    assert "requires a recorded freeze" in capsys.readouterr().err
    assert not (tmp_path / "heldout").exists()


def test_freeze_and_heldout_refuse_uncommitted_tracked_changes(runner, monkeypatch, capsys, tmp_path):
    import adaptive_vs_fixed_experiment as experiment

    monkeypatch.setattr(experiment, "run_case", unexpected_execution)
    monkeypatch.setattr(runner, "run_tests", unexpected_execution)
    monkeypatch.setattr(runner, "tracked_changes", lambda: " M scripts/run-adaptive-vs-fixed.py")
    for argv in (("freeze", "--output", str(tmp_path), "--pytest-basetemp", str(tmp_path / "t")),
                 ("heldout", "--output", str(tmp_path))):
        with pytest.raises(SystemExit):
            call_cli(runner, monkeypatch, *argv)
        assert "Tracked files differ from the committed tree" in capsys.readouterr().err
    assert not (tmp_path / "freeze").exists()


@pytest.mark.parametrize("seed", [5, 1000, 1019, 1020])
def test_engine_rejects_non_development_seed_before_building_case(runner, monkeypatch, seed):
    import adaptive_vs_fixed_experiment as experiment

    monkeypatch.setattr(experiment, "_build_case", unexpected_execution)
    study = experiment.load_study()
    coordinate = {**study["verify"], "seed": seed}
    with pytest.raises(ValueError, match="declared development seeds only"):
        experiment.run_case(study, "P0", **coordinate)


class ReachedExecution(Exception):
    pass


def reached_execution(*args, **kwargs):
    raise ReachedExecution


def test_engine_runs_heldout_cases_only_with_explicit_stage(runner, monkeypatch):
    import adaptive_vs_fixed_experiment as experiment

    monkeypatch.setattr(experiment, "_build_case", reached_execution)
    study = experiment.load_study()
    groups = list(experiment.planned_groups(study, "heldout"))
    main = next(group for group in groups if group[0]["scenario"] != "blank")
    blank = next(group for group in groups if group[0]["scenario"] == "blank")
    for case in (*main, *blank):
        with pytest.raises(ReachedExecution):
            experiment.run_case(study, **case, stage="heldout")
        with pytest.raises(ValueError, match="declared development seeds only"):
            experiment.run_case(study, **case)
    world = {key: main[0][key] for key in ("speed", "size", "scenario")}
    for seed in (0, 4, 999, 1020):
        with pytest.raises(ValueError, match="sealed seeds only"):
            experiment.run_case(study, "P0", **world, seed=seed, stage="heldout")
    for policy in ("P1", "P2", "P5"):
        with pytest.raises(ValueError, match="outside the declared heldout matrix"):
            experiment.run_case(study, policy, **world, seed=1000, stage="heldout")
    blank_world = {key: blank[0][key] for key in ("speed", "size", "scenario")}
    with pytest.raises(ValueError, match="outside the declared heldout matrix"):
        experiment.run_case(study, "P0", **blank_world, seed=1003, stage="heldout")
    with pytest.raises(ValueError, match="outside the declared heldout matrix"):
        experiment.run_case(study, "P4", **blank_world, seed=1000, stage="heldout")
    with pytest.raises(ValueError, match="restricted to the declared development reference pair"):
        experiment.run_case(study, **main[0], verify=True, stage="heldout")
    with pytest.raises(ValueError, match="Unknown execution stage"):
        experiment.run_case(study, **main[0], stage="verify")
    development_seeds = {job["seed"] for group in experiment.planned_groups(study, "development") for job in group}
    assert development_seeds == set(range(5))
    assert {job["seed"] for group in groups for job in group} == set(range(1000, 1020))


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


@pytest.fixture
def sealed_study(runner, monkeypatch, small_study):
    monkeypatch.setattr(runner, "provenance", lambda study: {
        "study_sha256": runner.study_digest(study), "input_sha256": {"study.json": "i"},
        "code_sha256": {"scripts/run-adaptive-vs-fixed.py": "c"},
    })
    small_study["sealed_seed_range_inclusive"] = [1000, 1001]
    small_study["matrix"]["heldout"] = [
        {"speeds": ["speed"], "sizes": ["size"], "scenarios": ["scene"], "policies": ["P0", "P3"]},
    ]
    small_study["analysis"] = {"heldout": {"candidates": ["P3"], "references": ["P0"]}}
    return small_study


def test_freeze_records_checks_and_gates_counts_only_heldout(runner, monkeypatch, capsys, tmp_path, sealed_study):
    import adaptive_vs_fixed_experiment as experiment

    calls = []
    offset = {"j": 0.0}

    def fake_case(_study, *, verify, truth_cache, replay, stage="development", **job):
        assert not verify
        calls.append((stage, job["seed"], job["policy"], replay))
        score = job["seed"] / 8 + (job["policy"] == "P3") + offset["j"]
        return {**job, "wall_seconds": .25, "replayed_causal_loss": replay, "configuration_sha256": "c",
                "startup_sha256": "s", "duration_seconds": 5.0, "j_over_t": score, "j": 5 * score,
                "scan_modes": ["FULL"], "delivered_readings": 3, "completed_full_scans": 1,
                "last_receipt_seconds": 4.0, "termination": "horizon", "recovery_reserve_rejections": 0}

    monkeypatch.setattr(experiment, "run_case", fake_case)
    monkeypatch.setattr(runner, "tracked_changes", lambda: "")
    monkeypatch.setattr(runner, "untracked_files", lambda: {"figure.gif": "f"})
    monkeypatch.setattr(runner, "run_tests", lambda basetemp: {"command": [str(basetemp)], "returncode": 0,
                                                                "summary": "fixture passed"})
    freeze = ("freeze", "--output", str(tmp_path), "--pytest-basetemp", str(tmp_path / "pytest"))
    record = tmp_path / "freeze" / "FREEZE.json"

    with pytest.raises(SystemExit):
        call_cli(runner, monkeypatch, *freeze)
    assert "freeze requires the complete run" in capsys.readouterr().err
    for shard in range(4):
        call_cli(runner, monkeypatch, "development", "--output", str(tmp_path), "--shard", str(shard))
    capsys.readouterr()

    offset["j"] = 1e-9
    with pytest.raises(SystemExit):
        call_cli(runner, monkeypatch, *freeze)
    assert "does not reproduce development case" in capsys.readouterr().err
    assert not record.exists()

    offset["j"] = 0.0
    calls.clear()
    call_cli(runner, monkeypatch, *freeze)
    frozen = json.loads(capsys.readouterr().out)
    assert frozen["status"] == "recorded" and frozen["tests"] == "fixture passed"
    assert calls == [("development", 1, "P0", True), ("development", 1, "P3", True)]
    saved = runner.read_json(record)
    assert saved["development"]["recorded_cases"] == saved["development"]["planned_cases"] == 8
    assert saved["development"]["recorded_replay_cases"] == 2
    assert saved["heldout"]["planned_cases"] == 4 and saved["heldout"]["policies"] == ["P0", "P3"]
    assert saved["heldout"]["causal_replay"]["worlds"][0]["seed"] == 1000
    assert saved["untracked_files"] == {"figure.gif": "f"}
    with pytest.raises(SystemExit):
        call_cli(runner, monkeypatch, *freeze)
    assert "already recorded" in capsys.readouterr().err

    calls.clear()
    heldout = ("heldout", "--output", str(tmp_path), "--shards", "2", "--shard")
    call_cli(runner, monkeypatch, *heldout, "0")
    first = json.loads(capsys.readouterr().out)
    call_cli(runner, monkeypatch, *heldout, "1")
    second = json.loads(capsys.readouterr().out)
    assert calls == [("heldout", 1000, "P0", True), ("heldout", 1000, "P3", True),
                     ("heldout", 1001, "P0", False), ("heldout", 1001, "P3", False)]
    assert (first["shard_cases"], second["shard_cases"]) == (2, 2)
    assert (first["recorded_replay_cases"], second["recorded_replay_cases"]) == (2, 0)
    assert "j_over_t" not in json.dumps([first, second])
    manifest = runner.read_json(tmp_path / "heldout" / "manifest.json")
    assert manifest["freeze_sha256"] == runner.digest(record) == frozen["freeze_sha256"]

    call_cli(runner, monkeypatch, "report", "--output", str(tmp_path))
    progress = json.loads(capsys.readouterr().out)["heldout"]
    assert progress["status"] == "complete" and progress["recorded_cases"] == 4
    assert progress["causal_replay"]["recorded_cases"] == 2
    assert "j_over_t" not in json.dumps(progress)

    original = runner.provenance
    monkeypatch.setattr(runner, "provenance", lambda study: {**original(study), "code_sha256": {"x": "changed"}})
    monkeypatch.setattr(experiment, "run_case", unexpected_execution)
    with pytest.raises(SystemExit):
        call_cli(runner, monkeypatch, *heldout, "0", "--resume")
    assert "differs from the freeze (code_sha256)" in capsys.readouterr().err
