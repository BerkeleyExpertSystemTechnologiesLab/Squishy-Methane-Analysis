from dataclasses import fields, replace
import json
from pathlib import Path

import pytest

from plume_focus.adaptive_vs_fixed_policy import full_raster_config, shared_allocation_config
from plume_focus.sensing_session import PolicyConfigV1
from plume_focus.sensing_session_v2 import PolicyConfigV2
from test_adaptive_vs_fixed_policy import small_config


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import adaptive_vs_fixed_experiment

    return adaptive_vs_fixed_experiment


def test_paired_truth_preserves_exact_scores_and_causal_records(experiment, monkeypatch):
    coordinate = {"speed": "r025", "size": "medium", "scenario": "continuous", "seed": 0}
    gated = replace(small_config(), seed=coordinate["seed"])
    configs = {"P0": full_raster_config(gated), "P3": gated}
    template = json.loads((experiment.ROOT / experiment.ALLOCATION).read_text())["session"]["policy"]
    for policy, config_type in (("P1", PolicyConfigV2), ("P2", PolicyConfigV2), ("P4", PolicyConfigV1)):
        allocation = {field.name: template[field.name] for field in fields(config_type)}
        allocation["policy_id"] = experiment.POLICIES[policy]
        configs[policy] = shared_allocation_config(gated, config_type._from_fields(allocation))

    study = {
        "development_seeds": [coordinate["seed"]],
        "matrix": {"development": [{
            "policies": list(configs),
            "speeds": [coordinate["speed"]],
            "sizes": [coordinate["size"]],
            "scenarios": [coordinate["scenario"]],
        }]},
        "verify": coordinate,
    }
    monkeypatch.setattr(experiment, "_build_case", lambda _study, policy, *_world: configs[policy])
    cache = experiment.TruthCache()
    for policy in configs:
        verify = policy in ("P0", "P3")
        uncached = experiment.run_case(study, policy, **coordinate, verify=verify)
        cached = experiment.run_case(study, policy, **coordinate, verify=verify, replay=policy == "P4", truth_cache=cache)
        assert cached["j"].hex() == uncached["j"].hex()
        assert cached["j_over_t"].hex() == uncached["j_over_t"].hex()
        for field in ("configuration_sha256", "startup_sha256", "scan_modes", "delivered_readings", "last_receipt_seconds"):
            assert cached[field] == uncached[field]
        assert uncached["truth_cache_hit"] is None
        assert cached["truth_cache_hit"] is (policy != "P0")
        assert cached["replayed_causal_loss"] is (verify or policy == "P4")
        if verify:
            for field in ("events", "scans", "quadrature_samples"):
                assert cached["execution"][field] == uncached["execution"][field]
        else:
            assert "execution" not in cached
    assert (cache.misses, cache.hits) == (1, 4)


def test_truth_cache_rejects_different_contracts_and_keeps_one_world(experiment):
    config = replace(small_config(), seed=0)
    world = (0, "continuous", "medium", "r025")
    cache = experiment.TruthCache()
    first, hit = cache.get(world, config)
    assert not hit
    for changed in (
        replace(config, source=replace(config.source, signal_scale=0.0)),
        replace(config, cessation_seconds=1.0),
        replace(config, active_windows=((0.0, 1.0),)),
        replace(config, duration_seconds=10.0),
        replace(config, evaluation_shape=(3, 4)),
        replace(config, evaluation_step_seconds=0.25),
        replace(config, session=replace(config.session, model=replace(config.model, grid_shape=(3, 3)))),
    ):
        with pytest.raises(ValueError, match="Evaluator truth differs"):
            cache.get(world, changed)
    again, hit = cache.get(world, config)
    assert hit and again is first

    changed_world, hit = cache.get((1, *world[1:]), replace(config, seed=1))
    assert not hit and changed_world is not first
    rebuilt, hit = cache.get(world, config)
    assert not hit and rebuilt is not first
    assert (cache.misses, cache.hits) == (3, 1)
