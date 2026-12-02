from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest

from plume_focus.controller import SensingController
from plume_focus.full_fov_execution import decode_config, run_full_fov, verify_replay
from plume_focus.info_gain_execution import info_gain_config
from plume_focus.info_gain_policy import (
    InfoGainSettings,
    InfoGainScanner,
    OrnsteinUhlenbeckBelief,
    ScoredPath,
    expected_path_gain,
    level_set_weights,
    select_path,
)
from plume_focus.physical_scan import compile_physical_scan
from plume_focus.recovery_reserve import RECOVERY_RESERVE_INSUFFICIENT
from plume_focus.sensing_counterfactual import TruthQuadrature
from plume_focus.signal_belief import SignalModelConfig, observation_weights
from test_adaptive_vs_fixed_policy import small_config
from test_evidence_gate import execute, plan
from test_recovery_reserve import actual_recovery_after_focus
from test_sensing_v1 import profile


THRESHOLD = 0.15


def column_path(column=0, *, instrument=None, start=(0.0, 0.5), home=None):
    instrument = instrument or profile()
    mask = np.zeros(instrument.lattice_shape, dtype=bool)
    mask[:, column] = True
    return compile_physical_scan(
        mask, instrument, scan_id=f"column-{column}", started_at_seconds=0.0,
        current_position=start, return_home=home,
    )


def test_ou_recovers_prior_monotonically_and_zero_time_preserves_posterior():
    model = SignalModelConfig(grid_shape=(2, 2), initial_mean=0.1)
    belief = OrnsteinUhlenbeckBelief(model, tau_seconds=6.0 / math.log(2.0))
    prior = belief.clone()
    belief.condition(0.8, np.array([1.0, 0.0, 0.0, 0.0]), 0.0025)
    posterior = belief.clone()

    belief.advance(0.0)
    np.testing.assert_array_equal(belief.mean, posterior.mean)
    np.testing.assert_array_equal(belief.covariance, posterior.covariance)

    variances = [belief.covariance[0, 0]]
    for seconds in (6.0, 12.0, 24.0, 60.0, 240.0):
        belief.advance(seconds)
        variances.append(belief.covariance[0, 0])
        persistence = 2.0 ** (-seconds / 6.0)
        np.testing.assert_allclose(belief.mean, prior.mean + persistence * (posterior.mean - prior.mean))
        np.testing.assert_allclose(
            belief.covariance,
            prior.covariance + persistence ** 2 * (posterior.covariance - prior.covariance),
        )

    assert np.all(np.diff(variances) > 0)
    np.testing.assert_allclose(belief.mean, prior.mean, atol=1e-12)
    np.testing.assert_allclose(belief.covariance, prior.covariance, atol=1e-12)


def test_symmetric_paths_have_equal_rates_under_uninformative_prior():
    model = SignalModelConfig(grid_shape=(4, 4))
    belief = OrnsteinUhlenbeckBelief(model)
    weights = level_set_weights(belief.mean, np.diag(belief.covariance), THRESHOLD)
    np.testing.assert_array_equal(weights, np.full(16, weights[0]))
    assert weights[0] > 0.0

    left, right = column_path(0), column_path(3)
    assert left.duration_seconds == pytest.approx(right.duration_seconds)
    left_gain, _ = expected_path_gain(belief, left, weights, 0.0)
    right_gain, _ = expected_path_gain(belief, right, weights, 0.0)
    assert left_gain > 0.0
    assert left_gain / left.duration_seconds == pytest.approx(right_gain / right.duration_seconds)


def test_conditioned_boundary_outranks_confident_high_signal():
    model = SignalModelConfig(grid_shape=(4, 4), correlation_length=0.02)
    belief = OrnsteinUhlenbeckBelief(model)
    basis = np.eye(16)
    for node in range(16):
        column = node % 4
        # All but the left-hand column are clearly above the threshold.
        observed = THRESHOLD if column == 0 else 0.8
        belief.condition(observed, basis[node], 0.0025)

    variances = np.diag(belief.covariance)
    boundary = level_set_weights(belief.mean, variances, THRESHOLD)
    excess = level_set_weights(belief.mean, variances, THRESHOLD, "signal_relevant")
    assert np.all(boundary[::4] > 0.24)
    assert np.all(boundary[3::4] < 1e-8)
    assert np.all(excess[3::4] > excess[::4])

    left, right = column_path(0), column_path(3)
    left_gain, _ = expected_path_gain(belief, left, boundary, 0.0)
    right_gain, _ = expected_path_gain(belief, right, boundary, 0.0)
    assert left_gain > 0.0 and left_gain > 10 * right_gain


def test_expected_gain_uses_compiled_exposures_travel_and_receipt_clock():
    model = SignalModelConfig(grid_shape=(4, 4))
    belief = OrnsteinUhlenbeckBelief(model, tau_seconds=3.0)
    raw = column_path(3, start=(0.75, 0.25))
    path = column_path(3, start=(0.75, 0.25), home=(0.0, 0.0))
    assert path.duration_seconds > raw.duration_seconds

    receipt_lag = 0.625
    weights = np.linspace(0.1, 0.3, 16)
    gain, predicted = expected_path_gain(belief, path, weights, receipt_lag)
    receipt = path.completed_at_seconds + receipt_lag
    assert predicted.time_seconds == pytest.approx(receipt)
    assert predicted.time_seconds - path.started_at_seconds == pytest.approx(
        sum(segment.completed_at_seconds - segment.started_at_seconds for segment in path.segments)
        + receipt_lag
    )

    # An independent joint Gaussian computes the same path reduction from the
    # stationary prior. This charges correlated exposures only once.
    observation_times = np.array([sample.acquired_at_seconds for sample in path.samples])
    observations = np.array([
        observation_weights(model.grid_shape, sample.position_yx, sample.footprint)
        for sample in path.samples
    ])
    time_covariance = np.exp(-np.abs(observation_times[:, None] - observation_times[None, :]) / 3.0)
    observations_covariance = ((observations @ belief.covariance @ observations.T) * time_covariance
                               + np.eye(len(observations)) * (model.sensor_noise_std / model.gain) ** 2)
    cross = (belief.covariance @ observations.T) * np.exp(-(receipt - observation_times) / 3.0)
    reduction = cross @ np.linalg.solve(observations_covariance, cross.T)
    assert gain == pytest.approx(weights @ np.diag(reduction))
    np.testing.assert_allclose(predicted.covariance, belief.covariance - reduction, atol=1e-13)
    np.testing.assert_allclose(predicted.mean, belief.mean)

    immediate_gain, _ = expected_path_gain(belief, path, weights, 0.0)
    assert gain == pytest.approx(immediate_gain * math.exp(-2.0 * receipt_lag / 3.0))
    assert belief.time_seconds == 0.0


def test_gain_is_monotone_in_reducible_variance_with_fixed_weights():
    low = OrnsteinUhlenbeckBelief(SignalModelConfig(grid_shape=(4, 4), initial_std=0.1))
    high = OrnsteinUhlenbeckBelief(replace(low.config, initial_std=0.3))
    path = column_path()
    weights = np.full(16, 0.2)
    low_gain, _ = expected_path_gain(low, path, weights, 0.25)
    high_gain, _ = expected_path_gain(high, path, weights, 0.25)
    assert high_gain > low_gain > 0.0


def test_depth_one_agrees_with_greedy_and_two_steps_compares_cumulative_rate():
    first = ScoredPath("first", "FOCUS", 5.0, 1.0, "after_first")
    second = ScoredPath("second", "FOCUS", 4.0, 1.0, "after_second")
    greedy_tail = ScoredPath("first_tail", "FOCUS", 1.0, 3.0, "done")
    better_tail = ScoredPath("second_tail", "FOCUS", 3.0, 1.0, "done")
    options = {
        "start": [second, first],
        "after_first": [greedy_tail],
        "after_second": [better_tail],
        "done": [],
    }

    chosen, rate = select_path(options.__getitem__, "start", depth=1, top_k=5)
    assert chosen.path == first.path and rate == pytest.approx(first.gain / first.duration)

    chosen, rate = select_path(options.__getitem__, "start", depth=2, top_k=5)
    greedy_rate = (first.gain + greedy_tail.gain) / (first.duration + greedy_tail.duration)
    assert chosen.path == second.path and rate >= greedy_rate
    assert rate == pytest.approx((second.gain + better_tail.gain) / (second.duration + better_tail.duration))
    restricted, restricted_rate = select_path(options.__getitem__, "start", depth=2, top_k=1)
    assert restricted.path == first.path and restricted_rate == pytest.approx(greedy_rate)


@pytest.mark.parametrize("slack,mode", [(-1e-5, "FULL"), (0.0, "FOCUS")])
def test_reserve_boundary_and_complete_full_fallback(slack, mode):
    config = info_gain_config(small_config())
    candidate = config.make_controller()
    session = candidate.session
    settings = session.settings
    startup = plan(candidate)
    actual = execute(candidate, startup, 0.15, delay=settings.delivery_delay_seconds,
                     overrun=settings.completion_overrun_seconds)
    last = actual.readings[-1]
    clock = actual.receipt.received_at_seconds
    local_costs = {}
    for column in range(session.instrument.lattice_shape[1]):
        mask = np.zeros(session.instrument.lattice_shape, dtype=bool)
        mask[:, column] = True
        focus = compile_physical_scan(
            mask, session.instrument, scan_id="local-focus", started_at_seconds=clock,
            current_position=actual.receipt.final_position_yx, last_reading_at_seconds=last.acquired_at_seconds,
            last_integration_seconds=last.integration_seconds,
        )
        recovery = actual_recovery_after_focus(focus, session)
        local_costs[focus.requested_cells] = recovery.receipt.received_at_seconds - clock + session.reserve_seconds
    budget = min(local_costs.values()) + slack
    offered = plan(candidate, budget)

    assert offered.mode == mode
    if mode == "FOCUS":
        assert offered.reason == "info_gain_selected"
        assert local_costs[offered.requested_cells] == pytest.approx(budget)
        return

    full = actual_recovery_after_focus(startup, session)
    assert offered.reason == RECOVERY_RESERVE_INSUFFICIENT
    assert offered.full_epoch == startup.full_epoch + 1
    assert offered.return_home_until_seconds > offered.started_at_seconds
    assert offered.required_duration_seconds == pytest.approx(full.receipt.received_at_seconds - clock)
    assert offered.swept_cells == tuple(range(math.prod(session.instrument.lattice_shape)))
    assert offered.samples == full.executed_plan.samples


def test_opt_in_keeps_p3_hash_and_includes_each_p5_parameter_in_its_hash():
    source = Path(__file__).resolve().parents[1] / "configs/evidence-gated-focus/coarse-demo.json"
    original = decode_config(json.loads(source.read_text(encoding="utf-8")))
    assert original.digest == "2c43534d49a0596c3fbeae372c90d01333d3a42492ffc1e82ae924b02b276446"
    assert original.session.digest == "9ecad48119d93d483e7c5c0cf1f46e632c44055702e305dd603100ece8a4f9f9"
    settings = InfoGainSettings()
    assert settings.tau_seconds == pytest.approx(6.0 / math.log(2.0))
    assert settings.concentration_threshold == THRESHOLD
    assert settings.weight_type == "level_set" and settings.lookahead_depth == 1 and settings.lookahead_k == 5

    candidate = info_gain_config(original, settings=settings)
    assert candidate.policy == "full_fov_info_gain_v1_candidate"
    assert isinstance(SensingController.from_session(candidate.session), InfoGainScanner)
    assert candidate.digest != original.digest
    assert candidate.session.model == original.session.model
    assert candidate.session.settings == original.session.settings
    assert candidate.session.instrument.digest == original.session.instrument.digest
    assert candidate.session.half_life_seconds == original.session.half_life_seconds
    assert decode_config(json.loads(json.dumps(candidate.to_dict()))).digest == candidate.digest
    for changed in (replace(settings, tau_seconds=12.0), replace(settings, concentration_threshold=0.2),
                    replace(settings, weight_type="signal_relevant"), replace(settings, lookahead_depth=2),
                    replace(settings, lookahead_k=6)):
        assert info_gain_config(original, settings=changed).digest != candidate.digest
    assert info_gain_config(original, settings=settings, reserve_seconds=6.0).digest != candidate.digest
    assert decode_config(json.loads(source.read_text(encoding="utf-8"))).digest == original.digest


def test_p5_ou_does_not_change_shared_reconstruction_for_fixed_evidence():
    baseline = small_config()
    controllers = (
        baseline.make_controller(),
        info_gain_config(baseline, settings=InfoGainSettings(tau_seconds=0.5)).make_controller(),
    )
    forecasts = []
    for controller in controllers:
        settings = controller.session.settings
        startup = plan(controller)
        execution = execute(controller, startup, 0.4,
                            delay=settings.delivery_delay_seconds, overrun=settings.completion_overrun_seconds)
        forecasts.append(controller.predictive_moments(execution.receipt.received_at_seconds + 0.5, (4, 4)))
    for p3_field, p5_field in zip(*forecasts, strict=True):
        np.testing.assert_array_equal(p5_field, p3_field)


def test_p5_native_execution_replays_and_preserves_shared_startup():
    baseline = small_config()
    candidate = info_gain_config(baseline, settings=InfoGainSettings(lookahead_depth=2))
    truth = TruthQuadrature(baseline.build_source(), 0.0, baseline.duration_seconds,
                            baseline.model.grid_shape, baseline.evaluation_shape,
                            baseline.evaluation_step_seconds)
    reference = run_full_fov(baseline, truth=truth)
    record = run_full_fov(candidate, truth=truth)
    assert math.isfinite(record["J_over_T"]) and record["J_over_T"] >= 0.0
    first, control = record["scans"][0], reference["scans"][0]
    assert first["plan"]["mode"] == "FULL" and first["startup_complete"]
    assert first["plan"]["samples"] == control["plan"]["samples"]
    assert first["plan"]["segments"] == control["plan"]["segments"]
    assert first["receipt"] == control["receipt"] and first["readings"] == control["readings"]
    assert all(scan["receipt"]["received_at_seconds"] <= candidate.duration_seconds for scan in record["scans"])
    verify_replay(record, truth=truth)
