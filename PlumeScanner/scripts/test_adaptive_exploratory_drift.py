"""Focused regression tests for the opt-in exploratory source adapter."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from adaptive_exploratory_drift import WindDrift, with_wind_drift
from plume_focus.adaptive_vs_fixed_policy import full_raster_config
from plume_focus.evidence_gated_execution import EvidenceGatedRunConfig
from plume_focus.full_fov_execution import decode_config
from plume_focus.recovery_reserve_execution import recovery_reserve_config


@pytest.fixture
def baseline():
    root = Path(__file__).resolve().parents[1]
    path = root / "configs/evidence-gated-focus/coarse-demo.json"
    return EvidenceGatedRunConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))


def test_default_field_and_configuration_are_exactly_preserved(baseline):
    times = np.array([0.0, 2.75, 7.125, 15.0])
    positions = np.array([[0.55, 0.15], [0.55, 0.21], [0.56, 0.24], [0.58, 0.32]])
    nominal_values = baseline.build_source().signal_at(times, positions)
    drifted_values = with_wind_drift(baseline, WindDrift()).build_source().signal_at(times, positions)

    assert np.array_equal(drifted_values[:1], nominal_values[:1])
    assert not np.array_equal(drifted_values[1:], nominal_values[1:])
    for settings in (None, WindDrift(amplitude_degrees=0)):
        control = with_wind_drift(baseline, settings)
        assert control is baseline
        assert control.digest == baseline.digest
        assert np.array_equal(control.build_source().signal_at(times, positions), nominal_values)


@pytest.mark.parametrize("bind_policy", [full_raster_config, lambda config: config, recovery_reserve_config])
def test_opt_in_retains_native_causal_configuration_and_controller(baseline, bind_policy):
    config = bind_policy(baseline)
    drifted = with_wind_drift(config, WindDrift())
    native = decode_config(drifted.to_dict())

    assert drifted.wind is config.wind
    assert drifted.digest == config.digest == native.digest
    assert type(drifted.make_controller()) is type(native.make_controller())


def test_quarter_cycle_rotates_the_plume_and_preserves_the_source_anchor(baseline):
    settings = WindDrift()
    time = settings.period_seconds / 4
    anchor_y, anchor_x = np.array(baseline.source.source) / (np.array(baseline.source.shape) - 1)
    dy = 0.0
    dx = 24.0
    span_y, span_x = settings.angular_span_yx_degrees
    theta = np.deg2rad(settings.amplitude_degrees)
    rotated_dy = np.cos(theta) * dy + np.sin(theta) * dx
    rotated_dx = -np.sin(theta) * dy + np.cos(theta) * dx
    fixed_positions = np.array([[anchor_y, anchor_x], [anchor_y + dy / span_y, anchor_x + dx / span_x]])
    rotated_positions = np.array([
        [anchor_y, anchor_x], [anchor_y + rotated_dy / span_y, anchor_x + rotated_dx / span_x],
    ])
    times = np.full(len(fixed_positions), time)

    nominal = baseline.build_source().signal_at(times, fixed_positions)
    rotated = with_wind_drift(baseline, settings).build_source().signal_at(times, rotated_positions)

    np.testing.assert_allclose(rotated, nominal, atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        settings.angle_degrees([0, time, 2 * time, 3 * time, 4 * time]),
        [0, settings.amplitude_degrees, 0, -settings.amplitude_degrees, 0], atol=1e-13, rtol=0,
    )


def test_drift_leaves_cessation_windows_and_signal_scale_in_effect(baseline):
    timed = replace(baseline, cessation_seconds=4, active_windows=((1, 5),))
    doubled = replace(timed, source=replace(timed.source, signal_scale=2))
    settings = WindDrift()
    times = np.array([0.0, 2.0, 4.0, 5.0])
    positions = np.tile([0.55, 0.21], (len(times), 1))
    values = with_wind_drift(timed, settings).build_source().signal_at(times, positions)
    scaled = with_wind_drift(doubled, settings).build_source().signal_at(times, positions)

    assert values[1] > 0
    assert np.array_equal(values[[0, 2, 3]], np.zeros(3))
    assert np.array_equal(scaled, 2 * values)


@pytest.mark.parametrize("settings", [
    {"period_seconds": 0}, {"amplitude_degrees": -1}, {"phase_degrees": float("nan")},
    {"angular_span_yx_degrees": (90.0, 0)}, {"angular_span_yx_degrees": (90.0,)},
])
def test_invalid_drift_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        WindDrift(**settings)
