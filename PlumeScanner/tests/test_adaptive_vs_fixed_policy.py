from dataclasses import fields, replace
import json
from pathlib import Path

import pytest

from plume_focus.adaptive_vs_fixed_policy import full_raster_config, shared_allocation_config
from plume_focus.full_fov_execution import decode_config, run_full_fov, verify_replay
from plume_focus.sensing_session import PolicyConfigV1
from plume_focus.sensing_session_v2 import PolicyConfigV2
from test_sensing_v1 import profile


ROOT = Path(__file__).resolve().parents[1]


def small_config():
    config = decode_config(json.loads((ROOT / "configs/evidence-gated-focus/coarse-demo.json").read_text()))
    instrument = profile()
    # The original arithmetic profile is too slow to complete two FULL scans
    # in this unit fixture. Scale mechanics and cadence by the same factor.
    instrument = replace(
        instrument,
        acquisition=replace(instrument.acquisition, cadence_hz=4., detector_capacity_hz=4.,
                            integration_seconds=.125),
        mechanics=replace(instrument.mechanics, sweep_vertical_fov_per_second=1.,
                          move_vertical_fov_per_second=1., move_horizontal_fov_per_second=2.),
    )
    settings = replace(config.session.settings, focus_seconds=2.75,
                       delivery_delay_seconds=.125, completion_overrun_seconds=.05)
    session = replace(config.session, instrument=instrument, settings=settings,
                      model=replace(config.model, grid_shape=(2, 2)))
    return replace(config, session=session, duration_seconds=11., evaluation_shape=(4, 4),
                   evaluation_step_seconds=.5, seed=237, simulated_noise_std=.05)


def test_full_raster_opt_in_uses_actual_startup_and_repeats_full():
    gated = small_config()
    raster = full_raster_config(gated)
    assert not gated.session.settings.full_scan_only
    assert raster.session.model == gated.session.model
    assert raster.session.instrument.digest == gated.session.instrument.digest
    assert raster.digest != gated.digest
    record = run_full_fov(raster)
    assert record["completed_full_scans"] >= 2
    assert {scan["plan"]["mode"] for scan in record["scans"]} == {"FULL"}
    verify_replay(record)


@pytest.mark.parametrize("delivery", ["stream", "batch"])
def test_reusing_clean_exposures_preserves_full_execution(delivery):
    config = replace(small_config(), delivery=delivery, cessation_seconds=7.0)
    separate = run_full_fov(config)
    shared = run_full_fov(config, reuse_clean_readings=True)
    separate.pop("offline_seconds")
    shared.pop("offline_seconds")
    assert json.dumps(shared, sort_keys=True) == json.dumps(separate, sort_keys=True)
    assert any(scan["readings"] != scan["clean_readings"] for scan in shared["scans"])


@pytest.mark.parametrize("policy_id,followup_modes", [
    ("static_corridor_segment_v2", {"FOCUS", "REFRESH"}),
    ("mass90_segment_v2", {"FOCUS", "REFRESH"}),
    ("age_rescan_v1", {"REFRESH"}),
])
def test_shared_allocation_plans_replay_with_common_startup(policy_id, followup_modes):
    gated = small_config()
    policy_path = ROOT / "configs/sensing-v2/coarse-full-startup.json"
    policy_values = json.loads(policy_path.read_text())["session"]["policy"]
    policy_type = PolicyConfigV1 if policy_id == "age_rescan_v1" else PolicyConfigV2
    policy_values["policy_id"] = policy_id
    allocation = policy_type._from_fields({field.name: policy_values[field.name] for field in fields(policy_type)})
    config = shared_allocation_config(gated, allocation)
    assert decode_config(json.loads(json.dumps(config.to_dict()))).digest == config.digest
    record = run_full_fov(config)
    gated_record = run_full_fov(gated)
    scans = record["scans"]
    first, reference = scans[0]["plan"], gated_record["scans"][0]["plan"]
    assert first["mode"] == "FULL" and first["samples"] == reference["samples"]
    assert first["segments"] == reference["segments"]
    assert scans[0]["receipt"] == gated_record["scans"][0]["receipt"]
    assert scans[0]["readings"] == gated_record["scans"][0]["readings"]
    assert len(scans) > 1
    assert all(scan["plan"]["mode"] in followup_modes for scan in scans[1:])
    assert all(scan["receipt"]["received_at_seconds"] <= config.duration_seconds + 1e-8 for scan in scans)
    assert all(scan["receipt"]["received_at_seconds"] - scan["plan"]["started_at_seconds"]
               <= config.session.settings.focus_seconds + 1e-9 for scan in scans[1:])
    verify_replay(record)
