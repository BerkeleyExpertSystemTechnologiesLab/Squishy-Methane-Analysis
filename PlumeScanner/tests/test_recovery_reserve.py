import json
from pathlib import Path

import numpy as np
import pytest

from plume_focus.controller import SensingController
from plume_focus.evidence_gated_loop import EvidenceGatedScanner
from plume_focus.full_fov_execution import decode_config, run_full_fov, verify_replay
from plume_focus.physical_scan import compile_physical_scan
from plume_focus.recovery_reserve import (
    DEFAULT_RESERVE_SECONDS, RECOVERY_RESERVE_INSUFFICIENT, RECOVERY_RESERVE_POLICY_ID,
    RecoveryReserveScanner, RecoveryReserveSession,
)
from plume_focus.recovery_reserve_execution import recovery_reserve_config
from plume_focus.sensing_counterfactual import TruthQuadrature
from plume_focus.sensing_simulation import FakeScanner
from plume_focus.sensing_snapshot import DecisionSnapshot
from test_adaptive_vs_fixed_policy import small_config
from test_evidence_gate import execute, field, gate_session, plan
from test_full_fov_loop import ConstantSource


def ready_controllers():
    session = gate_session(focus_seconds=8., delivery_delay_seconds=.25, completion_overrun_seconds=.375)
    control = EvidenceGatedScanner(session)
    reserve = SensingController.from_session(RecoveryReserveSession(
        session.instrument, session.model, session.settings, session.source_position,
    ))
    assert isinstance(reserve, RecoveryReserveScanner)
    for controller in (control, reserve):
        startup = plan(controller)
        assert startup.mode == "FULL"
        execute(controller, startup, .6, delay=.25, overrun=.375)
        field(controller, .14, .01)
    return control, reserve


def actual_recovery_after_focus(focus, session):
    settings = session.settings
    simulator = FakeScanner(ConstantSource(.6), noise_std=0.)
    execution_settings = {"delivery_delay": settings.delivery_delay_seconds,
                          "completion_overrun": settings.completion_overrun_seconds}
    actual_focus = simulator.execute(focus, **execution_settings)
    assert actual_focus.readings[-1].acquired_at_seconds == focus.samples[-1].acquired_at_seconds
    assert actual_focus.receipt.final_position_yx == focus.final_position_yx
    last = actual_focus.readings[-1]
    recovery = compile_physical_scan(
        np.ones(session.instrument.lattice_shape, dtype=bool), session.instrument,
        scan_id="future-recovery", started_at_seconds=actual_focus.receipt.received_at_seconds,
        current_position=actual_focus.receipt.final_position_yx, return_home=session.home_yx,
        last_reading_at_seconds=last.acquired_at_seconds, last_integration_seconds=last.integration_seconds,
    )
    return simulator.execute(recovery, **execution_settings)


def test_opt_in_preserves_historical_session_and_run_hashes():
    path = Path(__file__).resolve().parents[1] / "configs/evidence-gated-focus/coarse-demo.json"
    config = decode_config(json.loads(path.read_text(encoding="utf-8")))
    candidate = recovery_reserve_config(config)
    assert config.digest == "2c43534d49a0596c3fbeae372c90d01333d3a42492ffc1e82ae924b02b276446"
    assert config.session.digest == "9ecad48119d93d483e7c5c0cf1f46e632c44055702e305dd603100ece8a4f9f9"
    assert "reserve_seconds" not in config.session.to_dict()
    assert candidate.session.settings.to_dict() == config.session.settings.to_dict()
    assert candidate.policy == RECOVERY_RESERVE_POLICY_ID
    assert candidate.session.reserve_seconds == DEFAULT_RESERVE_SECONDS
    assert candidate.digest != config.digest
    assert decode_config(json.loads(json.dumps(candidate.to_dict()))).digest == candidate.digest


@pytest.mark.parametrize("slack,expected_mode", [(-1e-5, "FULL"), (0., "FOCUS"), (1., "FOCUS")])
def test_recovery_budget_boundary_matches_actual_focus_and_full_receipts(slack, expected_mode):
    control, candidate = ready_controllers()
    expected_focus = plan(control)
    assert expected_focus.mode == "FOCUS"
    continuation = actual_recovery_after_focus(expected_focus, control.session)
    budget = (continuation.receipt.received_at_seconds - expected_focus.started_at_seconds
              + DEFAULT_RESERVE_SECONDS + slack)
    offered = plan(candidate, budget)
    assert offered.mode == expected_mode
    if expected_mode == "FOCUS":
        assert offered == expected_focus
        return
    assert offered.reason == RECOVERY_RESERVE_INSUFFICIENT
    assert offered.gate_fallback_reason == RECOVERY_RESERVE_INSUFFICIENT
    assert offered.return_home_until_seconds > offered.started_at_seconds
    assert len(offered.samples) == np.prod(candidate.session.instrument.lattice_shape)
    assert offered.required_duration_seconds <= budget


def test_reserve_rejection_states_when_even_full_will_not_fit():
    control, candidate = ready_controllers()
    budget = 8.5
    assert plan(control, budget).mode == "FOCUS"
    offered = plan(candidate, budget)
    assert offered.mode == "NONE"
    assert offered.reason == RECOVERY_RESERVE_INSUFFICIENT
    assert offered.gate_fallback_reason == "incomplete_full_scan_budget"
    assert offered.required_duration_seconds > budget
    assert not offered.samples and candidate.active_plan is None


def test_reserve_survives_ready_snapshot_and_causal_execution_replay():
    _, scanner = ready_controllers()
    snapshot = scanner.decision_snapshot()
    resumed = DecisionSnapshot.from_dict(snapshot.to_dict()).fork_controller(SensingController)
    assert resumed.session.digest == scanner.session.digest
    assert plan(resumed, 30.) == plan(scanner, 30.)

    config = recovery_reserve_config(small_config())
    truth = TruthQuadrature(config.build_source(), 0., config.duration_seconds, config.model.grid_shape,
                            config.evaluation_shape, config.evaluation_step_seconds)
    execution = run_full_fov(config, truth=truth)
    replayed = verify_replay(execution, truth=truth)
    assert isinstance(replayed, RecoveryReserveScanner)
    assert replayed.session.reserve_seconds == DEFAULT_RESERVE_SECONDS
