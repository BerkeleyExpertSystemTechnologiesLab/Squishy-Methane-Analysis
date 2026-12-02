"""Opt-in comparison on the calibrated FULL/FOCUS acquisition loop."""

from dataclasses import dataclass, fields, replace
from math import prod

from plume_focus.calibrated_scanner import CalibrationSession, CalibrationSettings, CalibratedScanner
from plume_focus.calibration_execution import CalibrationRunConfig
from plume_focus.evidence_gated_execution import EvidenceGatedRunConfig
from plume_focus.sensing_compat import HistoricalPolicy
from plume_focus.sensing_messages_v2 import ScanRequestV1
from plume_focus.sensing_policy_v2 import survey_blocks
from plume_focus.sensing_session import PolicyConfigV1, SensingSessionV1, required_fields
from plume_focus.sensing_session_v2 import PolicyConfigV2, SensingSessionV2


_POLICY_TYPES = {
    "age_rescan_v1": PolicyConfigV1,
    "static_corridor_segment_v2": PolicyConfigV2,
    "mass90_segment_v2": PolicyConfigV2,
}


def full_raster_config(config: EvidenceGatedRunConfig) -> EvidenceGatedRunConfig:
    """Use the native full-only switch with the gated arm's calibrated estimator."""
    settings = replace(config.session.settings, full_scan_only=True)
    return replace(config, session=replace(config.session, settings=settings))


def shared_allocation_config(config: EvidenceGatedRunConfig, policy: PolicyConfigV1):
    """Keep the P3 truth, inference and clocks while substituting a path rule."""
    session_fields = {item.name: getattr(config.session, item.name) for item in fields(CalibrationSession)}
    settings = CalibrationSettings(**{
        item.name: getattr(config.session.settings, item.name) for item in fields(CalibrationSettings)
    })
    session = CalibrationSession(**{
        **session_fields,
        "settings": settings,
        "policy_id": "full_fov_margin_loop_v2_candidate",
    })
    run_fields = {
        item.name: getattr(config, item.name) for item in fields(CalibrationRunConfig) if item.name != "session"
    }
    return SharedAllocationRunConfig(session=session, allocation_policy=policy, **run_fields)


class SharedAllocationScanner(CalibratedScanner):
    def __init__(self, session: CalibrationSession, policy: PolicyConfigV1):
        super().__init__(session)
        session_type = SensingSessionV2 if isinstance(policy, PolicyConfigV2) else SensingSessionV1
        shape = session.instrument.lattice_shape
        cell_count = prod(shape)
        allocation_session = session_type(
            formulation_id=session_type.formulation_name,
            instrument=session.instrument,
            model=session.model,
            policy=policy,
            source_position=session.source_position,
            startup_mode="full_scene",
            initial_position_yx=session.home_yx,
            clock_origin=session.clock_origin,
            wind_mapping="Causal supplied wind in normalized FOV/s",
            physical_quadrature_weights=(1 / cell_count,) * cell_count,
        )
        self._allocator = HistoricalPolicy(allocation_session)
        self._rotation_period = (
            len(survey_blocks(shape, policy.survey_height_fov))
            if isinstance(policy, PolicyConfigV2) else shape[1]
        )

    def _plan_followup(self, now_seconds, current_position, remaining_seconds):
        settings = self.session.settings
        lag = settings.delivery_delay_seconds + settings.completion_overrun_seconds
        # The legacy planners accept candidates within their configured time
        # tolerance. Keep the shared controller's receipt ceiling even then.
        tolerance = self._allocator.session.policy.time_tolerance_seconds
        budget = min(remaining_seconds, settings.focus_seconds) - lag - max(0., tolerance - 1e-9)
        plan = self._allocator.plan(self, ScanRequestV1(budget), now_seconds, current_position)
        mode = {
            "static_corridor": "FOCUS",
            "target_met": "FOCUS",
            "reacquisition": "REFRESH",
            "no_legal_action": "NONE",
        }[plan.status]
        return plan, mode, plan.reason

    def _on_scan_finished(self, receipt):
        if self._active.mode == "REFRESH" or (self._active.mode == "FULL" and self._full_missing is None):
            self._last_survey_completed = receipt.received_at_seconds
        self._rotation %= self._rotation_period


@dataclass(frozen=True, kw_only=True)
class SharedAllocationRunConfig(CalibrationRunConfig):
    """Versioned binding of a historical planner to the shared calibrated session."""

    allocation_policy: PolicyConfigV1 | PolicyConfigV2

    def __post_init__(self):
        super().__post_init__()
        if type(self.session) is not CalibrationSession or self.session.settings.full_scan_only:
            raise ValueError("Shared allocation requires an opt-in calibrated session.")
        policy_type = _POLICY_TYPES.get(getattr(self.allocation_policy, "policy_id", None))
        if type(self.allocation_policy) is not policy_type:
            raise ValueError("Unsupported shared allocation policy.")

    @classmethod
    def _from_fields(cls, value):
        required_fields(cls, value)
        common = dict(value)
        policy = common.pop("allocation_policy")
        policy_type = _POLICY_TYPES.get(policy.get("policy_id"))
        if policy_type is None:
            raise ValueError("Unsupported shared allocation policy.")
        config = CalibrationRunConfig._from_fields(common)
        return cls(**{field.name: getattr(config, field.name) for field in fields(config)},
                   allocation_policy=policy_type._from_fields(policy))

    @property
    def policy(self) -> str:
        return self.allocation_policy.policy_id

    def make_controller(self):
        return SharedAllocationScanner(self.session, self.allocation_policy)
