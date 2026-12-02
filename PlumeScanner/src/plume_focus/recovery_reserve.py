"""Opt-in continuation budget for the evidence-gated full-FoV loop."""
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np

from plume_focus.evidence_gated_loop import EvidenceGatedScanner, EvidenceGatedSession
from plume_focus.physical_scan import compile_physical_scan
from plume_focus.sensing_contracts import finite


RECOVERY_RESERVE_POLICY_ID = "full_fov_recovery_reserve_v1_candidate"
DEFAULT_RESERVE_SECONDS = 5.0
RECOVERY_RESERVE_INSUFFICIENT = "recovery_reserve_insufficient"


@dataclass(frozen=True)
class RecoveryReserveSession(EvidenceGatedSession):
    """The P3 evidence gate together with a planned recovery reserve."""
    _POLICY_ID: ClassVar[str] = RECOVERY_RESERVE_POLICY_ID
    policy_id: str = _POLICY_ID
    reserve_seconds: float = DEFAULT_RESERVE_SECONDS

    def __post_init__(self):
        super().__post_init__()
        finite("recovery reserve", self.reserve_seconds)
        object.__setattr__(self, "reserve_seconds", float(self.reserve_seconds))


class RecoveryReserveScanner(EvidenceGatedScanner):
    def __init__(self, session: RecoveryReserveSession):
        if not isinstance(session, RecoveryReserveSession):
            raise TypeError("Recovery-reserve session required.")
        super().__init__(session)

    def _focus_block_reason(self, path, remaining, receipt_lag):
        # A normal continuation becomes available at the focus receipt.
        # Carry the last exposure clock through the exact physical compiler.
        last_sample = path.samples[-1]
        settings = self.session.settings
        received_at = (path.completed_at_seconds + settings.completion_overrun_seconds
                       + settings.delivery_delay_seconds)
        recovery = compile_physical_scan(
            np.ones(self.capabilities.lattice_shape, dtype=bool),
            self.session.instrument,
            scan_id=f"scan-{self._scan_count + 1:06d}",
            started_at_seconds=received_at,
            current_position=path.final_position_yx,
            last_reading_at_seconds=last_sample.acquired_at_seconds,
            last_integration_seconds=last_sample.integration_seconds,
            return_home=self.session.home_yx,
        )
        required = (path.duration_seconds + receipt_lag + recovery.duration_seconds
                    + receipt_lag + self.session.reserve_seconds)
        return RECOVERY_RESERVE_INSUFFICIENT if required > remaining + 1e-9 else None

    def _decorate_plan(self, plan, core):
        decorated = super()._decorate_plan(plan, core)
        if plan.reason == RECOVERY_RESERVE_INSUFFICIENT and plan.mode == "FULL":
            return replace(decorated, gate_fallback_reason=RECOVERY_RESERVE_INSUFFICIENT)
        return decorated
