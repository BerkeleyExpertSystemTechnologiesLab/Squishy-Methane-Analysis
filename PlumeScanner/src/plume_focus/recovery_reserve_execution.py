"""Headless run configuration and replay binding for the recovery reserve."""
from dataclasses import dataclass, fields

from plume_focus.evidence_gated_execution import EvidenceGatedRunConfig
from plume_focus.evidence_gated_loop import EvidenceGatedSession
from plume_focus.recovery_reserve import (
    DEFAULT_RESERVE_SECONDS, RECOVERY_RESERVE_POLICY_ID, RecoveryReserveScanner, RecoveryReserveSession,
)


@dataclass(frozen=True)
class RecoveryReserveRunConfig(EvidenceGatedRunConfig):
    session: RecoveryReserveSession

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.session, RecoveryReserveSession):
            raise TypeError("Recovery-reserve session required.")

    def make_controller(self):
        return RecoveryReserveScanner(self.session)


def recovery_reserve_config(config: EvidenceGatedRunConfig, *,
                            reserve_seconds: float = DEFAULT_RESERVE_SECONDS) -> RecoveryReserveRunConfig:
    """Use the same source, instrument and estimator, with an opt-in reserve."""
    session_fields = {item.name: getattr(config.session, item.name) for item in fields(EvidenceGatedSession)}
    session_fields["policy_id"] = RECOVERY_RESERVE_POLICY_ID
    session = RecoveryReserveSession(**session_fields, reserve_seconds=reserve_seconds)
    run_fields = {item.name: getattr(config, item.name) for item in fields(EvidenceGatedRunConfig)
                  if item.name != "session"}
    return RecoveryReserveRunConfig(session=session, **run_fields)
