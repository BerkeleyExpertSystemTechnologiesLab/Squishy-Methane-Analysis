"""Opt-in headless configuration and replay binding for P5."""
from dataclasses import dataclass, fields

from plume_focus.evidence_gated_execution import EvidenceGatedRunConfig
from plume_focus.evidence_gated_loop import EvidenceGatedSession
from plume_focus.info_gain_policy import (
    INFO_GAIN_POLICY_ID, InfoGainSession, InfoGainSettings,
)
from plume_focus.recovery_reserve import DEFAULT_RESERVE_SECONDS


@dataclass(frozen=True)
class InfoGainRunConfig(EvidenceGatedRunConfig):
    session: InfoGainSession

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.session, InfoGainSession):
            raise TypeError("Information-gain session required.")

    def make_controller(self):
        return self.session._make_controller()


def info_gain_config(config: EvidenceGatedRunConfig, *, settings: InfoGainSettings | None = None,
                     reserve_seconds: float = DEFAULT_RESERVE_SECONDS) -> InfoGainRunConfig:
    """Reuse the world and evaluated estimator while opting into P5 allocation."""
    session_fields = {field.name: getattr(config.session, field.name) for field in fields(EvidenceGatedSession)}
    session_fields["policy_id"] = INFO_GAIN_POLICY_ID
    session = InfoGainSession(
        **session_fields, info_gain=InfoGainSettings() if settings is None else settings,
        reserve_seconds=reserve_seconds,
    )
    run_fields = {field.name: getattr(config, field.name) for field in fields(EvidenceGatedRunConfig)
                  if field.name != "session"}
    return InfoGainRunConfig(session=session, **run_fields)
