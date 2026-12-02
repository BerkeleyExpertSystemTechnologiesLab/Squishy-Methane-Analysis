"""Opt-in directional drift for EXPLORATORY – not pre-registered runs."""

from dataclasses import asdict, dataclass, replace
import math

import numpy as np

from plume_focus.evidence_gated_execution import EvidenceGatedRunConfig
from plume_focus.sensing_execution_v2 import ScaledSyntheticSource, SyntheticSourceV2
from plume_focus.sensing_simulation import CleanMethaneSource, SourceExhausted
from plume_focus.video_sources import generate_synthetic_methane_values


@dataclass(frozen=True)
class WindDrift:
    """Sinusoidal direction offset in the azimuth/elevation plane."""

    amplitude_degrees: float = 22.5
    period_seconds: float = 180.0
    phase_degrees: float = 0.0
    angular_span_yx_degrees: tuple[float, float] = (90.0, 340.0)

    def __post_init__(self):
        span = tuple(self.angular_span_yx_degrees)
        values = (self.amplitude_degrees, self.period_seconds, self.phase_degrees, *span)
        if len(span) != 2 or any(isinstance(value, bool) or not math.isfinite(value) for value in values):
            raise ValueError("Drift settings and both angular spans must be finite numbers.")
        if self.amplitude_degrees < 0 or self.period_seconds <= 0 or min(span) <= 0:
            raise ValueError("Drift amplitude must be nonnegative. Period and spans must be positive.")
        object.__setattr__(self, "angular_span_yx_degrees", span)

    def to_dict(self):
        return asdict(self)

    def angle_degrees(self, times):
        phase = 2 * np.pi * np.asarray(times) / self.period_seconds + math.radians(self.phase_degrees)
        return self.amplitude_degrees * np.sin(phase)


@dataclass(frozen=True)
class _DriftingMethaneSource(CleanMethaneSource):
    """Rotate the existing puff field about the source at each query time.

    This kinematic approximation treats the direction as quasi-steady over a
    puff's lifetime. The original puff birth/expiry, jitter, and amplitude model
    is evaluated at the inverse-rotated coordinates. This extends the analytic
    field beyond its image crop while keeping instrument queries inside the FOV.
    """

    drift: WindDrift = WindDrift()

    def signal_at(self, times, positions_yx):
        times = np.asarray(times, dtype=float)
        positions = np.asarray(positions_yx, dtype=float)
        if positions.shape != (*times.shape, 2):
            raise ValueError("Positions must match times with a final (y,x) axis.")
        if np.any(~np.isfinite(positions)) or np.any((positions < 0) | (positions > 1)):
            raise ValueError("Source positions must be finite normalized FOV coordinates.")
        if np.any(~np.isfinite(times)) or np.any(times < 0) or (
            self.end_time_seconds is not None and np.any(times > self.end_time_seconds + 1e-10)
        ):
            raise SourceExhausted("Synthetic source has no sample at the requested time.")

        angle = np.deg2rad(self.drift.angle_degrees(times))
        sine, cosine = np.sin(angle), np.cos(angle)
        height, width = (size - 1 for size in self.config.shape)
        source_y, source_x = self.config.source
        span_y, span_x = self.drift.angular_span_yx_degrees
        dy = (positions[..., 0] - source_y / height) * span_y
        dx = (positions[..., 1] - source_x / width) * span_x
        rows = source_y + (cosine * dy - sine * dx) * (height / span_y)
        cols = source_x + (sine * dy + cosine * dx) * (width / span_x)
        # Preserve the native arithmetic and exact values at zero offset.
        rows = np.where(angle == 0, positions[..., 0] * height, rows)
        cols = np.where(angle == 0, positions[..., 1] * width, cols)
        return generate_synthetic_methane_values(
            self.config, times * self.config.fps, rows, cols, clean_signal=True,
        )


@dataclass(frozen=True)
class _DriftingSourceConfig:
    baseline: SyntheticSourceV2
    drift: WindDrift

    @property
    def end_time_seconds(self):
        return self.baseline.end_time_seconds

    def build(self):
        baseline = self.baseline.build()
        source = _DriftingMethaneSource(baseline.source.config, baseline.end_time_seconds, self.drift)
        return ScaledSyntheticSource(source, baseline.scale)


@dataclass(frozen=True)
class _DriftingRunConfig:
    # The unchanged config and hash belong to the native controller trace.
    # Run manifests must record drift.to_dict() as additional trial identity.
    baseline: EvidenceGatedRunConfig
    drift: WindDrift

    def __getattr__(self, name):
        return getattr(self.baseline, name)

    def build_source(self):
        # Delegate birth signal scaling, cessation, and activity windows to the
        # same builders used by the base simulator. Replace its source only.
        adapter = _DriftingSourceConfig(self.baseline.source, self.drift)
        return replace(self.baseline, source=adapter).build_source()


def with_wind_drift(config, drift: WindDrift | None):
    """Opt in after constructing a native P0, P3, or P4 run configuration.

    Sensor readings and evaluator truth use the drifting field. The controller
    receives the base case's fixed causal wind. The default preserves the exact
    input configuration. Attach the drift parameters to the exploratory result
    alongside the native, replay-compatible configuration.
    """
    if drift is None or drift.amplitude_degrees == 0:
        return config
    return _DriftingRunConfig(config, drift)
