"""Causal, physically compiled information-gain allocation for the P5 candidate."""
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import ClassVar, Literal

import numpy as np
from scipy.special import ndtr

from plume_focus.calibrated_scanner import CalibratedScanner
from plume_focus.evidence_gated_loop import EvidenceGatedSession
from plume_focus.physical_scan import PhysicalPlan, compile_physical_scan
from plume_focus.recovery_reserve import (
    DEFAULT_RESERVE_SECONDS, RECOVERY_RESERVE_INSUFFICIENT, recovery_required_seconds,
)
from plume_focus.sensing_contracts import Position, finite
from plume_focus.sensing_session import RequiredMessage, required_fields
from plume_focus.signal_belief import GaussianSignalBelief, observation_weights, positive_expectation


INFO_GAIN_POLICY_ID = "full_fov_info_gain_v1_candidate"
DEFAULT_TAU_SECONDS = 6.0 / math.log(2.0)
WeightType = Literal["level_set", "signal_relevant"]


@dataclass(frozen=True)
class InfoGainSettings(RequiredMessage):
    tau_seconds: float = DEFAULT_TAU_SECONDS
    concentration_threshold: float = 0.15
    weight_type: WeightType = "level_set"
    lookahead_depth: int = 1
    lookahead_k: int = 5

    def __post_init__(self):
        finite("OU e-folding time", self.tau_seconds, positive=True)
        finite("concentration threshold", self.concentration_threshold, minimum=-math.inf)
        if self.weight_type not in ("level_set", "signal_relevant"):
            raise ValueError("Unknown information-gain weight.")
        if type(self.lookahead_depth) is not int or self.lookahead_depth not in (1, 2, 3):
            raise ValueError("Lookahead depth must be 1, 2 or 3.")
        if type(self.lookahead_k) is not int or self.lookahead_k < 1:
            raise ValueError("Lookahead K must be a positive integer.")


@dataclass(frozen=True)
class InfoGainSession(EvidenceGatedSession):
    _POLICY_ID: ClassVar[str] = INFO_GAIN_POLICY_ID
    policy_id: str = _POLICY_ID
    info_gain: InfoGainSettings = InfoGainSettings()
    reserve_seconds: float = DEFAULT_RESERVE_SECONDS

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.info_gain, InfoGainSettings):
            raise TypeError("Validated information-gain settings required.")
        finite("recovery reserve", self.reserve_seconds)
        object.__setattr__(self, "reserve_seconds", float(self.reserve_seconds))

    @classmethod
    def _from_fields(cls, value):
        required_fields(cls, value)
        return super()._from_fields({
            **value, "info_gain": InfoGainSettings._from_fields(value["info_gain"]),
        })

    def _make_controller(self):
        return InfoGainScanner(self)


class OrnsteinUhlenbeckBelief(GaussianSignalBelief):
    """Planning field with a stationary spatial prior and no forced emission."""

    def __init__(self, model, *, tau_seconds=DEFAULT_TAU_SECONDS):
        super().__init__(model, transport_id="zero_inflow_v1")
        finite("OU e-folding time", tau_seconds, positive=True)
        self.tau_seconds = tau_seconds
        self.prior_covariance = self.covariance.copy()
        self.prior_covariance.flags.writeable = False

    def clone(self):
        result = super().clone()
        result.tau_seconds = self.tau_seconds
        result.prior_covariance = self.prior_covariance
        return result

    def advance(self, target_seconds, wind=None, source=None):
        finite("OU prediction time", target_seconds)
        elapsed = target_seconds - self.time_seconds
        if elapsed < -1e-10:
            raise ValueError("OU belief cannot advance backwards.")
        if elapsed <= 0:
            return
        retention = math.exp(-elapsed / self.tau_seconds)
        replenishment = -math.expm1(-2 * elapsed / self.tau_seconds)
        self.mean -= self.config.initial_mean
        self.mean *= retention
        self.mean += self.config.initial_mean
        self.covariance *= retention**2
        self.covariance += replenishment * self.prior_covariance
        self.time_seconds = target_seconds


def level_set_weights(mean, variance, concentration_threshold, weight_type="level_set"):
    """Weight the latent grid by threshold uncertainty or expected excess."""
    if weight_type == "signal_relevant":
        return positive_expectation(mean, variance, concentration_threshold)
    if weight_type != "level_set":
        raise ValueError("Unknown information-gain weight.")
    std = np.sqrt(np.maximum(variance, 0))
    standardized = np.divide(
        np.asarray(mean) - concentration_threshold, std, out=np.zeros_like(std), where=std > 0,
    )
    return np.where(std > 0, ndtr(standardized) * ndtr(-standardized), 0.0)


@lru_cache(maxsize=4096)
def _observation_stencil(shape, position_yx, footprint):
    weights = observation_weights(shape, position_yx, footprint)
    ids = np.flatnonzero(weights)
    return ids, weights[ids]


def expected_path_gain(belief, path, weights, receipt_lag):
    """Condition sequentially at exposure midpoints, scoring at the receipt."""
    updated = belief.clone()
    updated.advance(path.started_at_seconds)
    receipt_time = path.completed_at_seconds + receipt_lag
    gain = 0.0
    noise_variance = (belief.config.sensor_noise_std / belief.config.gain) ** 2
    for sample in path.samples:
        updated.advance(sample.acquired_at_seconds)
        ids, stencil = _observation_stencil(
            belief.config.grid_shape, sample.position_yx, sample.footprint,
        )
        cross = updated.covariance[:, ids] @ stencil
        innovation_variance = float(stencil @ cross[ids] + noise_variance)
        # A hypothetical reading at the current predictive mean has zero residual.
        updated.covariance -= np.outer(cross, cross) / innovation_variance
        receipt_discount = math.exp(-2 * (receipt_time - sample.acquired_at_seconds) / belief.tau_seconds)
        gain += receipt_discount * float(weights @ (cross * cross)) / innovation_variance
    updated.advance(receipt_time)
    return gain, updated


@dataclass(frozen=True)
class _PlanningState:
    belief: OrnsteinUhlenbeckBelief
    position_yx: Position
    remaining_seconds: float
    scan_index: int
    last_acquired_at: float | None
    last_integration: float | None


@dataclass(frozen=True)
class ScoredPath:
    path: PhysicalPlan
    mode: Literal["FULL", "FOCUS"]
    gain: float
    duration: float
    next_state: _PlanningState
    reason: str = "info_gain_selected"

    @property
    def rate(self):
        return self.gain / self.duration


def select_path(candidates_for_state, state, *, depth, top_k):
    """Rank roots by cumulative gain per charged second under greedy continuations."""
    ranked = sorted(candidates_for_state(state), key=lambda action: action.rate, reverse=True)
    if not ranked:
        return None, 0.0
    if depth == 1:
        return ranked[0], ranked[0].rate

    def rollout_rate(first):
        gain, duration, future = first.gain, first.duration, first.next_state
        for _ in range(depth - 1):
            followup = max(candidates_for_state(future), key=lambda action: action.rate, default=None)
            if followup is None:
                break
            gain += followup.gain
            duration += followup.duration
            future = followup.next_state
        return gain / duration

    return max(((action, rollout_rate(action)) for action in ranked[:top_k]), key=lambda result: result[1])


def _focus_masks(shape):
    """Try balanced column bands, at full height and at either half height."""
    rows, cols = shape
    bands = np.array_split(np.arange(cols), min(8, cols))
    for columns in bands:
        for top, bottom in dict.fromkeys(((0, rows), (0, rows // 2), (rows // 2, rows))):
            if top == bottom or (top == 0 and bottom == rows and len(columns) == cols):
                continue
            mask = np.zeros(shape, dtype=bool)
            mask[top:bottom, columns] = True
            yield mask


class InfoGainScanner(CalibratedScanner):
    """P5 uses a separate planning belief and the common calibrated evaluator."""

    def __init__(self, session: InfoGainSession):
        if not isinstance(session, InfoGainSession):
            raise TypeError("Information-gain session required.")
        super().__init__(session)
        self._planning_belief = OrnsteinUhlenbeckBelief(
            session.model, tau_seconds=session.info_gain.tau_seconds,
        )
        self._focus_geometries = tuple(_focus_masks(self.capabilities.lattice_shape))
        self._full_geometry = np.ones(self.capabilities.lattice_shape, dtype=bool)

    def _on_scan_finished(self, receipt):
        # The common lifecycle has validated the receipt and delivered readings.
        # No decision uses the sidecar until this action has closed.
        readings = sorted(self._pending.values(), key=lambda reading: (reading.acquired_at_seconds, reading.reading_id))
        for reading in readings:
            self._planning_belief.assimilate(reading, self._wind)
        self._planning_belief.advance(receipt.received_at_seconds)

    def _rankable_paths(self, state):
        settings = self.session.settings
        receipt_lag = settings.completion_overrun_seconds + settings.delivery_delay_seconds

        def compile_path(mask, return_home=None):
            return compile_physical_scan(
                mask, self.session.instrument, scan_id=f"scan-{state.scan_index:06d}",
                started_at_seconds=state.belief.time_seconds, current_position=state.position_yx,
                last_reading_at_seconds=state.last_acquired_at, last_integration_seconds=state.last_integration,
                return_home=return_home,
            )

        def reserves_recovery(path):
            required = recovery_required_seconds(
                path, self.session.instrument, self.session.home_yx,
                delivery_delay_seconds=settings.delivery_delay_seconds,
                completion_overrun_seconds=settings.completion_overrun_seconds,
                reserve_seconds=self.session.reserve_seconds,
            )
            return required <= state.remaining_seconds + 1e-9

        info = self.session.info_gain
        weights = level_set_weights(
            state.belief.mean, np.diag(state.belief.covariance), info.concentration_threshold, info.weight_type,
        )

        def evaluate(path, mode, reason):
            gain, future = expected_path_gain(state.belief, path, weights, receipt_lag)
            duration = path.duration_seconds + receipt_lag
            last = path.samples[-1]
            next_state = _PlanningState(
                future, path.final_position_yx, max(0.0, state.remaining_seconds - duration),
                state.scan_index + 1, last.acquired_at_seconds, last.integration_seconds,
            )
            return ScoredPath(path, mode, gain, duration, next_state, reason)

        ceiling = min(state.remaining_seconds, settings.focus_seconds)
        local_paths = [] if settings.full_scan_only else [compile_path(mask) for mask in self._focus_geometries]
        feasible = [path for path in local_paths if len(path.samples) >= settings.minimum_readings
                    and path.duration_seconds + receipt_lag <= ceiling + 1e-9]
        candidates = [evaluate(path, "FOCUS", "info_gain_selected") for path in feasible if reserves_recovery(path)]
        full = compile_path(self._full_geometry, return_home=self.session.home_yx)
        fallback = RECOVERY_RESERVE_INSUFFICIENT if feasible else "no_feasible_focus_path"
        if full.duration_seconds + receipt_lag <= state.remaining_seconds + 1e-9:
            if not candidates:
                candidates.append(evaluate(full, "FULL", fallback))
            elif reserves_recovery(full):
                candidates.append(evaluate(full, "FULL", "info_gain_full"))
        return candidates, fallback

    def _plan_followup(self, now_seconds, current_position, remaining_seconds):
        self._planning_belief.advance(now_seconds)
        last = self._last_detector_reading
        state = _PlanningState(
            self._planning_belief, current_position, remaining_seconds, self._scan_count,
            last.acquired_at_seconds if last else None, last.integration_seconds if last else None,
        )
        initial, fallback = self._rankable_paths(state)
        settings = self.session.info_gain
        selected, _ = select_path(
            lambda future: initial if future is state else self._rankable_paths(future)[0],
            state, depth=settings.lookahead_depth, top_k=settings.lookahead_k,
        )
        if selected is None:
            return None, "FULL", fallback
        return selected.path, selected.mode, selected.reason
