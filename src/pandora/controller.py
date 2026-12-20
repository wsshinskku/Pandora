"""Algorithm 2: current-state arbitration, dispatch and checked read-back."""

from collections import deque
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from .contracts import ProjectionError


@dataclass
class Decision:
    action: np.ndarray
    projected: np.ndarray
    supported: bool
    reason: str
    model_id: str | None
    calibration_id: str | None
    refresh_index: int
    synthesis: dict | None = None
    adjusted_risk: float | None = None
    refresh_ms: float = 0.0
    dispatch_ms: float = 0.0
    deadline_missed: bool = False
    distance: float = 0.0
    normalized_distance: float = 0.0
    intervention: bool = False
    acknowledged: bool = False

    @property
    def fallback(self):
        return self.reason != "accepted"

    @property
    def path(self):
        if self.fallback:
            return "fallback"
        return "corrected" if self.intervention else "unchanged"


class PandoraController:
    def __init__(self, synthesizer, method="pandora", calibration=None):
        s = self.synthesizer = synthesizer
        self.method = method
        self.active = s.hard if method == "go-hp" else s.fallback
        self.recent = deque(maxlen=s.config.candidates // 4)
        self.weights = s.weights
        self.refresh_index = 0
        self.corrections = 0
        if method == "random-selection":
            # Draw from a distinct stream without consuming candidate randomness.
            self.selection_rng = np.random.Generator(s.rng.bit_generator.jumped())
        if method in {"pandora-static", "risk-targeted"} and (
            calibration is None or calibration.split != "calibration"
        ):
            raise ValueError(f"{method} requires a held-out calibration episode")
        if method == "pandora-static":
            history = [
                a
                for pair in zip(calibration.proposals[:-1], calibration.executed[:-1])
                for a in pair
            ]
            self.active, _ = s.synthesize(
                calibration.observations[-1], calibration.proposals[-1], history
            )
        elif method == "risk-targeted":
            x = np.column_stack((calibration.observations, calibration.proposals))
            _, scores = s.model.predict(x)
            self.threshold = float(np.quantile(scores, 1 - s.config.correction_budget))

    def _selected(self, features, slot):
        """Budget only optional corrections, using no future slot observations."""
        if self.method not in {"risk-targeted", "random-selection"}:
            return True
        s = self.synthesizer
        budget = s.config.correction_budget
        if self.corrections >= int((slot + 1) * budget + 1e-10):
            return False
        if self.method == "random-selection":
            return self.selection_rng.random() < budget
        return bool(s.model.predict(features)[1][0] >= self.threshold)

    def _output_gate(self, observation, action):
        s = self.synthesizer
        x = s.features(observation, action[None])
        if not s.calibrator.supported(x)[0]:
            return "output-unsupported", None
        _, p = s.model.predict(x)
        score = float(s.calibrator.upper_risk(p)[0])
        if not np.isfinite(p[0]) or not np.isfinite(score):
            return "output-risk", None
        if score > s.config.kappa:
            return "output-risk", score
        return "accepted", score

    def readback_ok(self, observation, projected, applied):
        """Recheck changed delivery against the physical domain and current Pass."""
        if applied is None:
            return False
        s = self.synthesizer
        try:
            applied = np.asarray(applied, dtype=float)
        except (TypeError, ValueError):
            return False
        if not s.space.valid(applied, s.config.solver_tolerance):
            return False
        return (
            np.array_equal(applied, projected)
            or self._output_gate(observation, applied)[0] == "accepted"
        )

    def _measure(self, decision, proposal):
        delta = decision.action - proposal
        decision.distance = float(np.sqrt(np.dot(self.weights, delta**2)))
        decision.normalized_distance = float(decision.distance / np.sqrt(self.weights.sum()))
        decision.intervention = decision.fallback or bool(
            np.max(np.abs(delta)) > self.synthesizer.config.solver_tolerance
        )

    def acknowledge(self, decision, proposal, executed, retried=False):
        """Commit one confirmed command after readback_ok or an exact neutral retry."""
        if decision.acknowledged:
            raise ValueError("Delivery has already been recorded")
        s = self.synthesizer
        executed = np.asarray(executed, dtype=float)
        if not s.space.valid(executed, s.config.solver_tolerance) or (
            retried and not np.array_equal(executed, s.space.neutral())
        ):
            raise ProjectionError("Delivery was not confirmed")
        if retried and not decision.fallback:
            decision.reason = "delivery-failure"
        decision.action = executed.copy()
        self._measure(decision, proposal)
        if decision.path == "corrected":
            self.corrections += 1
        self.recent.extend((np.array(proposal, copy=True), executed.copy()))
        decision.acknowledged = True
        return decision

    def _fallback(self, proposal):
        s = self.synthesizer
        tol = s.config.solver_tolerance
        try:
            action, _ = s.fallback.project(proposal, self.weights, tol)
            if s.fallback.contains(action, tol):
                return action
        except ProjectionError:
            pass
        neutral = s.space.neutral()
        if not s.fallback.contains(neutral, tol):
            raise ProjectionError("No verified feasible emergency action")
        return neutral

    def _repair(self, observation, proposal):
        """Per-slot comparison uses the lowest-cost survivor directly."""
        s = self.synthesizer
        safe, info = s.survivors(observation, proposal, self.recent)
        if len(safe):
            return s.closest(safe, proposal), info
        if info.fallback:
            info.reason = "solver-deadline-failure"
        else:
            info.reason = "output-risk" if info.supported else "output-unsupported"
        info.fallback = True
        return None, info

    def decide(self, observation, proposal, slot, dispatch=None, *, defer_delivery=False):
        """Plan a slot, then deliver locally or await an external acknowledgement.

        A synchronous dispatch callback returns the applied action, or None if
        delivery fails. A deferred caller handles the retry before acknowledging.
        """
        if slot < 0 or (dispatch is not None and defer_delivery):
            raise ValueError("Use a nonnegative slot and a single delivery mode")
        s = self.synthesizer
        c = s.config
        observation = np.asarray(observation, dtype=float)
        proposal = np.asarray(proposal, dtype=float)
        s.space.split(proposal)
        diagnostics = None
        refresh_ms = 0.0
        repair = self.method == "per-slot-repair"
        if (
            not repair
            and self.method not in {"go-hp", "pandora-static", "pandora-fallback"}
            and slot % c.period == 0
        ):
            refresh_start = perf_counter()
            self.active, diagnostics = s.synthesize(observation, proposal, self.recent)
            refresh_ms = (perf_counter() - refresh_start) * 1e3
            self.refresh_index = slot // c.period

        start = perf_counter()
        features = s.features(observation, proposal[None])
        supported = bool(s.calibrator.supported(features)[0])
        envelope = s.hard if repair else self.active
        version = s.version
        reason, score = "accepted", None
        proposed = proposal.copy()
        if not supported:
            reason = "unsupported-proposal"
        elif envelope.fallback or (
            envelope is not s.hard and (envelope.model_id, envelope.calibration_id) != version
        ):
            reason = "envelope-unavailable"
        elif not self._selected(features, slot):
            # An optional correction budget never authorizes an invalid command.
            if not s.space.valid(proposal, c.solver_tolerance):
                reason = "output-unsupported"
        else:
            try:
                if repair:
                    proposed, diagnostics = self._repair(observation, proposal)
                    reason = diagnostics.reason
                elif not envelope.contains(proposal, c.solver_tolerance):
                    proposed, _ = envelope.project(proposal, self.weights, c.solver_tolerance)
                if (perf_counter() - start) * 1e3 > c.deadline_ms:
                    reason = "solver-deadline-failure"
                elif reason == "accepted":
                    if not envelope.contains(proposed, c.solver_tolerance):
                        raise ProjectionError("Projection violates the active envelope")
                    reason, score = self._output_gate(observation, proposed)
            except ProjectionError:
                reason = "solver-deadline-failure"

        missed = (perf_counter() - start) * 1e3 > c.deadline_ms
        if missed and reason == "accepted":
            reason = "solver-deadline-failure"
        if reason != "accepted":
            proposed = self._fallback(proposal)
        decision = Decision(
            action=proposed.copy(),
            projected=proposed.copy(),
            supported=supported,
            reason=reason,
            model_id=version[0],
            calibration_id=version[1],
            refresh_index=self.refresh_index,
            synthesis=asdict(diagnostics) if diagnostics is not None else None,
            adjusted_risk=score,
            refresh_ms=refresh_ms,
            dispatch_ms=(perf_counter() - start) * 1e3,
            deadline_missed=missed,
        )
        if defer_delivery:
            self._measure(decision, proposal)
            return decision

        def deliver(command):
            try:
                return command if dispatch is None else dispatch(command.copy())
            except OSError:
                return None

        applied = deliver(proposed)
        retry = not self.readback_ok(observation, proposed, applied)
        if retry:
            applied = deliver(s.space.neutral())
        self.acknowledge(decision, proposal, applied, retried=retry)
        decision.dispatch_ms = (perf_counter() - start) * 1e3
        return decision
