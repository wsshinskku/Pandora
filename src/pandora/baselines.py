"""Comparison policies operating on the same command domain as Pandora."""

from collections import deque

import numpy as np

from .config import SimulationConfig
from .contracts import Envelope, ProjectionError, base_contract
from .simulator import pf_priority

SINGLE = {"resource-only": 0, "steering-only": 1, "qos-only": 2}
BASELINES = frozenset(
    {
        "independent",
        "neutral",
        *SINGLE,
        "static",
        "adaptive",
        "scheduler-reference",
        "qos-reference",
        "scheduler-inspired",
        "qacm-inspired",
    }
)


class BaselineController:
    def __init__(self, method, space, config, fallback, simulation=None, calibration=None):
        if method not in BASELINES:
            raise ValueError(f"Unknown reference baseline {method}")
        self.method, self.space, self.config, self.fallback = method, space, config, fallback
        self.simulation = simulation or SimulationConfig(users=space.users, cells=space.cells)
        self.active = base_contract(space)
        self.previous = space.neutral()
        self.compliant = deque(maxlen=600)
        if calibration is not None and method == "adaptive":
            for command, kpis in zip(calibration.executed, calibration.kpis):
                self.feedback(command, kpis)
            self.previous = space.neutral()

    def decide(self, proposal, slot, telemetry):
        if self.method == "neutral":
            return self.space.neutral()
        if self.method in SINGLE:
            action = self.space.neutral()
            block = self.space.blocks[SINGLE[self.method]]
            action[block] = proposal[block]
            return self.space.normalize(action)
        if self.method == "independent":
            return self.space.normalize(proposal)
        if self.method in {"static", "adaptive"}:
            if self.method == "static":
                self.active = self.fallback
            elif slot % self.config.period == 0 and len(self.compliant) >= 2:
                data = np.asarray(self.compliant)
                candidate = Envelope(
                    self.space,
                    np.clip(np.quantile(data, 0.1, axis=0), 0, 1),
                    np.clip(np.quantile(data, 0.9, axis=0), 0, 1),
                    np.empty((0, self.space.dim)),
                    np.empty(0),
                )
                if candidate.feasible_point() is not None:
                    self.active = candidate
            try:
                return self.active.project(
                    proposal, self.space.weights(self.config.weights), self.config.solver_tolerance
                )[0]
            except ProjectionError:
                return self.space.neutral()
        if self.method in {"scheduler-reference", "scheduler-inspired"}:
            return self._schedule(proposal, slot, telemetry)
        return self._qacm(proposal, telemetry)

    def _schedule(self, proposal, slot, t):
        # Compare throughput, congestion and delay pressure with cyclic tie-breaking.
        rate = np.asarray(self.simulation.min_rate_mbps)[t.slices]
        delay = np.asarray(self.simulation.max_delay_ms)[t.slices]
        rate_gap = np.maximum(1 - t.throughput / rate, 0)
        delay_gap = np.maximum(t.delay / delay - 1, 0)
        imbalance = np.ptp(t.cell_load)
        scores = [rate_gap.mean(), (rate_gap + delay_gap).mean() * imbalance, delay_gap.mean()]
        owner = max(((slot + k) % 3 for k in range(3)), key=scores.__getitem__)
        block = self.space.blocks[owner]
        action = self.previous.copy()
        action[block] = proposal[block]
        return self.space.normalize(action)

    def _qacm(self, proposal, t):
        """Bounded coordinate search using a local PF proxy, never future outcomes."""
        rate = np.asarray(self.simulation.min_rate_mbps)[t.slices]
        delay = np.asarray(self.simulation.max_delay_ms)[t.slices]
        offered = t.demand + t.queue / self.simulation.slot_seconds

        def objective(a):
            rho, nu, omega = self.space.split(a)
            m = pf_priority(rho, omega, t.slices, t.capacity, t.recent_throughput)
            m *= nu > 0
            service = t.capacity * m / np.maximum(m.sum(axis=0), 1e-9)
            received = np.minimum(nu * offered[:, None], service).sum(axis=1)
            wait = 1e3 * t.queue / np.maximum(received, 1e-6)
            return np.maximum(1 - received / rate, 0).sum() + np.maximum(wait / delay - 1, 0).sum()

        best = self.space.normalize(proposal)
        cost = objective(best)
        # Prioritize the largest deficits and alternate owners. At most 32 trials.
        order = np.argsort(t.throughput / rate - t.delay / delay)
        for i in range(16):
            user = order[(i // 3) % self.space.users]
            coord = (
                user,
                self.space.users + self.space.cells * user + t.capacity[user].argmax(),
                self.space.blocks[2].start + t.slices[user],
            )[i % 3]
            base = best.copy()
            for delta in (-0.10, 0.10):
                trial = base.copy()
                trial[coord] += delta
                trial = self.space.normalize(trial)
                value = objective(trial)
                if value < cost:
                    cost, best = value, trial
        return best

    def feedback(self, action, kpis):
        self.previous = action.copy()
        if kpis[3] <= self.config.epsilon:
            self.compliant.append(action.copy())
