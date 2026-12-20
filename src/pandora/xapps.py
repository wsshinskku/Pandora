"""Reference xApp families. Proposals obey local bounds before joint repair."""

from collections import deque

import numpy as np

from .actions import simplex_projection


class ReferenceXApps:
    def __init__(self, space, simulation):
        self.space, self.config = space, simulation
        self.previous = space.neutral()
        self.target = space.split(self.previous)[1].argmax(axis=1)
        self.contender = self.target.copy()
        self.persistence = np.zeros(space.users, dtype=int)
        self.loads = deque(maxlen=5)

    def _steering(self, t):
        if self.config.controller_family == "alternative":
            self.loads.append(t.cell_load.copy())
            scores = np.broadcast_to(-np.mean(self.loads, axis=0), t.capacity.shape)
            threshold = 0
        else:
            ratio = np.exp2(t.capacity / self.config.bandwidth_mhz) - 1
            scores = 10 * np.log10(np.maximum(ratio, 1e-12)) - 6 * t.cell_load
            threshold = 3
        best = scores.argmax(axis=1)
        gap = scores.max(axis=1) - scores[np.arange(self.space.users), self.target]
        qualifies = (best != self.target) & (gap >= threshold) & (gap > 0)
        self.persistence = np.where(
            qualifies, np.where(best == self.contender, self.persistence + 1, 1), 0
        )
        self.contender = best
        switch = self.persistence >= 3
        self.target[switch] = best[switch]
        return np.eye(self.space.cells)[self.target]

    def propose(self, telemetry):
        s, c, t = self.space, self.config, telemetry
        old_rho, old_nu, old_omega = s.split(self.previous)
        target = self._steering(t)
        delay_limit = np.asarray(c.max_delay_ms)
        if c.controller_family == "alternative":
            pressure = t.queue / np.maximum(t.recent_throughput, 1e-9)
            rho = pressure / max(float(pressure.max()), 1e-9)
            nu = target
            omega = np.zeros(s.slices)
            np.maximum.at(omega, t.slices, np.clip(t.delay / delay_limit[t.slices] - 1, 0, 1))
        else:
            rate = np.asarray(c.min_rate_mbps)[t.slices]
            rho = np.clip(old_rho + 0.15 * np.clip(1 - t.throughput / rate, -1, 1), 0, 1)
            nu = simplex_projection(old_nu + 0.10 * (target - old_nu))
            excess = np.clip(t.slice_delay / delay_limit - 1, -1, 1)
            omega = np.clip(old_omega + 0.20 * excess, 0, 1)
        # Preserve the individual controllers' memories, independent of dispatch.
        self.previous = s.join(rho, nu, omega)
        if c.aggressiveness == 1:
            return self.previous.copy()
        neutral = s.neutral()
        rho, nu, omega = s.split(neutral + c.aggressiveness * (self.previous - neutral))
        return s.join(np.clip(rho, 0, 1), simplex_projection(nu), np.clip(omega, 0, 1))
