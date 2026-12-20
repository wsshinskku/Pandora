"""Seeded, packet-count analytical sandbox, distinct from the paper's ns-O-RAN backend.

The local plant batches routing, FIFO expiry and PF service into windows up to
100 ms. Delay is a FIFO estimate with uniform arrivals within each batch. It
does not model PHY retransmissions, packet ID reordering or an external drain
trace. Paired traffic and channel realizations stay independent of the policy.
"""

from collections import deque
from copy import copy
from dataclasses import dataclass

import numpy as np

from .actions import ActionSpace
from .traces import synthetic_channels

# Number of eMBB, latency-sensitive and best-effort users per 20 UEs.
PROFILES = {"embb": (12, 4, 4), "latency": (4, 12, 4), "mixed": (8, 8, 4), "bursty": (8, 4, 8)}


def observation_dim(space):
    return (8 + space.cells) * space.users + space.cells + space.dim


@dataclass
class Telemetry:
    demand: np.ndarray  # Mbps in the previous window
    capacity: np.ndarray  # UE--cell rates in Mbps, available before dispatch
    slices: np.ndarray
    queue: np.ndarray  # Mbit
    throughput: np.ndarray
    delay: np.ndarray  # ms
    cell_load: np.ndarray
    loss: np.ndarray | None = None
    previous_action: np.ndarray | None = None
    recent_throughput: np.ndarray | None = None  # scheduler state for the alternative xApp
    slice_delay: np.ndarray | None = None

    def __post_init__(self):
        # Older external clients send seven arrays, without packet counts or
        # execution history. The sandbox supplies all fields, including the
        # delivery-weighted slice delay, on every observation.
        if self.loss is None:
            self.loss = np.zeros_like(self.throughput)
        if self.previous_action is None:
            self.previous_action = ActionSpace(*self.capacity.shape).neutral()
        if self.recent_throughput is None:
            self.recent_throughput = self.throughput.copy()
        if self.slice_delay is None:
            self.slice_delay = np.array(
                [
                    self.delay[self.slices == i].mean() if np.any(self.slices == i) else 0
                    for i in range(3)
                ]
            )

    def vector(self, buffer_mbit=None):
        """Raw units for training-only standardization. Retain the old call signature."""
        return np.concatenate(
            [
                self.demand,
                self.queue,
                self.capacity.ravel(),
                np.eye(3)[self.slices].ravel(),
                self.throughput,
                self.delay,
                self.loss,
                self.cell_load,
                self.previous_action,
            ]
        )


def jain(values):
    values = np.asarray(values, dtype=float)
    denominator = len(values) * np.square(values).sum()
    return float(values.sum() ** 2 / denominator) if denominator > 0 else 0.0


def _slices(profile, users, rng):
    # Largest-remainder apportionment, including small smoke-test configurations.
    quota = np.array(PROFILES[profile]) * users / 20
    counts = quota.astype(int)
    counts[np.argsort(counts - quota)[: users - counts.sum()]] += 1
    if users >= 3:
        for missing in np.flatnonzero(counts == 0):
            counts[counts.argmax()] -= 1
            counts[missing] += 1
    return rng.permutation(np.repeat(np.arange(3), counts))


def _traffic(config, profile, slices, packet_mbit, rng):
    """Precompute target rates separately from packet counts for structural checks."""
    dt = config.slot_seconds
    rates = np.array([16.0, 2.048, 4.0])[slices] * config.load
    offered = np.broadcast_to(rates, (config.slots, config.users)).copy()
    if profile == "bursty":
        # Stationary high-state probability 10 / (20 + 10).
        high = rng.random(config.users) < 1 / 3
        for row in offered:
            row *= np.where(high, 1.5, 0.5)
            high ^= rng.random(config.users) < dt / np.where(high, 10.0, 20.0)
    expected = offered * dt / packet_mbit
    # Periodic streams carry the fractional remainder across slot boundaries.
    cumulative = np.rint(expected.cumsum(axis=0)).astype(np.int64)
    packets = np.diff(cumulative, axis=0, prepend=0)
    embb = slices == 0
    packets[:, embb] = rng.poisson(expected[:, embb])
    return offered, packets


def pf_priority(rho, omega, slices, capacity, recent):
    """Scheduling weights, independent of routing shares and the command projection."""
    scale = (0.05 + rho) * (0.05 + omega[slices]) / (0.05 + recent)
    return scale[:, None] * capacity


def _airtime(weights, need):
    """Capped weighted airtime per cell, redistributing unused shares.

    The water level solves sum(min(need, level * weight)) = 1 for a
    constrained cell. A demand-limited cell uses only the airtime it needs.
    """
    active = (weights > 0) & (need > 0)
    weights = np.where(active, weights, 0)
    need = np.where(active, need, 0)
    if (need.sum(axis=0) <= 1).all():
        return need
    ratios = np.divide(need, weights, out=np.full_like(weights, np.inf), where=active)
    order = ratios.argsort(axis=0)
    demand = np.take_along_axis(need, order, axis=0)
    importance = np.take_along_axis(weights, order, axis=0)
    free = 1 - (np.cumsum(demand, axis=0) - demand)
    mass = np.cumsum(importance[::-1], axis=0)[::-1]
    level = np.divide(free, mass, out=np.zeros_like(weights), where=mass > 0).max(axis=0)
    return np.minimum(need, level * weights)


class AnalyticalRAN:
    backend_name = "analytical-sandbox"

    def __init__(self, config, seed, site, episode, channel_trace=None):
        self.config, self.site, self.episode = config, site, episode
        self.space = ActionSpace(config.users, config.cells)
        n, g, t = config.users, config.cells, config.slots
        topology_rng = np.random.default_rng([seed, site, 991])
        traffic_rng = np.random.default_rng([seed, site, episode, 817])
        self.profile = config.profiles[site % len(config.profiles)]
        self.slices = _slices(self.profile, n, topology_rng)
        if channel_trace is None:
            # Pair the route by site and seed. Traffic and channel realizations
            # remain episode-specific. Independent routes stress support transfer.
            route = episode if config.independent_routes else 0
            self.capacities = synthetic_channels(
                config,
                np.random.default_rng([seed, site, route, 709]),
                fading_rng=np.random.default_rng([seed, site, episode, 710]),
            )
        else:
            trace = np.asarray(channel_trace, dtype=float)
            if trace.shape != (t, n, g) or not np.isfinite(trace).all() or np.any(trace < 0):
                raise ValueError("Channel trace must contain finite nonnegative capacities [T,U,G]")
            self.capacities = trace.copy()

        self.packet_bytes = np.where(self.slices == 1, 256, 1200)
        self.packet_mbit = self.packet_bytes * 8e-6
        self.offered_rates, self.packet_counts = _traffic(
            config, self.profile, self.slices, self.packet_mbit, traffic_rng
        )
        self.arrivals = self.packet_counts * self.packet_mbit / config.slot_seconds
        self.min_rate = np.asarray(config.min_rate_mbps)[self.slices]
        self.max_delay = np.asarray(config.max_delay_ms)[self.slices]
        self.queue = np.zeros(n)
        self.throughput = np.zeros(n)
        self.delay = np.zeros(n)
        self.loss = np.zeros(n)
        self.cell_load = np.zeros(g)
        self.slice_delay = np.zeros(3)
        self.previous_action = self.space.neutral()
        self.violations = np.zeros(n, dtype=bool)
        self.structural = np.zeros(n, dtype=bool)
        self.slot = 0
        self.recent_throughput = np.zeros(n)
        self._windows = int(np.ceil(config.slot_seconds / 0.1))
        self._dt = config.slot_seconds / self._windows
        self._max_queue = np.floor(config.buffer_mbit / self.packet_mbit).astype(np.int64)
        self._backlog = np.zeros((n, g), dtype=np.int64)
        self._fifo = deque()
        self._deficit = np.zeros((n, g - 1))
        self._delivered = np.zeros(n, dtype=np.int64)
        self._offline = None

    def observe(self):
        if self.slot >= self.config.slots:
            raise RuntimeError("Episode completed")
        return Telemetry(
            self.arrivals[self.slot - 1].copy() if self.slot else np.zeros(self.config.users),
            self.capacities[self.slot].copy(),
            self.slices.copy(),
            self.queue.copy(),
            self.throughput.copy(),
            self.delay.copy(),
            self.cell_load.copy(),
            self.loss.copy(),
            self.previous_action.copy(),
            self.recent_throughput.copy(),
            self.slice_delay.copy(),
        )

    def _route(self, packets, nu):
        # Batched fractional steering. Carry the signed rounding deficit at each
        # cumulative boundary so packet totals are conserved, also across updates.
        quota = nu[:, :-1].cumsum(axis=1) * packets[:, None] + self._deficit
        boundaries = np.maximum.accumulate(np.clip(np.rint(quota), 0, packets[:, None]), axis=1)
        self._deficit = quota - boundaries
        return np.diff(boundaries, axis=1, prepend=0, append=packets[:, None]).astype(np.int64)

    def _tick(self, packets, command, capacity):
        rho, nu, omega = command
        accepted = np.minimum(packets, np.maximum(0, self._max_queue - self._backlog.sum(axis=1)))
        dropped = packets - accepted
        batch = self._route(accepted, nu)
        self._backlog += batch
        self._fifo.append(batch)

        weights = pf_priority(rho, omega, self.slices, capacity, self.recent_throughput)
        budget = capacity * self._dt / self.packet_mbit[:, None]
        need = np.divide(self._backlog, budget, out=np.zeros_like(budget), where=budget > 0)
        shares = _airtime(weights, need)
        served = np.minimum(self._backlog, np.floor(shares * budget + 1e-9).astype(np.int64))
        delivered = served.sum(axis=1)
        self._backlog -= served
        self.recent_throughput = delivered * self.packet_mbit / self._dt

        # Estimate FIFO delay using age of each delivered cohort, plus packet
        # serialization time on its cell. Only confirmed expirations count as drops.
        serial = np.divide(
            self.packet_mbit[:, None], capacity, out=np.zeros_like(capacity), where=capacity > 0
        )
        delay_sum = (served * serial).sum(axis=1)
        for age, cohort in enumerate(self._fifo, start=1 - len(self._fifo)):
            taken = np.minimum(cohort, served)
            delay_sum += (-age * self._dt) * taken.sum(axis=1)
            cohort -= taken
            served -= taken
        if len(self._fifo) * self._dt >= 0.2 - 1e-12:
            expired = self._fifo.popleft()
            dropped += expired.sum(axis=1)
            self._backlog -= expired
        return delivered, dropped, delay_sum * 1000, shares.sum(axis=0)

    def step(self, action):
        if self.slot >= self.config.slots:
            raise RuntimeError("Episode completed")
        if not self.space.valid(action, 1e-5):
            raise ValueError("Simulator received action outside the hard domain")
        command = self.space.split(action)
        counts = self.packet_counts[self.slot]
        dt = self.config.slot_seconds
        deliveries = np.zeros(self.config.users, dtype=np.int64)
        drops = np.zeros_like(deliveries)
        delay_sum = np.zeros(self.config.users)
        self.cell_load.fill(0)
        for k in range(self._windows):
            incoming = ((k + 1) * counts) // self._windows - (k * counts) // self._windows
            got, lost, waiting, load = self._tick(incoming, command, self.capacities[self.slot])
            deliveries += got
            drops += lost
            delay_sum += waiting
            self.cell_load += load / self._windows

        self._delivered += deliveries
        self.queue = self._backlog.sum(axis=1) * self.packet_mbit
        self.throughput = deliveries * self.packet_mbit / dt
        self.delay = np.where(
            deliveries > 0, delay_sum / np.maximum(deliveries, 1), (counts > 0) * dt * 1000
        )
        for i in range(3):
            members = self.slices == i
            received = deliveries[members].sum()
            self.slice_delay[i] = (
                delay_sum[members].sum() / received
                if received
                else (counts[members].sum() > 0) * dt * 1000
            )
        self.violations = (self.throughput < self.min_rate) | (self.delay > self.max_delay)
        self.structural = self.offered_rates[self.slot] < self.min_rate
        self.loss = drops / np.maximum(drops + deliveries, 1)
        self.previous_action = np.array(action, dtype=float, copy=True)
        self.slot += 1
        return np.array(
            [
                self.throughput.sum(),
                delay_sum.sum() / deliveries.sum() if deliveries.sum() else dt * 1000,
                drops.sum() / max(drops.sum() + deliveries.sum(), 1),
                self.violations.mean(),
                jain(self.throughput),
            ]
        )

    def offline_loss(self):
        """Count undelivered transmissions over the complete episode after drain.

        Hold the last channel and command, stop arrivals, and terminate early
        when all packets have been served or expired. No label is recomputed.
        """
        if self.slot != self.config.slots:
            raise RuntimeError("Offline loss is available only after a complete episode")
        if self._offline is None:
            # Keep the terminal queue and scheduling history unchanged.
            drain = copy(self)
            drain._backlog = self._backlog.copy()
            drain._fifo = deque(batch.copy() for batch in self._fifo)
            command = self.space.split(self.previous_action)
            received = self._delivered.copy()
            for _ in range(int(np.ceil(5 / self._dt))):
                if not drain._backlog.any():
                    break
                got, *_ = drain._tick(np.zeros_like(received), command, self.capacities[-1])
                received += got
            sent = self.packet_counts.sum(axis=0)
            self._offline = {
                str(size): {
                    "sent": int(sent[self.packet_bytes == size].sum()),
                    "undelivered": int((sent - received)[self.packet_bytes == size].sum()),
                }
                for size in (256, 1200)
            }
        return self._offline
