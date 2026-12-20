"""Analytical sandbox invariants and the paper's common controller interface."""

from dataclasses import replace

import numpy as np
import pytest

from pandora.baselines import BASELINES, SINGLE, BaselineController
from pandora.config import EnvelopeConfig, SimulationConfig
from pandora.contracts import fallback_envelope
from pandora.simulator import AnalyticalRAN, observation_dim, pf_priority
from pandora.xapps import ReferenceXApps


@pytest.mark.parametrize("users,width", [(20, 265), (40, 525), (80, 1045)])
def test_profile_counts_and_previous_delivery(users, width):
    cfg = SimulationConfig(users=users, slots=2)
    for site, counts in enumerate(((12, 4, 4), (4, 12, 4), (8, 8, 4), (8, 4, 8))):
        env = AnalyticalRAN(cfg, 4, site, 1)
        np.testing.assert_array_equal(np.bincount(env.slices), np.array(counts) * (users // 20))
        assert observation_dim(env.space) == width
        obs = env.observe()
        assert obs.vector(cfg.buffer_mbit).shape == (width,)
        assert not obs.demand.any()
        np.testing.assert_array_equal(obs.previous_action, env.space.neutral())
        action = env.space.sample(np.random.default_rng(17), 1)[0]
        kpis = env.step(action)
        obs = env.observe()
        np.testing.assert_array_equal(obs.demand, env.arrivals[0])
        np.testing.assert_array_equal(obs.vector()[-env.space.dim :], action)
        np.testing.assert_array_equal(obs.loss, env.loss)
        assert kpis[3] == np.mean((obs.delay > env.max_delay) | (obs.throughput < env.min_rate))
        assert np.all(obs.cell_load <= 1 + 1e-12)


def test_traffic_offered_rate_and_structural_violations():
    cfg = SimulationConfig(slots=12)
    env = AnalyticalRAN(cfg, 0, 0, 1)
    np.testing.assert_allclose(env.offered_rates.sum(axis=1), 216.192)
    np.testing.assert_array_equal(env.packet_counts[:, env.slices == 1], 1000)
    np.testing.assert_array_equal(env.packet_bytes, np.where(env.slices == 1, 256, 1200))

    nominal = AnalyticalRAN(cfg, 0, 3, 1)
    low = AnalyticalRAN(replace(cfg, load=0.75), 0, 3, 1)
    np.testing.assert_allclose(low.offered_rates, nominal.offered_rates * 0.75)
    assert not np.any(nominal.offered_rates < nominal.min_rate)
    structural = low.offered_rates < low.min_rate
    assert structural.any()
    np.testing.assert_allclose(low.offered_rates[structural], 0.768)
    assert not structural[:, low.slices != 1].any()
    for mask in structural:
        low.step(low.space.neutral())
        np.testing.assert_array_equal(low.structural, mask)


def test_mobility_uses_paired_initial_positions_and_preserves_traffic():
    cfg = SimulationConfig(slots=5, speed_kmh=0)
    still = AnalyticalRAN(cfg, 73, 0, 1)
    moving = AnalyticalRAN(replace(cfg, speed_kmh=60), 73, 0, 1)
    np.testing.assert_array_equal(still.packet_counts, moving.packet_counts)
    np.testing.assert_array_equal(still.capacities[0], moving.capacities[0])
    np.testing.assert_array_equal(still.capacities[0], still.capacities[-1])
    assert not np.allclose(still.capacities[-1], moving.capacities[-1])


def test_online_losses_ignore_pending_packets_and_drain_is_separate():
    cfg = SimulationConfig(users=3, cells=1, slots=2, slot_seconds=0.1)
    env = AnalyticalRAN(cfg, 0, 0, 0, channel_trace=np.zeros((2, 3, 1)))
    with pytest.raises(RuntimeError, match="complete episode"):
        env.offline_loss()
    cmd = env.space.neutral()
    np.testing.assert_allclose(env.step(cmd), [0, 100, 0, 1, 0])
    assert not env.observe().loss.any()
    assert env.queue.min() > 0
    np.testing.assert_allclose(env.step(cmd), [0, 100, 1, 1, 0])
    assert env.violations.all()
    losses = env.offline_loss()
    assert losses == env.offline_loss()
    assert sum(row["sent"] for row in losses.values()) == env.packet_counts.sum()
    assert all(row["sent"] == row["undelivered"] > 0 for row in losses.values())
    np.testing.assert_array_equal(env.loss, 1)


def test_drain_can_deliver_pending_packets_without_changing_history():
    cfg = SimulationConfig(users=1, cells=1, slots=2, slot_seconds=0.1)
    # At 0.48 Mbps the cell can transmit five 1,200-byte packets per tick.
    env = AnalyticalRAN(cfg, 0, 0, 0, channel_trace=np.full((2, 1, 1), 0.48))
    env.packet_counts[:, 0] = [1, 7]
    env.step(env.space.neutral())
    kpis = env.step(env.space.neutral())
    assert kpis[2] == 0
    np.testing.assert_allclose(env.queue, [2 * 0.0096])
    assert env.offline_loss()["1200"] == {"sent": 8, "undelivered": 0}
    np.testing.assert_allclose(env.recent_throughput, [0.48])
    np.testing.assert_allclose(env.queue, [2 * 0.0096])


def test_pf_service_routing_and_drain():
    cfg = SimulationConfig(users=3, cells=2, slots=2, slot_seconds=0.1)
    capacity = np.full((2, 3, 2), 1000.0)
    env = AnalyticalRAN(cfg, 1, 0, 0, capacity)
    action = env.space.neutral()
    rho, nu, omega = env.space.split(action)
    rho[:] = [0.2, 0.3, 0.4]
    omega[:] = [0.8, 0.5, 0.4]
    nu[:] = [0.4, 0.6]
    weights = pf_priority(rho, omega, env.slices, capacity[0], np.ones(3))
    expected = (rho + 0.05) * (omega[env.slices] + 0.05) * 1000 / 1.05
    np.testing.assert_allclose(weights[:, 0], expected)
    packets = np.ones(3, dtype=int)
    routed = sum(env._route(packets, nu) for _ in range(100))
    np.testing.assert_array_equal(routed, nu * 100)
    for _ in range(2):
        kpis = env.step(action)
        assert kpis[2] == 0
        np.testing.assert_allclose(env.throughput, env.arrivals[env.slot - 1])
    assert all(row["undelivered"] == 0 for row in env.offline_loss().values())


def test_reference_gains_and_three_slot_steering_persistence():
    cfg = SimulationConfig(users=3, slots=5)
    env = AnalyticalRAN(cfg, 0, 0, 0)
    xapps = ReferenceXApps(env.space, cfg)
    t = env.observe()
    t.throughput[:] = np.asarray(cfg.min_rate_mbps)[t.slices] * [0, 0.5, 2]
    t.slice_delay[:] = np.asarray(cfg.max_delay_ms) * [0, 1, 2]
    t.capacity[:] = cfg.bandwidth_mhz * np.log2(1 + 10 ** (np.array([0, 8]) / 10))
    rho, nu, omega = env.space.split(xapps.propose(t))
    np.testing.assert_allclose(rho, [0.65, 0.575, 0.35])
    np.testing.assert_allclose(omega, [0.3, 0.5, 0.7])
    np.testing.assert_allclose(nu[:, 0], 0.55)
    t.cell_load[:] = [0, 1]  # 8 dB - 6 dB resets the three-slot counter.
    xapps.propose(t)
    t.cell_load[:] = 0
    for _ in range(2):
        xapps.propose(t)
        assert np.all(xapps.target == 0)
    xapps.propose(t)
    assert np.all(xapps.target == 1)


def test_alternative_scores_deadlines_and_moving_load():
    cfg = SimulationConfig(users=3, slots=5, controller_family="alternative")
    env = AnalyticalRAN(cfg, 0, 0, 0)
    xapps = ReferenceXApps(env.space, cfg)
    t = env.observe()
    t.queue[:] = [1, 2, 3]
    t.recent_throughput[:] = [2, 2, 1]
    t.delay[:] = (np.asarray(cfg.max_delay_ms) * [0.8, 1.5, 3])[t.slices]
    t.cell_load[:] = [1, 0]
    for _ in range(2):
        xapps.propose(t)
    t.cell_load[:] = [0, 1]
    rho, nu, omega = env.space.split(xapps.propose(t))
    np.testing.assert_allclose(rho, [1 / 6, 1 / 3, 1])
    np.testing.assert_allclose(omega, [0, 0.5, 1])
    np.testing.assert_array_equal(nu[:, 1], 1)


@pytest.mark.parametrize("method", sorted(BASELINES))
def test_comparison_policies_dispatch_valid_commands(method):
    cfg = SimulationConfig(users=3, slots=2)
    env = AnalyticalRAN(cfg, 0, 0, 0)
    space = env.space
    fallback = fallback_envelope(space, *space.coupling_template(env.slices))
    controller = BaselineController(method, space, EnvelopeConfig(), fallback, cfg)
    proposal = space.neutral()
    rho, nu, omega = space.split(proposal)
    rho[:] = omega[:] = 1
    nu[:] = [0.3, 0.7]
    assert space.proposal_valid(proposal) and not space.valid(proposal)
    for slot in range(2):
        action = controller.decide(proposal, slot, env.observe())
        assert space.valid(action)
        if method in SINGLE or method == "neutral":
            for i, block in enumerate(space.blocks):
                expected = space.normalize(proposal) if SINGLE.get(method) == i else space.neutral()
                np.testing.assert_allclose(action[block], expected[block])
        controller.feedback(action, env.step(action))
