"""Algorithm 1 and 2 checks using deterministic support and risk oracles."""

import numpy as np
import pytest
from scipy.spatial.distance import pdist

from pandora.actions import ActionSpace
from pandora.config import EnvelopeConfig
from pandora.contracts import ProjectionError, fallback_envelope
from pandora.controller import PandoraController
from pandora.data import Episode
from pandora.synthesis import EnvelopeSynthesizer, candidate_actions


class Model:
    def predict(self, x):
        return np.zeros((len(x), 5)), x[:, 1] + 0.9 * (x[:, 2] < 0.2)


class Gate:
    model_id, calibration_id = "model", "calibration"

    def supported(self, x):
        return (x[:, 0] >= 0) & (x[:, 2] >= x[:, 0])

    def upper_risk(self, p):
        return np.clip(p + 0.01, 0, 1)


def make_synth(**options):
    space = ActionSpace(20, 2)
    H, limits = space.coupling_template(np.arange(space.users) % 3)
    return EnvelopeSynthesizer(
        space,
        EnvelopeConfig(deadline_ms=1000),
        Model(),
        Gate(),
        H,
        limits,
        fallback_envelope(space, H, limits),
        42,
        **options,
    )


@pytest.mark.parametrize("count", [64, 128, 256, 512])
def test_directed_candidates_are_distinct_capped_and_preserve_equalities(count):
    s = make_synth()
    neutral = s.space.neutral()
    actions = candidate_actions(s.space, neutral, [neutral] * 40, s.rng, hard=s.hard, count=count)
    assert actions.shape == (count, s.space.dim)
    assert all(s.hard.contains(a) for a in actions)
    assert pdist(actions, "chebyshev").min() > s.config.solver_tolerance
    if count != 128:
        return
    # With slack at every cap and bound, each directed pair has the same
    # anchor, opposite tangent directions and one of the three paper radii.
    centers = (actions[32:56] + actions[56:80]) / 2
    delta = actions[32:56] - centers
    dirs = s.space.tangent(s.H)
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    for center, step in zip(centers, delta):
        assert np.any(np.all(np.isclose(actions[:32], center), axis=1))
        assert round(np.linalg.norm(step), 6) in {0.05, 0.1, 0.2}
        assert np.max(dirs @ step) == pytest.approx(np.linalg.norm(step))
    for i, action in enumerate(actions[80:]):
        other = [block for j, block in enumerate(s.space.blocks) if j != i % 3]
        keep = np.r_[tuple(other)]
        assert np.any(np.all(np.isclose(actions[:32, keep], action[keep]), axis=1))


@pytest.mark.parametrize(
    "options,nrows",
    [
        ({}, 11),
        ({"coupling": False}, 0),
        ({"omit": "cell"}, 9),
        ({"omit": "slice"}, 8),
        ({"omit": "slice-cell"}, 5),
    ],
)
def test_anchor_overrides_quantiles_and_ablation_only_affects_fitted_rows(options, nrows):
    s = make_synth(**options)
    survivors = np.tile(s.space.neutral(), (32, 1))
    anchor = survivors[0]
    anchor[0], anchor[-1] = 0.25, 0.9
    e = s.fit_envelope(survivors, anchor)
    assert len(e.H) == nrows
    assert len(s.hard.H) == len(s.fallback.H) == 11
    assert e.contains(anchor)
    assert e.lower[0] == 0.25 and e.upper[-1] == 0.9
    np.testing.assert_allclose(e.h, np.maximum(e.H @ survivors[1], e.H @ anchor), atol=1e-12)


def test_nearest_anchor_uses_block_normalized_cost():
    s = make_synth()
    proposal = s.space.neutral()
    rho, priority = proposal.copy(), proposal.copy()
    rho[0] += 0.2
    priority[-1] += 0.1
    # A larger single-coordinate change can cost less in the 20-user block.
    np.testing.assert_array_equal(s.closest(np.stack([priority, rho]), proposal), rho)


def test_unchanged_output_gated_each_slot_and_version_bound():
    s = make_synth()
    ctr = PandoraController(s)
    a = s.space.neutral()
    d = ctr.decide([0, 0], a, 0)
    assert d.path == "unchanged" and d.synthesis["candidates"] == 128
    assert (d.model_id, d.calibration_id) == s.version
    assert (ctr.active.model_id, ctr.active.calibration_id) == s.version
    rejected = ctr.decide([0, 0.095], a, 1)
    assert rejected.reason == "output-risk" and rejected.path == "fallback"
    assert rejected.adjusted_risk == pytest.approx(0.105)
    assert rejected.synthesis is None
    s.calibrator.calibration_id = "updated"
    assert ctr.decide([0, 0], a, 2).reason == "envelope-unavailable"
    assert ctr.decide([-1, 0], a, 3).reason == "unsupported-proposal"
    fresh = ctr.decide([0, 0], a, s.config.period)
    assert fresh.refresh_index == 1 and fresh.path == "unchanged"
    assert ctr.active.calibration_id == "updated"


def test_go_hp_shares_projection_and_current_output_checks():
    s = make_synth()
    ctr = PandoraController(s, "go-hp")
    a = s.space.neutral()
    a[s.space.blocks[0]] = 1
    d = ctr.decide([0, 0], a, 0)
    assert d.path == "corrected" and d.synthesis is None and d.refresh_ms == 0
    np.testing.assert_allclose(d.action[:20], 0.9, atol=1e-6)
    assert d.distance == pytest.approx(0.1)
    unsupported = ctr.decide([0.95, 0], a, 1)
    assert unsupported.supported and unsupported.reason == "output-unsupported"
    assert s.fallback.contains(unsupported.action)
    assert ctr.decide([0, 0.2], a, 2).reason == "output-risk"


def test_refresh_time_is_outside_dispatch_deadline(monkeypatch):
    s = make_synth()
    s.config.deadline_ms = 20
    ctr = PandoraController(s)
    clock = iter([0, 1, 1, 1.001, 1.002, 1.003, 1.004])
    monkeypatch.setattr("pandora.controller.perf_counter", lambda: next(clock))
    d = ctr.decide([0, 0], s.space.neutral(), 0)
    assert d.refresh_ms == 1000 and d.dispatch_ms == pytest.approx(4)
    assert d.reason == "accepted"
    clock = iter([2, 2.021, 2.022, 2.023, 2.024])
    slow = ctr.decide([0, 0.8], s.space.neutral(), 1)
    assert slow.deadline_missed and slow.reason == "solver-deadline-failure"


def test_solver_and_fallback_failure_keep_first_cause(monkeypatch):
    s = make_synth()
    ctr = PandoraController(s, "go-hp")
    a = s.space.neutral()
    a[-3:] = 1

    def failed(*args):
        raise ProjectionError("injected solver failure")

    monkeypatch.setattr(s.hard, "project", failed)
    monkeypatch.setattr(s.fallback, "project", failed)
    d = ctr.decide([0, 0], a, 0)
    assert d.reason == "solver-deadline-failure" and d.fallback
    np.testing.assert_array_equal(d.action, s.space.neutral())


@pytest.mark.parametrize("failure", ["missing", "invalid", "risky", "timeout"])
def test_neutral_retry_and_only_confirmed_execution_in_history(failure):
    s = make_synth()
    ctr = PandoraController(s, "go-hp")
    proposal = s.space.neutral()
    proposal[0] = 0.7
    calls = []

    def deliver(a):
        calls.append(a.copy())
        if len(calls) == 2:
            return a
        if failure == "timeout":
            raise TimeoutError()
        if failure == "missing":
            return None
        a[0] = -1 if failure == "invalid" else 0.1
        return a

    d = ctr.decide([0, 0], proposal, 0, deliver)
    assert len(calls) == 2 and d.reason == "delivery-failure"
    np.testing.assert_array_equal(d.projected, proposal)
    np.testing.assert_array_equal(d.action, s.space.neutral())
    np.testing.assert_array_equal(np.array(ctr.recent), [proposal, d.action])
    with pytest.raises(ProjectionError):
        ctr.decide([0, 0], proposal, 1, lambda _: None)
    assert len(ctr.recent) == 2


def test_confirmed_changed_command_and_first_failure_precedence():
    s = make_synth()
    ctr = PandoraController(s, "go-hp")
    proposal = s.space.neutral()
    d = ctr.decide([0, 0], proposal, 0, defer_delivery=True)
    assert not ctr.recent and not d.acknowledged
    applied = proposal.copy()
    applied[0] = 0.6
    assert ctr.readback_ok([0, 0], d.projected, applied)
    ctr.acknowledge(d, proposal, applied)
    assert d.path == "corrected" and d.action[0] == 0.6
    with pytest.raises(ValueError, match="already"):
        ctr.acknowledge(d, proposal, applied)
    attempts = iter([None, proposal])
    d = ctr.decide([-1, 0], proposal, 1, lambda _: next(attempts))
    assert d.reason == "unsupported-proposal"


def test_per_slot_repair_does_not_construct_or_reuse_an_envelope():
    s = make_synth()
    ctr = PandoraController(s, "per-slot-repair")
    a = s.space.neutral()
    a[0] = 0.1
    for slot in range(2):
        d = ctr.decide([0, 0], a, slot)
        assert d.path == "corrected" and d.action[0] >= 0.2
        assert d.synthesis["candidates"] == 128 and d.refresh_ms == 0
        assert ctr.active is s.fallback
    d = ctr.decide([0, 0.9], a, 2)
    assert d.fallback and d.reason == "output-risk" and d.synthesis["safe"] == 0


def episode(s):
    a = np.tile(s.space.neutral(), (20, 1))
    return Episode(0, "calibration", np.zeros((20, 2)), a, a, a, np.zeros((20, 5)))


def test_static_calibration_envelope_never_refit_on_test_slots():
    s = make_synth()
    calibration = episode(s)
    ctr = PandoraController(s, "pandora-static", calibration)
    active = ctr.active
    assert not active.fallback
    for slot in [0, s.config.period]:
        d = ctr.decide([0, 0], s.space.neutral(), slot)
        assert d.synthesis is None and ctr.active is active
    calibration.split = "test"
    with pytest.raises(ValueError, match="calibration"):
        PandoraController(s, "pandora-static", calibration)


@pytest.mark.parametrize("method", ["risk-targeted", "random-selection"])
def test_selector_prefix_budget_and_mandatory_fallback(method):
    s = make_synth()
    s.config.correction_budget = 0.25
    ctr = PandoraController(s, method, episode(s))
    a = s.space.neutral()
    ctr.decide([0, 0], a, 0)
    a[0] = 0.9
    assert ctr.decide([0, 0.9], a, 1).path == "unchanged"
    assert ctr.decide([-1, 0], a, 2).reason == "unsupported-proposal"
    for slot in range(3, 28):
        ctr.decide([0, 0], a, slot)
        assert ctr.corrections <= (slot + 1) // 4
    assert ctr.corrections > 0
