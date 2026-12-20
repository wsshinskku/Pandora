import numpy as np
import pytest
from scipy.optimize import minimize

from pandora.actions import ActionSpace, simplex_projection
from pandora.config import ContractConfig
from pandora.contracts import (
    Contract,
    Envelope,
    ProjectionError,
    base_contract,
    fallback_contract,
    fallback_envelope,
    hard_envelope,
)
from pandora.synthesis import ContractSynthesizer, candidate_actions


def test_weighted_projection_has_known_solution():
    space = ActionSpace(1, 1)
    contract = Contract(
        space, np.zeros(5), np.ones(5), np.array([[1.0, 0.0, 1.0, 0.0, 0.0]]), np.array([0.8])
    )
    actual, distance = contract.project(
        np.array([0.8, 1.0, 0.8, 0.5, 0.5]), np.array([1.0, 1.0, 4.0, 1.0, 1.0])
    )
    np.testing.assert_allclose(actual, [0.16, 1.0, 0.64, 0.5, 0.5], atol=1e-5)
    assert distance > 0 and contract.contains(actual)


def test_qp_agrees_with_independent_slsqp_oracle():
    rng = np.random.default_rng(31)
    space = ActionSpace(3, 2)
    H, limits = space.coupling_template(np.array([0, 1, 2]))
    contract = fallback_contract(space, space.sample(rng, 80), H, limits)
    G, b, E, e = contract.inequalities()
    weights = space.weights([1, 1.5, 2])
    for proposal in space.sample(rng, 4):
        actual, _ = contract.project(proposal, weights)
        oracle = minimize(
            lambda a: np.dot(weights, (a - proposal) ** 2),
            space.neutral(),
            jac=lambda a: 2 * weights * (a - proposal),
            method="SLSQP",
            constraints=[
                {"type": "ineq", "fun": lambda a: b - G @ a},
                {"type": "eq", "fun": lambda a: E @ a - e},
            ],
            options={"ftol": 1e-11, "maxiter": 500},
        )
        assert oracle.success
        np.testing.assert_allclose(actual, oracle.x, atol=3e-5)


def test_identity_and_sampling_preserve_simplex_and_budget():
    rng = np.random.default_rng(4)
    space = ActionSpace(4, 2)
    contract = base_contract(space)
    proposal = space.neutral()
    projected, distance = contract.project(proposal, np.ones(space.dim))
    np.testing.assert_array_equal(projected, proposal)
    assert distance == 0
    samples = contract.sample(100, rng)
    assert all(contract.contains(a) for a in samples)
    assert np.std(samples[:, 0]) > 0.01


def test_fallback_includes_neutral_and_respects_hard_limits():
    rng = np.random.default_rng(2)
    space = ActionSpace(6, 2)
    H, limits = space.coupling_template(np.arange(6) % 3)
    fallback = fallback_contract(space, space.sample(rng, 30), H, limits)
    assert fallback.contains(space.neutral())
    assert np.all(fallback.h <= limits)
    fixed = fallback_envelope(space, H, limits)
    np.testing.assert_allclose(fixed.lower, 0.35)
    np.testing.assert_allclose(fixed.upper, 0.65)
    np.testing.assert_array_equal(fallback.lower, fixed.lower)
    np.testing.assert_array_equal(fallback.upper, fixed.upper)
    np.testing.assert_array_equal(fallback.h, limits)
    singleton = Envelope(space, space.neutral(), space.neutral(), H, limits)
    np.testing.assert_allclose(singleton.sample(5, rng), np.tile(space.neutral(), (5, 1)))


def test_candidate_count_domain_and_current_proposal():
    rng = np.random.default_rng(1)
    space = ActionSpace(4, 2)
    proposal = space.neutral()
    candidates = candidate_actions(space, proposal, [], rng, 0.05)
    assert candidates.shape == (128, space.dim)
    np.testing.assert_allclose(candidates[0], proposal)
    assert all(space.valid(a) for a in candidates)


def test_invalid_contract_weights_and_nonfinite_inputs():
    space = ActionSpace(2, 1)
    contract = base_contract(space)
    with pytest.raises(ValueError):
        contract.project(space.neutral(), np.zeros(space.dim))
    with pytest.raises(ValueError):
        space.normalize(np.full(space.dim, np.nan))
    with pytest.raises(ValueError):
        Contract(
            space, np.ones(space.dim), np.zeros(space.dim), np.empty((0, space.dim)), np.empty(0)
        )


class AlwaysSupported:
    def supported(self, features):
        return np.ones(len(features), dtype=bool)

    def upper_risk(self, probabilities):
        return probabilities


class FixedRisk:
    def __init__(self, risk):
        self.risk = risk

    def predict(self, features):
        return np.zeros((len(features), 5)), np.full(len(features), self.risk)


def test_synthesis_accepts_verified_region_and_rejects_high_risk():
    space = ActionSpace(2, 1)
    H, limits = np.empty((0, space.dim)), np.empty(0)
    fallback = fallback_contract(space, [], H, limits)
    synthesis = ContractSynthesizer(
        space, ContractConfig(), FixedRisk(0), AlwaysSupported(), H, limits, fallback, 3
    )
    contract, diagnostics = synthesis.synthesize(np.zeros(2), space.neutral(), [])
    assert not diagnostics.fallback
    assert contract.feasible_point() is not None
    synthesis.model = FixedRisk(1)
    contract, diagnostics = synthesis.synthesize(np.zeros(2), space.neutral(), [])
    assert contract is fallback and diagnostics.reason == "insufficient-safe-candidates"


def test_verification_failure_shrinks_then_falls_back():
    class RejectVerification(FixedRisk):
        def predict(self, features):
            # Candidates pass; every 32-action verification batch fails.
            risk = 1 if len(features) == 32 else 0
            return np.zeros((len(features), 5)), np.full(len(features), risk)

    space = ActionSpace(2, 1)
    H, limits = np.empty((0, space.dim)), np.empty(0)
    fallback = fallback_contract(space, [], H, limits)
    synthesis = ContractSynthesizer(
        space, ContractConfig(), RejectVerification(0), AlwaysSupported(), H, limits, fallback, 3
    )
    contract, diagnostics = synthesis.synthesize(np.zeros(2), space.neutral(), [])
    assert contract is fallback
    assert diagnostics.verification_failures == 4 and diagnostics.shrinks == 3


def test_shrink_is_subset_when_anchor_is_feasible():
    space = ActionSpace(3, 2)
    contract = base_contract(space)
    shrunk = contract.shrink(space.neutral(), 0.2)
    assert all(contract.contains(a) for a in shrunk.sample(20, np.random.default_rng(3)))


@pytest.mark.parametrize("users, dim", [(20, 63), (40, 123), (80, 243)])
def test_paper_domain_and_coupling(users, dim):
    space = ActionSpace(users, 2)
    assert space.dim == dim
    labels = np.repeat([0, 1, 2], np.array([12, 4, 4]) * (users // 20))
    H, caps = space.coupling_template(labels)
    assert H.shape == (11, dim)
    np.testing.assert_allclose(caps, [0.65] * 5 + [1.10] * 6)
    np.testing.assert_allclose(space.neutral(), 0.5)
    weights = space.weights([1, 1.5, 2])
    np.testing.assert_allclose([weights[b].sum() for b in space.blocks], [1, 1.5, 2])
    a = space.sample(np.random.default_rng(users), 1)[0]
    rho, nu, priority = space.split(a)
    expected = [(nu[:, g] - rho).mean() for g in range(2)]
    expected.extend(priority[s] - rho[labels == s].mean() for s in range(3))
    expected.extend(
        priority[s] + (nu[labels == s, g] - rho[labels == s]).mean()
        for s in range(3)
        for g in range(2)
    )
    np.testing.assert_allclose(H @ a, expected, atol=1e-12)
    direction = space.tangent(H)
    np.testing.assert_allclose(direction[:, space.blocks[1]].reshape(-1, 2).sum(1), 0, atol=1e-12)


def test_candidate_repairs_match_individual_qps():
    space = ActionSpace(6, 2)
    hard = hard_envelope(space, *space.coupling_template(np.arange(6) % 3))
    inputs = np.random.default_rng(3).uniform(-0.2, 1.4, size=(10, space.dim))
    # In-box, simplex-valid proposals may still exceed the two aggregate caps.
    high = space.join(np.ones(6), np.full((6, 2), 0.5), np.ones(3))
    assert space.proposal_valid(high) and not space.valid(high)
    inputs[0] = high
    inputs[1] = space.join(np.zeros(6), np.tile([1, 0], (6, 1)), np.full(3, 0.8))
    batch = hard.project_many(inputs)
    assert all(hard.contains(a) for a in batch)
    np.testing.assert_allclose(
        batch, [hard.project(a, np.ones(space.dim))[0] for a in inputs], atol=2e-6
    )
    rho, _, omega = space.split(batch[0])
    assert rho.mean() == pytest.approx(0.9)
    assert omega.sum() == pytest.approx(2.7)
    np.testing.assert_allclose(simplex_projection([1.2, 0.7, -0.1]), [0.75, 0.25, 0.0])


def test_anchor_hit_and_run_escapes_vertex_with_fixed_coordinates():
    space = ActionSpace(20, 2)
    anchor = space.neutral()
    lower = np.zeros(space.dim)
    upper = np.ones(space.dim)
    upper[:20] = anchor[:20]
    lower[0] = upper[0]
    lower[20] = upper[20] = anchor[20]
    region = Envelope(space, lower, upper, *space.coupling_template(np.arange(20) % 3))
    x = region.sample(32, np.random.default_rng(8), start=anchor)
    assert x.shape == (32, space.dim)
    assert all(region.contains(a) for a in x)
    assert np.std(x[:, 1]) > 0.001
    np.testing.assert_allclose(x[:, [0, 20, 21]], 0.5)
    np.testing.assert_allclose(x, region.sample(32, np.random.default_rng(8), start=anchor))


def test_infeasible_envelope_raises_projection_error():
    space = ActionSpace(3, 2)
    region = Envelope(
        space, np.zeros(space.dim), np.full(space.dim, 0.1), np.empty((0, space.dim)), np.empty(0)
    )
    with pytest.raises(ProjectionError):
        region.project(space.neutral(), space.weights([1, 1, 1]))
    with pytest.raises(ProjectionError):
        region.sample(32, np.random.default_rng(52), start=space.neutral())
