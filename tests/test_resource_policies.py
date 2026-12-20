import numpy as np
import pytest
import torch

import pandora.resource_policies as resources
from pandora.actions import ActionSpace
from pandora.config import Config, LearningConfig, SimulationConfig
from pandora.data import Episode
from pandora.learning import federated_average

SPACE = ActionSpace(3, 2)
CONFIG = Config(
    simulation=SimulationConfig(sites=2, users=3, cells=2),
    learning=LearningConfig(epochs=1, fl_period=4, batch_size=4),
)


def datasets():
    rng = np.random.default_rng(51)

    def episode(n, split, idx):
        obs = rng.standard_normal((n, 4))
        proposal = SPACE.sample(rng, n)
        action = SPACE.sample(rng, n)
        kpi = rng.random((n, 5))
        kpi[:, :2] *= 20
        return Episode(idx, split, obs, proposal, action, action, kpi)

    return [[episode(n, "train", 0), episode(2, "calibration", 1)] for n in (5, 7)]


@pytest.mark.parametrize("method", sorted(resources.RESOURCE_METHODS))
def test_deterministic_resource_only_dispatch_and_training_isolation(method):
    torch.set_num_threads(1)
    data = datasets()
    fit = resources.fit_resource_policies
    policies = fit(CONFIG, method, data, seed=4)
    assert len(policies) == 2
    for _, calibration in data:
        calibration.kpis[:] = 1000
        calibration.observations[:] = 1000
    repeated = fit(CONFIG, method, data, seed=4)
    proposal = SPACE.neutral()
    proposal[:3] = 1
    proposal[-3:] = [0.3, 0.1, 0.8]
    x = np.array([1.0, np.nan, 0.5, 0.1])
    for site, policy in enumerate(policies):
        command = policy(x, proposal)
        assert SPACE.valid(command)
        np.testing.assert_array_equal(command[3:], proposal[3:])
        np.testing.assert_array_equal(command, repeated[site](x, proposal))
        np.testing.assert_allclose(policy.critic.kpi_mean, data[site][0].kpis.mean(axis=0))
    data[1][-1].split = "test"
    with pytest.raises(ValueError, match="test"):
        fit(CONFIG, method, data, seed=4)


def test_frl_exchanges_only_weighted_actors_on_cumulative_prefixes(monkeypatch):
    rounds = []

    def aggregate(updates):
        rounds.append([u.samples for u in updates])
        assert all(list(u.shared) == list(updates[0].shared) for u in updates)
        assert len(updates[0].shared) == 6  # three Linear layers, weights + biases
        return federated_average(updates)

    monkeypatch.setattr(resources, "federated_average", aggregate)
    left, right = resources.fit_resource_policies(CONFIG, "frl-adapted", datasets(), 17)
    assert rounds == [[4, 4], [5, 7]]
    assert [
        layer.out_features for layer in left.actor.trunk if isinstance(layer, torch.nn.Linear)
    ] == [256, 128, SPACE.users]
    for a, b in zip(left.actor.parameters(), right.actor.parameters()):
        assert torch.equal(a, b)
    assert not torch.equal(left.critic.feature_mean, right.critic.feature_mean)


def test_safeslice_cost_considers_both_delay_and_exceedance(monkeypatch):
    policy, _ = resources.fit_resource_policies(CONFIG, "safeslice-adapted", datasets(), 6)
    assert policy.actor is None

    def predict(features):
        actions = features[:, -SPACE.dim :]
        assert all(SPACE.valid(a) for a in actions)
        kpi = np.zeros((len(actions), 5))
        kpi[:, 1] = 20 * actions[:, :2].mean(axis=1)
        risk = (actions[:, 1] < 0.5).astype(float)
        return kpi, risk

    monkeypatch.setattr(policy.critic, "predict", predict)
    command = policy(np.zeros(4), SPACE.neutral())
    np.testing.assert_allclose(command[:3], [0.4, 0.5, 0.5])
