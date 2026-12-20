import numpy as np
import pytest
import torch

from pandora.actions import ActionSpace
from pandora.calibration import RiskCalibrator
from pandora.config import ContractConfig, LearningConfig
from pandora.data import Episode, partition_episodes
from pandora.learning import (
    ImpactModel,
    LocalLearner,
    ModelUpdate,
    adapt_site,
    federated_average,
    fit_pooled_round,
)

SPACE = ActionSpace(3, 2)
DIM = SPACE.dim + 2


def episode(split="calibration", count=12):
    x = np.column_stack([np.arange(count, dtype=float), np.zeros(count)])
    actions = np.tile(SPACE.neutral(), (count, 1))
    y = np.zeros((count, 5))
    y[-3:, 3] = 1
    y[:, 0] = 10 * x[:, 0]
    return Episode(0, split, x, actions, actions.copy(), actions.copy(), y)


def trained_model(data=None):
    torch.set_num_threads(1)
    model = ImpactModel(DIM)
    learner = LocalLearner(model, LearningConfig(epochs=1), 0.1, 3)
    learner.fit([data if data is not None else episode("train")])
    return model


def test_model_size_and_shared_only():
    torch.manual_seed(3)
    model = ImpactModel(328)
    torch.manual_seed(3)
    shared = ImpactModel(328, personalize=False)
    assert sum(v.numel() for v in model.shared_state().values()) == 117894
    assert sum(p.numel() for p in model.adapter.parameters()) == 8352
    assert shared.adapter is None
    assert sum(p.numel() for p in shared.parameters()) == 117894
    for name, value in shared.shared_state().items():
        assert torch.equal(value, model.shared_state()[name])


def test_calibration_quantile_and_leave_one_out():
    model = trained_model()
    with torch.no_grad():
        model.risk_head.weight.zero_()
        model.risk_head.bias.fill_(np.log(0.2 / 0.8))
    data = episode()
    data.observations[:, 0] *= 7
    config = ContractConfig()
    cal = RiskCalibrator(config).fit(model, data, SPACE)
    # Each nearest other row differs by 7 in the first of two observation coordinates.
    assert cal.threshold == pytest.approx(7 / np.std(np.arange(12)) / np.sqrt(2))
    assert cal.margin == pytest.approx(0.8)
    assert cal.supported(data.features).all()
    far = data.features.copy()
    far[:, 0] += 1000
    assert not cal.supported(far).any()
    np.testing.assert_allclose(cal.upper_risk([0.5]), [1.0])
    without = RiskCalibrator(config, enabled=False).fit(model, data)
    assert without.margin == 0 and without.model_id == cal.model_id
    assert without.calibration_id != cal.calibration_id
    with pytest.raises(ValueError):
        cal.fit(model, episode("test"))


def test_block_normalized_support_and_duplicate_rows():
    model = trained_model()
    data = episode()
    data.observations[:] = 0
    cal = RiskCalibrator(ContractConfig()).fit(model, data, SPACE)
    assert cal.threshold == 0
    examples = data.features[:3].copy()
    for i, block in enumerate(SPACE.blocks):
        examples[i, 2:][block] += 0.1
    np.testing.assert_allclose(cal.distance(examples), 0.1 / np.sqrt(3))
    with pytest.raises(ValueError):
        cal.fit(model, data, ActionSpace(2, 2))


def test_training_medians_scaling_and_checkpoint():
    data = episode("train")
    data.observations[0, 0] = np.nan
    model = trained_model(data)
    assert model.feature_median[0] == pytest.approx(6)
    assert model.feature_mean[0] == pytest.approx(6)
    assert model.kpi_mean[0] == pytest.approx(55)
    assert model.kpi_scale[0] == pytest.approx(np.std(data.kpis[:, 0]))
    with torch.no_grad():
        model.kpi_head.weight.zero_()
        model.kpi_head.bias.fill_(1)
    reloaded = ImpactModel(DIM)
    reloaded.load_state_dict(model.state_dict())
    test = episode("test").features[:2]
    test[:, 0] = [np.nan, 6]
    kpis, p = reloaded.predict(test)
    np.testing.assert_array_equal(kpis[0], kpis[1])
    np.testing.assert_allclose(kpis[0], model.kpi_mean.numpy() + model.kpi_scale.numpy())
    assert p[0] == pytest.approx(p[1])
    cal = RiskCalibrator(ContractConfig()).fit(reloaded, episode(), SPACE)
    np.testing.assert_allclose(cal.distance(test), 0)
    test[0, -1] = np.nan
    with pytest.raises(ValueError):
        reloaded.predict(test)
    with pytest.raises(ValueError):
        cal.distance(test)
    data.observations[:, 1] = np.nan
    with pytest.raises(ValueError, match="missing"):
        trained_model(data)


def test_fedavg_sample_weighting_and_private_adapter():
    a, b = ImpactModel(4), ImpactModel(4)
    with torch.no_grad():
        a.adapter[-1].bias.fill_(7)
        b.adapter[-1].bias.fill_(9)
        a.feature_mean.fill_(10)
        b.feature_mean.fill_(20)
    first, second = a.shared_state(), b.shared_state()
    for key in first:
        first[key].fill_(2)
        second[key].fill_(6)
    average = federated_average([ModelUpdate(first, 1), ModelUpdate(second, 3)])
    assert all(torch.allclose(value, torch.full_like(value, 5)) for value in average.values())
    a.load_shared(average)
    assert torch.all(a.adapter[-1].bias == 7)
    assert torch.all(a.feature_mean == 10)
    assert not any("adapter" in name or "scale" in name or "mean" in name for name in average)
    with pytest.raises(ValueError):
        federated_average([ModelUpdate(first, 0)])
    with pytest.raises(ValueError):
        federated_average([ModelUpdate(a.state_dict(), 3)])
    with pytest.raises(ValueError):
        a.load_shared(a.state_dict())


def test_training_refuses_calibration_and_test_data():
    learner = LocalLearner(ImpactModel(DIM), LearningConfig(), 0.1, 3)
    for split in ("calibration", "test"):
        with pytest.raises(ValueError):
            learner.fit([episode(split)])
    with pytest.raises(ValueError):
        partition_episodes([episode("train"), episode("test")])


def test_training_changes_model_using_executed_action_and_no_personalization():
    torch.set_num_threads(1)
    model = ImpactModel(DIM, personalize=False)
    learner = LocalLearner(model, LearningConfig(epochs=1), 0.1, 3)
    data = episode("train")
    data.proposals[:] = 99
    before = model.kpi_head.weight.detach().clone()
    update, loss = learner.fit([data])
    assert update.samples == 12 and np.isfinite(loss)
    assert not torch.equal(before, model.kpi_head.weight)
    assert model.adapter is None
    np.testing.assert_array_equal(data.features[:, 2:], data.executed)
    np.testing.assert_allclose(model.feature_mean[2:], data.executed.mean(axis=0))


def test_pooled_updates_shared_model_and_private_scales():
    cfg = LearningConfig(epochs=1, batch_size=4)
    learners = [LocalLearner(ImpactModel(DIM), cfg, 0.1, site) for site in range(2)]
    a, b = episode("train"), episode("train", count=9)
    b.observations[:, 0] += 100
    outcomes = fit_pooled_round(learners, [[a], [b]])
    assert [u.samples for u, _ in outcomes] == [12, 9]
    assert all(np.isfinite(loss) for _, loss in outcomes)
    left, right = [learner.model for learner in learners]
    for key, value in left.shared_state().items():
        assert torch.equal(value, right.shared_state()[key])
    assert left.feature_mean[0] != right.feature_mean[0]
    assert not torch.equal(left.adapter[-1].weight, right.adapter[-1].weight)


def test_adaptation_freezes_shared_parameters_and_refits_local_scaling():
    base = trained_model()
    target = episode("train")
    target.observations[:, 0] += 1000
    cfg = LearningConfig(epochs=1, fl_period=6)
    adapted = adapt_site(base, [target], cfg, 0.1, seed=77)
    for key, value in base.shared_state().items():
        assert torch.equal(value, adapted.shared_state()[key])
        assert not adapted.get_parameter(key).requires_grad
    assert adapted.feature_mean[0] == base.feature_mean[0] + 1000
    assert torch.count_nonzero(adapted.adapter[-1].weight) > 0
    with pytest.raises(ValueError):
        adapt_site(base, [episode("test")], cfg, 0.1, seed=77)


def test_episode_save_roundtrip(tmp_path):
    data = episode()
    data.observations[0, 0] = np.nan
    data.save(tmp_path / "calibration.npz")
    restored = Episode.load(tmp_path / "calibration.npz")
    np.testing.assert_array_equal(data.features, restored.features)
    assert restored.split == "calibration"
