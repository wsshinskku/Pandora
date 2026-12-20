"""Personalized KPI/risk prediction and sample-weighted model exchange (Sec. IV-B)."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .data import Episode, partition_episodes

_SHARED = ("trunk.", "kpi_head.", "risk_head.")


class ImpactModel(nn.Module):
    """The full state_dict is site-local. Only shared_state crosses the FL boundary."""

    def __init__(self, input_dim, personalize=True):
        super().__init__()
        self.input_dim = input_dim
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU()
        )
        self.kpi_head = nn.Linear(128, 5)
        self.risk_head = nn.Linear(128, 1)
        self.adapter = None
        if personalize:
            self.adapter = nn.Sequential(nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 128))
            # Begin with the same map as the shared-only comparator.
            nn.init.zeros_(self.adapter[-1].weight)
            nn.init.zeros_(self.adapter[-1].bias)

        self.register_buffer("feature_median", torch.zeros(input_dim))
        self.register_buffer("feature_mean", torch.zeros(input_dim))
        self.register_buffer("feature_scale", torch.ones(input_dim))
        self.register_buffer("kpi_mean", torch.zeros(5))
        self.register_buffer("kpi_scale", torch.ones(5))
        self.register_buffer("observation_dim", torch.tensor(0))

    def forward(self, x, *, shared=None):
        """Return standardized KPI values and risk logits from raw observation/actions."""
        net = self if shared is None else shared
        x = torch.where(torch.isnan(x), self.feature_median, x)
        h = net.trunk((x - self.feature_mean) / self.feature_scale)
        if self.adapter is not None:
            h = h + self.adapter(h)
        return net.kpi_head(h), net.risk_head(h).squeeze(-1)

    @torch.no_grad()
    def predict(self, features):
        """Convert standardized regression outputs to their physical units."""
        self.eval()
        values = np.asarray(features, dtype=np.float32)
        if (
            values.ndim != 2
            or values.shape[1] != self.input_dim
            or np.isinf(values).any()
            or np.isnan(values[:, int(self.observation_dim) :]).any()
        ):
            raise ValueError("Invalid model feature matrix")
        kpi, risk = self(torch.as_tensor(values, device=self.feature_mean.device))
        return (kpi * self.kpi_scale + self.kpi_mean).cpu().numpy(), risk.sigmoid().cpu().numpy()

    def shared_state(self):
        return {
            k: v.detach().cpu().clone() for k, v in self.named_parameters() if k.startswith(_SHARED)
        }

    def load_shared(self, state):
        expected = {k for k, _ in self.named_parameters() if k.startswith(_SHARED)}
        if set(state) != expected:
            raise ValueError("Shared-state keys mismatch; adapters and scalers remain local")
        self.load_state_dict(state, strict=False)


@dataclass(frozen=True)
class ModelUpdate:
    """The entire server-side interface: shared tensors and training sample count only."""

    shared: dict[str, torch.Tensor]
    samples: int


def federated_average(updates):
    if not updates or any(u.samples <= 0 for u in updates):
        raise ValueError("FedAvg requires nonempty positive-count updates")
    keys = updates[0].shared.keys()
    if (
        not keys
        or any(u.shared.keys() != keys for u in updates)
        or any(not k.startswith(_SHARED) for k in keys)
    ):
        raise ValueError("Malformed shared model update")
    total = sum(u.samples for u in updates)
    result = {}
    for key in keys:
        tensors = [u.shared[key] for u in updates]
        if any(t.shape != tensors[0].shape or not torch.isfinite(t).all() for t in tensors):
            raise ValueError("Inconsistent or nonfinite shared parameter")
        result[key] = sum(t * (u.samples / total) for t, u in zip(tensors, updates))
    return result


def _scale(matrix):
    # Constant channels (e.g. site-specific slice indicators) carry no fitted variance.
    std = matrix.std(axis=0)
    return np.where(std > 1e-6, std, 1.0)


class LocalLearner:
    def __init__(self, model, config, epsilon, seed):
        self.model, self.config, self.epsilon = model, config, epsilon
        self.generator = torch.Generator().manual_seed(seed)

    def _prepare(self, episodes):
        parts = partition_episodes(episodes)
        if parts["calibration"] or parts["test"] or not parts["train"]:
            raise ValueError("Training accepts training episodes only")
        x = np.concatenate([e.features for e in episodes]).astype(float)
        y = np.concatenate([e.kpis for e in episodes])
        model = self.model
        obs_dim = episodes[0].observations.shape[1]
        if x.shape[1] != model.input_dim or any(
            e.observations.shape[1] != obs_dim for e in episodes
        ):
            raise ValueError("Inconsistent training dimensions")
        if np.isnan(x).all(axis=0).any():
            raise ValueError("Cannot fit a median for an entirely missing training feature")
        median = np.nanmedian(x, axis=0)
        x = np.where(np.isnan(x), median, x)
        model.observation_dim.fill_(obs_dim)
        for dest, value in (
            (model.feature_median, median),
            (model.feature_mean, x.mean(axis=0)),
            (model.feature_scale, _scale(x)),
            (model.kpi_mean, y.mean(axis=0)),
            (model.kpi_scale, _scale(y)),
        ):
            dest.copy_(torch.as_tensor(value))
        device = model.feature_mean.device
        features = torch.as_tensor(x, dtype=torch.float32, device=device)
        raw = torch.as_tensor(y, dtype=torch.float32, device=device)
        targets = (raw - model.kpi_mean) / model.kpi_scale
        # Apply the strict SLA threshold in the original units, before standardization.
        labels = torch.as_tensor(y[:, 3] > self.epsilon, dtype=torch.float32, device=device)
        return features, targets, labels

    def fit(self, episodes):
        """Fit all completed transitions in the supplied training prefix."""
        return fit_pooled_round([self], [episodes])[0]


def fit_pooled_round(learners, prefixes):
    """Centralized control with site adapters, or one site's local step for FedAvg.

    Use one common trunk and heads throughout optimization. Shuffle site-specific
    minibatches together so the step count equals the sum of local step counts.
    """
    if not learners or len(learners) != len(prefixes):
        raise ValueError("One training buffer is required per learner")
    shared = learners[0].model
    config = learners[0].config
    parameters = [
        p for k, p in shared.named_parameters() if k.startswith(_SHARED) and p.requires_grad
    ]
    data = []
    for learner, episodes in zip(learners, prefixes):
        model = learner.model
        if learner.config != config or model.input_dim != shared.input_dim:
            raise ValueError("Pooled learners need matching settings and dimensions")
        data.append(learner._prepare(episodes))
        if model.adapter is not None:
            parameters.extend(model.adapter.parameters())
        model.train()

    optimizer = torch.optim.Adam(parameters, lr=config.learning_rate)
    losses = [[] for _ in learners]
    for _ in range(config.epochs):
        batches = []
        for i, (learner, (x, _, _)) in enumerate(zip(learners, data)):
            order = torch.randperm(len(x), generator=learner.generator)
            batches.extend((i, idx) for idx in order.split(config.batch_size))
        sequence = range(len(batches))
        if len(learners) > 1:
            sequence = torch.randperm(len(batches), generator=learners[0].generator).tolist()
        for b in sequence:
            i, indices = batches[b]
            model = learners[i].model
            features, targets, labels = data[i]
            pred, logits = model(features[indices], shared=shared)
            mse = (pred - targets[indices]).square().sum(dim=1).mean()
            risk = nn.functional.binary_cross_entropy_with_logits(logits, labels[indices])
            loss = mse + config.risk_weight * risk
            if model.adapter is not None:
                reg = sum(p.square().sum() for p in model.adapter.parameters())
                loss = loss + config.adapter_penalty * reg
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 5.0, error_if_nonfinite=True)
            optimizer.step()
            losses[i].append(loss.detach())

    state = shared.shared_state()
    for learner in learners[1:]:
        learner.model.load_shared(state)
    return [
        (ModelUpdate(state, len(features)), torch.stack(history).mean().item())
        for (features, _, _), history in zip(data, losses)
    ]


def adapt_site(source_model, episodes, config, epsilon, seed):
    """Train a new site's private adapter using only that site's training records."""
    parts = partition_episodes(episodes)
    if not parts["train"] or parts["test"] or parts["calibration"]:
        raise ValueError("Adaptation accepts training episodes only")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = ImpactModel(source_model.input_dim, personalize=True)
    model.load_shared(source_model.shared_state())
    for name, param in model.named_parameters():
        if name.startswith(_SHARED):
            param.requires_grad_(False)
    learner = LocalLearner(model, config, epsilon, seed)
    arrays = {
        name: np.concatenate([getattr(e, name) for e in episodes])
        for name in ("observations", "proposals", "projected", "executed", "kpis")
    }
    for start in range(0, len(arrays["kpis"]), config.fl_period):
        end = start + config.fl_period
        learner.fit([Episode(0, "train", **{k: v[:end] for k, v in arrays.items()})])
    return model.eval()
