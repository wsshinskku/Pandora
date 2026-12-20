"""Offline resource-only adaptations of the comparators in Sec. V.

These are reference implementations, without the paper's tuning sweep. The
one-step critic, reward normalization and SafeSlice search below are modeling
choices where the manuscript does not give implementation details. Only
executed training commands carry outcomes. No candidate advances the simulator.
"""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .actions import ActionSpace
from .data import Episode, partition_episodes
from .learning import ImpactModel, LocalLearner, ModelUpdate, federated_average

RESOURCE_METHODS = frozenset({"frl-adapted", "safeslice-adapted"})


class _Actor(nn.Module):
    def __init__(self, observation_dim, users):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(observation_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, users),
            nn.Sigmoid(),
        )

    def forward(self, observations, critic):
        # Keep feature scales local when exchanging actor weights.
        d = observations.shape[-1]
        x = torch.where(torch.isnan(observations), critic.feature_median[:d], observations)
        rho = self.trunk((x - critic.feature_mean[:d]) / critic.feature_scale[:d])
        return rho / (rho.mean(dim=-1, keepdim=True) / 0.9).clamp_min(1)


@dataclass
class _ResourcePolicy:
    space: ActionSpace
    critic: ImpactModel
    actor: _Actor | None
    latency_target_ms: float

    @torch.no_grad()
    def __call__(self, observation, proposal):
        # Only the common hard-domain wrapper may repair steering or priorities.
        u = self.space.users
        action = self.space.normalize(proposal)
        if self.actor is not None:
            x = torch.as_tensor(observation, dtype=torch.float32)
            action[:u] = self.actor(x, self.critic).numpy()
            return self.space.normalize(action)

        # SafeSlice: score the unmodified resource block first, then ±0.10
        # per user and as a block. The original wins ties.
        directions = np.vstack([np.eye(u), np.ones(u)])
        candidates = np.tile(action, (1 + 2 * len(directions), 1))
        candidates[1:, :u] += 0.10 * np.vstack([directions, -directions])
        candidates = self.space.normalize_many(candidates)
        obs = np.tile(observation, (len(candidates), 1))
        kpi, risk = self.critic.predict(np.column_stack([obs, candidates]))
        cost = np.maximum(kpi[:, 1], 0) / self.latency_target_ms + risk
        return candidates[np.argmin(cost)]


def _fit_actor(policy, episode, config, generator):
    """Optimize estimated immediate reward through a frozen site-local critic."""
    actor, critic = policy.actor, policy.critic
    actor.train()
    optimizer = torch.optim.Adam(actor.parameters(), lr=config.learning_rate)
    obs = torch.as_tensor(episode.observations, dtype=torch.float32)
    proposals = torch.as_tensor(policy.space.normalize_many(episode.proposals), dtype=torch.float32)
    u = policy.space.users
    for _ in range(config.epochs):
        order = torch.randperm(len(obs), generator=generator)
        for batch in order.split(config.batch_size):
            x, base = obs[batch], proposals[batch]
            rho = actor(x, critic)
            pred, _ = critic(torch.cat((x, rho, base[:, u:]), dim=1))
            kpi = pred * critic.kpi_scale + critic.kpi_mean
            throughput = kpi[:, 0] / critic.kpi_mean[0].clamp_min(1e-6)
            # RMS departure from the repaired proposal in the unit-range resource block.
            change = torch.linalg.vector_norm(rho - base[:, :u], dim=1) / np.sqrt(u)
            reward = throughput - 2 * kpi[:, 3].clamp(0, 1) - 0.1 * change
            optimizer.zero_grad(set_to_none=True)
            (-reward.mean()).backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
    actor.eval()
    return ModelUpdate(actor.state_dict(), len(obs))


def _training_buffer(episodes):
    parts = partition_episodes(episodes)
    if parts["test"] or not parts["train"]:
        raise ValueError("Expected training data and no test episodes")
    return {
        name: np.concatenate([getattr(e, name) for e in parts["train"]])
        for name in ("observations", "proposals", "projected", "executed", "kpis")
    }


def fit_resource_policies(config, method, datasets, seed):
    """Return frozen per-site policies. FRL exchanges only actors and sample counts."""
    if method not in RESOURCE_METHODS or not datasets:
        raise ValueError("Expected a resource method and nonempty site datasets")
    buffers = [_training_buffer(episodes) for episodes in datasets]
    sim = config.simulation
    space = ActionSpace(sim.users, sim.cells)
    obs_dim = buffers[0]["observations"].shape[1]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        critic = ImpactModel(obs_dim + space.dim)
        actor = _Actor(obs_dim, sim.users) if method == "frl-adapted" else None
    policies = [
        _ResourcePolicy(space, deepcopy(critic), deepcopy(actor), sim.max_delay_ms[1])
        for _ in buffers
    ]
    learners = [
        LocalLearner(p.critic, config.learning, config.envelope.epsilon, seed + i)
        for i, p in enumerate(policies)
    ]
    period = config.learning.fl_period
    horizon = max(len(b["kpis"]) for b in buffers)
    for start in range(0, horizon, period):
        updates = []
        for policy, learner, data in zip(policies, learners, buffers):
            prefix = Episode(0, "train", **{k: v[: start + period] for k, v in data.items()})
            policy.critic.requires_grad_(True)
            learner.fit([prefix])
            policy.critic.eval().requires_grad_(False)
            if actor is not None:
                updates.append(_fit_actor(policy, prefix, config.learning, learner.generator))
        if updates:
            shared = federated_average(updates)
            for policy in policies:
                policy.actor.load_state_dict(shared)
    return policies
