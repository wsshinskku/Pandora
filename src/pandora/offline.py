"""Train the same federated model from externally collected site-local NPZ episodes."""

from pathlib import Path

import numpy as np
import torch

from .actions import ActionSpace
from .data import Episode, partition_episodes
from .experiment import train_models, write_json
from .integration import save_checkpoint
from .simulator import observation_dim


def _load_site(directory, simulation, space):
    """Load only the configured training and calibration episodes, in temporal order."""
    episodes = []
    start = (2 + space.cells) * space.users
    stop = start + space.slices * space.users
    # Null observations are permitted. Each UE's finite slice indicators must
    # remain compatible with a single fixed one-hot assignment at this site.
    possible = np.ones((space.users, space.slices), dtype=bool)
    for split, count in (("train", simulation.train_episodes), ("calibration", 1)):
        paths = sorted(directory.glob(f"{split}-*.npz"))
        if len(paths) != count:
            raise ValueError(f"{directory}: expected {count} {split} episodes")
        for path in paths:
            episode = Episode.load(path)
            if episode.split != split:
                raise ValueError(f"{path}: filename prefix does not match episode split")
            if episode.observations.shape != (simulation.slots, observation_dim(space)):
                raise ValueError(f"{path}: incorrect slot count or observation dimension")
            if episode.executed.shape[1] != space.dim:
                raise ValueError(f"{path}: action dimension does not match configuration")
            indicators = episode.observations[:, start:stop].reshape(
                -1, space.users, 1, space.slices
            )
            matches = np.isnan(indicators) | (indicators == np.eye(space.slices))
            possible &= matches.all(axis=(0, 3))
            if not possible.any(axis=1).all():
                raise ValueError(f"{path}: invalid or inconsistent UE slice indicators")
            if not all(space.proposal_valid(action) for action in episode.proposals):
                raise ValueError(f"{path}: invalid proposal")
            for name in ("projected", "executed"):
                if not all(space.valid(a) for a in getattr(episode, name)):
                    raise ValueError(f"{path}: invalid {name} action")
            if np.any(episode.kpis < 0) or np.any(episode.kpis[:, 2:] > 1):
                raise ValueError(f"{path}: KPIs must use Mbps, ms and ratios in [0,1]")
            episodes.append(episode)
    parts = partition_episodes(episodes)
    return sorted(parts["train"], key=lambda e: e.episode_id) + parts["calibration"]


def train_from_directory(config, data_directory, output, seed):
    config.validate()
    if type(seed) is not int or seed < 0:
        raise ValueError("Training seed must be a nonnegative integer")
    root, output = Path(data_directory), Path(output)
    space = ActionSpace(config.simulation.users, config.simulation.cells)
    datasets = [
        _load_site(root / f"site-{site}", config.simulation, space)
        for site in range(config.simulation.sites)
    ]
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Training output directory must be empty")
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    models, calibrators, logs = train_models(config, datasets, seed)
    write_json(output / "config.json", config.to_dict())
    write_json(output / "training.json", logs)
    for site, (model, calibrator) in enumerate(zip(models, calibrators)):
        local = output / f"site-{site}"
        local.mkdir()
        calibration_path = local / "calibration.npz"
        datasets[site][-1].save(calibration_path)
        save_checkpoint(
            local / "pandora.pt",
            model,
            config,
            site,
            calibration_path,
            dispatch_seed=seed * 1000 + site + 17,
        )
        write_json(
            local / "calibration.json",
            {
                "model_id": calibrator.model_id,
                "calibration_id": calibrator.calibration_id,
                "margin": calibrator.margin,
                "support_threshold": calibrator.threshold,
            },
        )
    return output
