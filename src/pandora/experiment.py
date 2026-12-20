"""Paired closed-loop evaluation with separate behavior, calibration and test episodes."""

import copy
import csv
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .actions import ActionSpace
from .baselines import BASELINES, BaselineController
from .calibration import RiskCalibrator
from .contracts import fallback_envelope
from .data import Episode, partition_episodes
from .integration import build_site_controller, save_checkpoint
from .learning import ImpactModel, LocalLearner, federated_average, fit_pooled_round
from .metrics import (
    block_changes,
    dispatch_diagnostics,
    prediction_metrics,
    repetition_metrics,
    summarize_repetitions,
)
from .resource_policies import RESOURCE_METHODS, fit_resource_policies
from .simulator import AnalyticalRAN
from .xapps import ReferenceXApps

GATED = (
    "pandora",
    "go-hp",
    "per-slot-repair",
    "risk-targeted",
    "random-selection",
    "pandora-no-personalization",
    "pandora-no-fl",
    "pandora-pooled",
    "pandora-no-calibration",
    "pandora-no-margin",
    "pandora-box-only",
    "pandora-no-cell",
    "pandora-no-slice",
    "pandora-no-slice-cell",
    "pandora-static",
    "pandora-fallback",
)
METHODS = (*sorted(BASELINES), *sorted(RESOURCE_METHODS), *GATED)
KPI_FIELDS = ("throughput_mbps", "delay_ms", "loss_ratio", "violation_ratio", "fairness")


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def collect_episode(config, seed, site, episode_id, split):
    """The same behavior mixture is used on disjoint episodes for every learning scope."""
    sim = copy.deepcopy(config.simulation)
    if split != "test":
        # Load and mobility sweeps change only the held-out environment.
        sim.load, sim.speed_kmh = 1.0, 3.0
    env = AnalyticalRAN(sim, seed, site, episode_id)
    space = env.space
    apps = ReferenceXApps(space, sim)
    rng = np.random.default_rng(np.random.SeedSequence([seed, site, episode_id, 923]))
    observations, proposals, applied, kpis = [], [], [], []
    action = space.neutral()
    for _ in range(sim.slots):
        telemetry = env.observe()
        proposal = apps.propose(telemetry)
        p = rng.random()
        if p < 0.6:
            action = space.normalize(proposal)
        elif p < 0.8:
            action = space.neutral()
        else:
            direction = space.tangent(rng.normal(size=space.dim))
            action = space.normalize(
                action + 0.1 * direction / max(np.linalg.norm(direction), 1e-12)
            )
        observations.append(telemetry.vector(sim.buffer_mbit))
        proposals.append(proposal)
        applied.append(action)
        kpis.append(env.step(action))
    return Episode(
        episode_id,
        split,
        np.array(observations),
        np.array(proposals),
        np.array(applied),
        np.array(applied),
        np.array(kpis),
    )


def train_models(config, datasets, seed):
    """Synchronous in-process FL; the aggregator receives ModelUpdate objects only."""
    torch.manual_seed(seed)
    input_dim = datasets[0][0].features.shape[1]
    template = ImpactModel(input_dim, config.learning.personalize)
    models = [copy.deepcopy(template) for _ in datasets]
    learners = [
        LocalLearner(m, config.learning, config.contract.epsilon, seed + i)
        for i, m in enumerate(models)
    ]
    train, calibration = [], []
    for site_data in datasets:
        parts = partition_episodes(site_data)
        if parts["test"] or len(parts["calibration"]) != 1 or not parts["train"]:
            raise ValueError(
                "Training expects train episodes and exactly one local calibration episode"
            )
        arrays = {
            name: np.concatenate([getattr(e, name) for e in parts["train"]])
            for name in ("observations", "proposals", "projected", "executed", "kpis")
        }
        train.append(arrays)
        calibration.append(parts["calibration"][0])
    lengths = [len(a["kpis"]) for a in train]
    if len(set(lengths)) != 1:
        raise ValueError("This synchronous runner requires equal training horizons at all sites")
    space = ActionSpace(config.simulation.users, config.simulation.cells)
    logs = []
    calibrators = []
    for round_id, start in enumerate(range(0, lengths[0], config.learning.fl_period)):
        end = start + config.learning.fl_period
        prefixes = [
            [Episode(round_id, "train", **{name: x[:end] for name, x in arrays.items()})]
            for arrays in train
        ]
        if config.learning.pooled:
            results = fit_pooled_round(learners, prefixes)
        else:
            results = [learner.fit(prefix) for learner, prefix in zip(learners, prefixes)]
        updates, losses = zip(*results)
        if config.learning.federate:
            shared = federated_average(updates)
            for model in models:
                model.load_shared(shared)
        calibrators = [
            RiskCalibrator(config.contract, config.learning.calibrate).fit(m, c, space=space)
            for m, c in zip(models, calibration)
        ]
        logs.append(
            {
                "round": round_id + 1,
                "fit_seed": seed,
                "support_thresholds": [c.threshold for c in calibrators],
                "samples": [u.samples for u in updates],
                "loss": list(losses),
                "margins": [c.margin for c in calibrators],
                "upload_bytes": [
                    sum(t.numel() * t.element_size() for t in u.shared.values())
                    if config.learning.federate
                    else 0
                    for u in updates
                ],
            }
        )
    return [m.eval() for m in models], calibrators, logs


def method_config(config, method):
    c = copy.deepcopy(config)
    changes = {
        "pandora-no-personalization": "personalize",
        "pandora-no-fl": "federate",
        "pandora-no-calibration": "calibrate",
        "pandora-no-margin": "calibrate",
        "pandora-box-only": "coupling",
    }
    if method in changes:
        setattr(c.learning, changes[method], False)
    if method == "pandora-no-fl":
        c.learning.pooled = False
    if method == "pandora-pooled":
        c.learning.pooled, c.learning.federate = True, False
    return c


def _ungated(action, proposal, space, config, method, start):
    weights = space.weights(config.weights)
    delta = action - proposal
    distance = float(np.sqrt(np.dot(weights, delta**2)))
    changed = bool(np.max(np.abs(delta)) > config.solver_tolerance)
    return dict(
        intervention=changed,
        fallback=False,
        projection_distance=distance,
        normalized_distance=float(distance / np.sqrt(weights.sum())),
        supported=None,
        adjusted_risk=None,
        reason=method,
        path="corrected" if changed else "unchanged",
        refresh_ms=0.0,
        dispatch_ms=(perf_counter() - start) * 1e3,
        deadline_missed=None,
    )


def evaluate_site(
    config,
    method,
    seed,
    site,
    calibration,
    model=None,
    calibrator=None,
    *,
    repetition=0,
    dispatch_seed=None,
    resource_policy=None,
):
    sim, c = config.simulation, config.envelope
    episode_id = sim.train_episodes + 1
    env = AnalyticalRAN(sim, seed, site, episode_id)
    apps = ReferenceXApps(env.space, sim)
    if method in GATED:
        controller = build_site_controller(
            config,
            model,
            calibrator,
            calibration,
            env.space,
            env.slices,
            method,
            seed * 1000 + site + 17 if dispatch_seed is None else dispatch_seed,
        )
    elif method in BASELINES:
        fallback = fallback_envelope(env.space, *env.space.coupling_template(env.slices))
        controller = BaselineController(
            method, env.space, c, fallback, simulation=sim, calibration=calibration
        )
    elif resource_policy is None:
        raise ValueError("Missing fitted resource policy")
    obs, proposals, projections, actions, outcomes, rows, syntheses = [], [], [], [], [], [], []
    for slot in range(sim.slots):
        telemetry = env.observe()
        observation = telemetry.vector(sim.buffer_mbit)
        proposal = apps.propose(telemetry)
        if method in GATED:
            d = controller.decide(observation, proposal, slot)
            action, projected = d.action, d.projected
            info = dict(
                intervention=d.intervention,
                fallback=d.fallback,
                projection_distance=d.distance,
                normalized_distance=d.normalized_distance,
                supported=d.supported,
                adjusted_risk=d.adjusted_risk,
                reason=d.reason,
                path=d.path,
                refresh_ms=d.refresh_ms,
                dispatch_ms=d.dispatch_ms,
                deadline_missed=d.deadline_missed,
            )
            if d.synthesis is not None:
                syntheses.append({"slot": slot, "scored": slot >= sim.warmup, **d.synthesis})
        else:
            start = perf_counter()
            action = (
                resource_policy(observation, proposal)
                if resource_policy is not None
                else controller.decide(proposal, slot, telemetry)
            )
            projected = action
            info = _ungated(action, proposal, env.space, c, method, start)
        y = env.step(action)
        if method in BASELINES:
            controller.feedback(action, y)
        obs.append(observation)
        proposals.append(proposal)
        projections.append(projected)
        actions.append(action)
        outcomes.append(y)
        if slot >= sim.warmup:
            rows.append(
                {
                    "repetition": repetition,
                    "seed": seed,
                    "site": site,
                    "slot": slot,
                    "method": method,
                    **dict(zip(KPI_FIELDS, y)),
                    "violation_ratio_excl_structural": float(
                        np.mean(env.violations & ~env.structural)
                    ),
                    **info,
                    **block_changes(env.space, proposal, projected, action, c.solver_tolerance),
                }
            )
    episode = Episode(
        episode_id,
        "test",
        np.array(obs),
        np.array(proposals),
        np.array(projections),
        np.array(actions),
        np.array(outcomes),
    )
    return episode, rows, env.offline_loss(), syntheses


def _collect(config, seed, folder, predict):
    sim = config.simulation
    datasets, heldout = [], []
    for site in range(sim.sites):
        local = folder / f"site-{site}"
        episodes = []
        for i in range(sim.train_episodes + 1):
            split = "train" if i < sim.train_episodes else "calibration"
            episode = collect_episode(config, seed, site, i, split)
            episode.save(local / f"{split}-{i}.npz")
            episodes.append(episode)
        datasets.append(episodes)
        if predict:
            prediction = collect_episode(config, seed, site, sim.train_episodes + 2, "test")
            prediction.save(local / "prediction.npz")
            heldout.append(prediction)
    return datasets, heldout


def _predict(model, episode, warmup):
    pred, risk = model.predict(episode.features[warmup:])
    scale = model.kpi_scale.detach().cpu().numpy()
    return episode.kpis[warmup:], pred, risk, np.broadcast_to(scale, pred.shape)


def _prediction_report(records, epsilon):
    result = {}
    for site, chunks in records.items():
        y, pred, risk, scale = (np.concatenate(parts) for parts in zip(*chunks))
        result[site] = {
            "records": len(y),
            **prediction_metrics(y, pred, risk, epsilon, kpi_scale=scale),
        }
    return result


def _screening_report(events):
    """Separate candidate support from survival and from final verification."""
    total = sum(e["candidates"] for e in events)
    supported = sum(e["supported"] for e in events)
    passed = sum(e["safe"] for e in events)
    failed = [e for e in events if e["verification_failures"] > 0]
    return {
        "calls": len(events),
        "candidates": total,
        "supported": supported,
        "safe": passed,
        "candidate_support_coverage": supported / total if total else None,
        "survival_ratio": passed / total if total else None,
        "initial_verification_failures": len(failed),
        "recovered_after_shrink": sum(not e["fallback"] for e in failed),
        "fallback_calls": sum(e["fallback"] for e in events),
    }


def _run_repetition(config, root, rep, methods, writer, stream, progress):
    # Keep the exogenous seeds and the behavior records fixed across repetitions.
    rows = {m: [] for m in methods}
    predictions = {m: {} for m in methods if m in GATED}
    events = {method: [] for method in predictions}
    packets = {
        method: {size: {"sent": 0, "undelivered": 0} for size in ("256", "1200")}
        for method in methods
    }
    sim = config.simulation
    for seed in config.seeds:
        fit_seed = (
            seed if rep == 0 else int(np.random.SeedSequence([seed, rep]).generate_state(1)[0])
        )
        folder = root / f"seed-{seed}"
        progress(f"rep={rep} seed={seed} collecting disjoint episodes")
        datasets, heldout = _collect(config, seed, folder, bool(predictions))
        cache = {}
        for method in methods:
            progress(f"rep={rep} seed={seed} method={method}")
            current = method_config(config, method)
            models, calibrators, policies = None, None, None
            if method in GATED:
                learning = current.learning
                key = (learning.personalize, learning.federate, learning.pooled, learning.calibrate)
                if key not in cache:
                    cache[key] = train_models(current, datasets, fit_seed)
                models, calibrators, logs = cache[key]
                write_json(root / f"training-{seed}-{method}.json", logs)
            elif method in RESOURCE_METHODS:
                policies = fit_resource_policies(current, method, datasets, fit_seed)
            for site, episodes in enumerate(datasets):
                local = folder / f"site-{site}"
                dispatch_seed = fit_seed * 1000 + site + 17
                model = models[site] if models else None
                calibrator = calibrators[site] if calibrators else None
                if model is not None:
                    save_checkpoint(
                        local / f"{method}.pt",
                        model,
                        current,
                        site,
                        local / f"calibration-{sim.train_episodes}.npz",
                        method,
                        dispatch_seed,
                    )
                    predictions[method].setdefault(site, []).append(
                        _predict(model, heldout[site], sim.warmup)
                    )
                episode, scored, loss, syntheses = evaluate_site(
                    current,
                    method,
                    seed,
                    site,
                    episodes[-1],
                    model,
                    calibrator,
                    repetition=rep,
                    dispatch_seed=dispatch_seed,
                    resource_policy=policies[site] if policies else None,
                )
                episode.save(local / f"test-{method}.npz")
                write_json(local / f"loss-{method}.json", loss)
                for size, counts in loss.items():
                    for name, count in counts.items():
                        packets[method][size][name] += count
                if model is not None:
                    events[method].extend(e for e in syntheses if e["scored"])
                    write_json(local / f"envelopes-{method}.json", syntheses)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(scored[0]))
                    writer.writeheader()
                writer.writerows(scored)
                rows[method].extend(scored)
    metrics, diagnostics = {}, {}
    for method, scored in rows.items():
        c = config.envelope
        metrics[method] = repetition_metrics(scored, c.epsilon)
        diagnostics[method] = dispatch_diagnostics(scored, c.epsilon, c.kappa)
        diagnostics[method]["offline_packets"] = packets[method]
        sent = sum(item["sent"] for item in packets[method].values())
        if sent:
            missed = sum(item["undelivered"] for item in packets[method].values())
            metrics[method]["offline_loss_ratio"] = missed / sent
        diagnostics[method]["sites"] = {
            site: repetition_metrics([r for r in scored if r["site"] == site], c.epsilon)
            for site in range(sim.sites)
        }
        if method in predictions:
            diagnostics[method]["screening"] = _screening_report(events[method])
            diagnostics[method]["prediction"] = _prediction_report(predictions[method], c.epsilon)
    write_json(root / "diagnostics.json", diagnostics)
    return writer, metrics


def run_experiment(config, output, methods=("independent", "go-hp", "pandora"), progress=print):
    config.validate()
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError(f"Choose unique methods from {METHODS}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Output directory must be empty to prevent mixing experiments: {output}")
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    write_json(output / "config.json", config.to_dict())
    source_hash = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        source_hash.update(path.name.encode())
        source_hash.update(path.read_bytes())
    manifest = {
        "backend": AnalyticalRAN.backend_name,
        "paper_results_reproduced": False,
        "methods": list(methods),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "source_sha256": source_hash.hexdigest(),
        "versions": {
            k: importlib.metadata.version(k)
            for k in ("numpy", "scipy", "osqp", "torch", "PyYAML", "matplotlib")
        },
        "test_updates": False,
        "status": "running",
    }
    write_json(output / "manifest.json", manifest)
    repetitions = {method: {} for method in methods}
    with (output / "telemetry.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for rep in range(config.repetitions):
            root = output if config.repetitions == 1 else output / f"rep-{rep}"
            writer, results = _run_repetition(config, root, rep, methods, writer, stream, progress)
            for method, metrics in results.items():
                repetitions[method][rep] = metrics
            stream.flush()
    summary, differences = summarize_repetitions(
        repetitions, np.random.default_rng(741), config.bootstrap_samples
    )
    write_json(
        output / "metrics.json",
        {
            "backend": AnalyticalRAN.backend_name,
            "summary": summary,
            "paired_difference_from_pandora": differences,
            "repetition_metrics": repetitions,
        },
    )
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "metric", "mean", "ci95_low", "ci95_high", "repetitions"])
        for method, metrics in summary.items():
            for key, result in metrics.items():
                ci = result["ci95"] or ["", ""]
                writer.writerow([method, key, result["mean"], *ci, result["repetitions"]])
    manifest["status"] = "complete"
    write_json(output / "manifest.json", manifest)
    return summary
