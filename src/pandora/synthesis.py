"""Algorithm 1: directed sampling and verified, anchor-preserving operating envelopes."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist

from .contracts import Envelope, ProjectionError, base_contract, hard_envelope


@dataclass
class SynthesisDiagnostics:
    candidates: int = 0
    supported: int = 0
    safe: int = 0
    verification_failures: int = 0
    shrinks: int = 0
    fallback: bool = False
    reason: str = "accepted"
    model_id: str | None = None
    calibration_id: str | None = None
    preparation_ms: float = 0.0
    inference_ms: float = 0.0
    filtering_ms: float = 0.0
    fitting_ms: float = 0.0
    verification_ms: float = 0.0


def candidate_actions(
    space, proposal, recent, rng, perturbation_std=0.05, *, hard=None, count=128, tol=1e-6
):
    """Return distinct, capped actions in anchor, coupling, then block order.

    The legacy fifth argument now sets the smallest radius. At episode start, fill
    vacant history seats using local perturbations of the available anchors.
    """
    if count < 8 or count % 8 or not np.isfinite(perturbation_std) or perturbation_std <= 0:
        raise ValueError("Use a positive radius and a candidate count divisible by eight")
    hard = base_contract(space) if hard is None else hard
    radii = perturbation_std * np.array([1.0, 2.0, 4.0])
    n_anchor = count // 4
    actions = np.empty((count, space.dim))
    used = 0

    def add(batch, target):
        # Compare after repair. Greedy acceptance preserves the current proposal
        # even when it coincides with a neutral or historical command.
        nonlocal used
        batch = hard.project_many(np.asarray(batch), tol=tol)
        close = cdist(batch, np.vstack((actions[:used], batch)), metric="chebyshev") <= tol
        blocked = close[:, :used].any(axis=1)
        within = close[:, used:]
        for i, action in enumerate(batch):
            if not blocked[i]:
                actions[used] = action
                used += 1
                if used == target:
                    return
                blocked |= within[i]

    history = list(recent)[-(n_anchor - 2) :] if n_anchor > 2 else []
    add([proposal, space.neutral(), *reversed(history)], n_anchor)
    tangent_rows = space.tangent(hard.H) if len(hard.H) else hard.H
    norms = np.linalg.norm(tangent_rows, axis=1)
    directions = tangent_rows[norms > 1e-12] / norms[norms > 1e-12, None]
    # For a single cell, the steering block has zero tangent dimension.
    blocks = [b for i, b in enumerate(space.blocks) if i != 1 or space.cells > 1]
    for group, target in (("anchor", n_anchor), ("coupling", 5 * count // 8), ("block", count)):
        for _ in range(12):
            missing = target - used
            if not missing:
                break
            paired = group == "coupling" and len(directions) > 0
            n = (missing + 1) // 2 if paired else missing
            centers = actions[rng.integers(min(used, n_anchor), size=n)]
            radius = rng.choice(radii, size=(n, 1))
            if paired:
                rows = np.resize(rng.permutation(len(directions)), n)
                step = radius * directions[rows]
                batch = np.vstack((centers + step, centers - step))
            else:
                delta = rng.normal(size=(n, space.dim))
                if group == "block":
                    masked = np.zeros_like(delta)
                    for i, block in enumerate(blocks):
                        masked[i :: len(blocks), block] = delta[i :: len(blocks), block]
                    delta = masked
                delta = space.tangent(delta)
                batch = centers + radius * delta / np.maximum(
                    np.linalg.norm(delta, axis=1, keepdims=True), 1e-12
                )
            add(batch, target)
        if used != target:
            raise ProjectionError("Could not replenish distinct feasible candidates")
    return actions


class EnvelopeSynthesizer:
    def __init__(
        self,
        space,
        config,
        model,
        calibrator,
        H,
        limits,
        fallback,
        seed,
        *,
        coupling=True,
        omit=None,
    ):
        self.space, self.config, self.model, self.calibrator = space, config, model, calibrator
        self.hard = hard_envelope(space, H, limits)
        self.H, self.limits, self.fallback = self.hard.H, self.hard.h, fallback
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.weights = space.weights(config.weights)
        # Ablations act only on fitted rows, never on generation, static repair or fallback.
        self.active_rows = np.full(len(H), coupling, dtype=bool)
        if omit is not None:
            g = space.cells
            slices = (len(H) - g) // (g + 1)
            families = {
                "cell": slice(0, g),
                "slice": slice(g, g + slices),
                "slice-cell": slice(g + slices, None),
            }
            if omit not in families or slices <= 0 or g + slices * (g + 1) != len(H):
                raise ValueError(
                    "Row ablation requires a complete cell, slice, slice-cell template"
                )
            self.active_rows[families[omit]] = False

    def features(self, observation, actions):
        return np.column_stack(
            [np.broadcast_to(observation, (len(actions), len(observation))), actions]
        )

    def screen(self, observation, actions, diagnostics=None):
        x = self.features(observation, actions)
        start = perf_counter()
        _, probability = self.model.predict(x)
        split = perf_counter()
        support = self.calibrator.supported(x)
        risk = self.calibrator.upper_risk(probability)
        passed = (
            support & np.isfinite(probability) & np.isfinite(risk) & (risk <= self.config.kappa)
        )
        if diagnostics is not None:
            diagnostics.inference_ms = (split - start) * 1e3
            diagnostics.filtering_ms = (perf_counter() - split) * 1e3
        return support, passed

    @property
    def version(self):
        return (
            getattr(self.calibrator, "model_id", None),
            getattr(self.calibrator, "calibration_id", None),
        )

    def survivors(self, observation, proposal, recent):
        """Shared screening step for refresh and per-slot repair."""
        model_id, calibration_id = self.version
        info = SynthesisDiagnostics(model_id=model_id, calibration_id=calibration_id)
        start = perf_counter()
        try:
            candidates = candidate_actions(
                self.space,
                proposal,
                recent,
                self.rng,
                hard=self.hard,
                count=self.config.candidates,
                tol=self.config.solver_tolerance,
            )
        except ProjectionError:
            info.reason, info.fallback = "candidate-repair-failed", True
            return np.empty((0, self.space.dim)), info
        finally:
            info.preparation_ms = (perf_counter() - start) * 1e3
        support, passed = self.screen(observation, candidates, info)
        info.candidates, info.supported, info.safe = (
            len(candidates),
            int(support.sum()),
            int(passed.sum()),
        )
        return candidates[passed], info

    def closest(self, safe, proposal):
        return safe[np.argmin(((safe - proposal) ** 2) @ self.weights)]

    def fit_envelope(self, safe, anchor):
        c = self.config
        lo, hi = np.quantile(safe, [c.lower_quantile, c.upper_quantile], axis=0)
        lower = np.minimum(lo, anchor).clip(0, 1)
        upper = np.maximum(hi, anchor).clip(0, 1)
        H = self.H[self.active_rows]
        h = self.limits[self.active_rows]
        if len(H):
            fit = np.quantile(safe @ H.T, c.coupling_quantile, axis=0)
            h = np.minimum(h, np.maximum(fit, H @ anchor))
        return Envelope(self.space, lower, upper, H, h)

    def synthesize(self, observation, proposal, recent):
        c = self.config
        safe, info = self.survivors(observation, proposal, recent)

        def fail(reason):
            info.fallback, info.reason = True, reason
            return self.fallback, info

        if info.fallback:
            return self.fallback, info
        if len(safe) < c.minimum_safe:
            return fail("insufficient-safe-candidates")
        start = perf_counter()
        anchor = self.closest(safe, proposal)
        envelope = self.fit_envelope(safe, anchor)
        info.fitting_ms = (perf_counter() - start) * 1e3
        start = perf_counter()
        try:
            for attempt in range(c.max_shrinks + 1):
                info.shrinks = attempt
                if not envelope.contains(anchor, c.solver_tolerance):
                    return fail("anchor-infeasible")
                samples = envelope.sample(c.verification_samples, self.rng, start=anchor)
                if self.screen(observation, samples)[1].all():
                    envelope.model_id, envelope.calibration_id = info.model_id, info.calibration_id
                    return envelope, info
                info.verification_failures += 1
                if attempt < c.max_shrinks:
                    envelope = envelope.shrink(anchor, c.shrink_factor)
            return fail("verification-failed")
        except ProjectionError:
            return fail("verification-sampling-failed")
        finally:
            info.verification_ms = (perf_counter() - start) * 1e3


# Keep the import path used by existing applications.
ContractSynthesizer = EnvelopeSynthesizer
