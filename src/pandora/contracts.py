"""Operating envelopes, weighted projection, and equality-preserving verification."""

from dataclasses import dataclass, field

import numpy as np
import osqp
from scipy import sparse
from scipy.optimize import linprog

from .actions import ActionSpace

_OSQP_06 = osqp.__version__.startswith("0.")
_MAX_ITER = 4000


class ProjectionError(RuntimeError):
    pass


@dataclass
class Envelope:
    space: ActionSpace
    lower: np.ndarray
    upper: np.ndarray
    H: np.ndarray
    h: np.ndarray
    fallback: bool = False
    reason: str = "learned"
    model_id: str | None = None
    calibration_id: str | None = None
    _solvers: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        self.lower, self.upper, self.H, self.h = (
            np.asarray(x, dtype=float).copy() for x in (self.lower, self.upper, self.H, self.h)
        )
        d = self.space.dim
        if self.lower.shape != (d,) or self.upper.shape != (d,):
            raise ValueError("Invalid envelope bounds shape")
        if self.H.ndim != 2 or self.H.shape[1] != d or self.h.shape != (len(self.H),):
            raise ValueError("Invalid coupling shape")
        if any(not np.isfinite(x).all() for x in (self.lower, self.upper, self.H, self.h)):
            raise ValueError("Envelope values must be finite")
        if np.any(self.lower > self.upper) or np.any(self.lower < 0) or np.any(self.upper > 1):
            raise ValueError("Envelope bounds must satisfy 0 <= lower <= upper <= 1")
        # Cached QPs must always use the same constraints as contains().
        for value in (self.lower, self.upper, self.H, self.h):
            value.setflags(write=False)

    def contains(self, action, tol=1e-6):
        a = np.asarray(action)
        return bool(
            self.space.valid(a, tol)
            and np.all(a >= self.lower - tol)
            and np.all(a <= self.upper + tol)
            and np.all(self.H @ a <= self.h + tol)
        )

    def inequalities(self):
        domain, lo, hi = self.space.linear_domain()
        n = self.space.users
        eye = np.eye(self.space.dim)
        G = np.vstack([eye, -eye, self.H, domain[n:].toarray()])
        b = np.r_[self.upper, -self.lower, self.h, hi[n:]]
        return G, b, domain[:n].toarray(), lo[:n]

    def feasible_point(self):
        G, b, E, e = self.inequalities()
        result = linprog(
            np.zeros(self.space.dim),
            A_ub=G,
            b_ub=b,
            A_eq=E,
            b_eq=e,
            bounds=(None, None),
            method="highs",
        )
        if not result.success or not self.contains(result.x, 1e-6):
            return None
        return result.x

    def _solve(self, a, w, tol, *, candidate=False):
        key = (w.tobytes(), tol)
        q = -w * a
        if key not in self._solvers:
            domain, dl, du = self.space.linear_domain()
            A = sparse.vstack(
                [sparse.eye(self.space.dim), sparse.csc_matrix(self.H), domain], format="csc"
            )
            lo = np.r_[self.lower, np.full(len(self.h), -np.inf), dl]
            hi = np.r_[self.upper, self.h, du]
            solver = osqp.OSQP()
            solver.setup(
                P=sparse.diags(w, format="csc"),
                q=q,
                A=A,
                l=lo,
                u=hi,
                eps_abs=tol,
                eps_rel=tol,
                max_iter=_MAX_ITER,
                verbose=False,
                **{"polish" if _OSQP_06 else "polishing": True},
            )
            self._solvers[key] = solver
        else:
            solver = self._solvers[key]
            solver.update(q=q)
        # A relative stopping test can report "solved" while the absolute
        # feasibility check fails. Candidate repair can continue from the
        # warm iterate, always within the same overall iteration budget.
        # Dispatch instead fails immediately and routes to fallback.
        remaining = _MAX_ITER
        try:
            while True:
                result = solver.solve() if _OSQP_06 else solver.solve(raise_error=False)
                if result.info.status_val != 1 or result.x is None:
                    raise ProjectionError(f"OSQP failed: {result.info.status}")
                residual = result.info.pri_res if _OSQP_06 else result.info.prim_res
                if np.isfinite(residual) and residual <= tol and self.contains(result.x, tol):
                    # Post-QP clipping or renormalization could invalidate a coupled row.
                    return result.x.copy()
                if not candidate or not 0 < result.info.iter < remaining:
                    raise ProjectionError("OSQP primal residual or feasibility check failed")
                remaining -= result.info.iter
                solver.update_settings(max_iter=remaining)
        finally:
            if remaining != _MAX_ITER:
                solver.update_settings(max_iter=_MAX_ITER)

    def project(self, proposal, weights, tol=1e-6):
        a = np.asarray(proposal, dtype=float)
        self.space.split(a)
        w = np.asarray(weights, dtype=float)
        if w.shape != a.shape or not np.isfinite(w).all() or np.any(w <= 0):
            raise ValueError("Projection weights must be finite and strictly positive")
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("Solver tolerance must be finite and positive")
        if self.contains(a, tol):
            return a.copy(), 0.0
        x = self._solve(a, w, tol)
        return x, float(np.sqrt(np.dot(w, (x - a) ** 2)))

    def project_many(self, actions, weights=None, tol=1e-6):
        """Repair candidates. Reuse the QP only for active coupled or box constraints."""
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("Solver tolerance must be finite and positive")
        a = np.asarray(actions, dtype=float)
        if a.ndim != 2 or a.shape[1] != self.space.dim or not np.isfinite(a).all():
            raise ValueError("Invalid candidate matrix")
        if weights is not None:
            return np.array([self.project(row, weights, tol)[0] for row in a]).reshape(a.shape)
        # If the Euclidean projection onto A already belongs to a subset B of A,
        # it also minimizes distance over B. Otherwise project the original proposal.
        x = self.space.normalize_many(a)
        repair = (
            (x < self.lower).any(axis=1)
            | (x > self.upper).any(axis=1)
            | (x @ self.H.T > self.h + 1e-12).any(axis=1)
        )
        w = np.ones(self.space.dim)
        for i in np.flatnonzero(repair):
            x[i] = self._solve(a[i], w, tol, candidate=True)
        return x

    def _inward_direction(self, point, G, b, E, e, fixed):
        """Find a line into the relative interior if a vertex blocks both signs."""
        norms = np.linalg.norm(self.space.tangent(G, fixed), axis=1)
        center = linprog(
            np.r_[np.zeros(self.space.dim), -1.0],
            A_ub=np.column_stack([G, norms]),
            b_ub=b,
            A_eq=np.column_stack([E, np.zeros(len(E))]),
            b_eq=e,
            bounds=[(None, None)] * self.space.dim + [(0, None)],
            method="highs",
        )
        if not center.success:
            raise ProjectionError("Could not find an inward verification direction")
        return self.space.tangent(center.x[:-1] - point, fixed)

    def sample(self, count, rng, start=None):
        """Hit-and-run from the screened anchor with 16 burn-in and 4 thinning steps."""
        point = self.feasible_point() if start is None else np.array(start, dtype=float, copy=True)
        if point is None or not self.contains(point):
            raise ProjectionError("Cannot sample an empty envelope or invalid anchor")
        G, b, E, e = self.inequalities()
        fixed = self.upper - self.lower <= 1e-12
        # Projecting normal vectors avoids recomputing an SVD at each refresh.
        burn, thin = 16, 4
        directions = self.space.tangent(
            rng.normal(size=(burn + thin * count, self.space.dim)), fixed
        )
        if not np.any(directions):
            return np.repeat(point[None], count, axis=0)
        samples = []
        for step, direction in enumerate(directions, 1):
            slack = np.maximum(0.0, b - G @ point)
            lo, hi = _chord(G @ direction, slack)
            if hi - lo <= 1e-12:
                # At an anchor with many active faces a random line can intersect
                # only the anchor. Draw along an inward chord from that same point.
                direction = self._inward_direction(point, G, b, E, e, fixed)
                lo, hi = _chord(G @ direction, slack)
            if hi - lo <= 1e-12 or not np.isfinite(hi - lo):
                raise ProjectionError("Degenerate verification chord")
            point += rng.uniform(lo, hi) * direction
            if step > burn and (step - burn) % thin == 0:
                samples.append(point.copy())
        if not all(self.contains(a) for a in samples):
            raise ProjectionError("Numerical envelope sampling failure")
        return np.asarray(samples)

    def shrink(self, anchor, gamma):
        if not 0 < gamma < 1 or not self.contains(anchor):
            raise ValueError("Shrink requires a feasible anchor and a factor in (0, 1)")
        return Envelope(
            self.space,
            np.clip((1 - gamma) * self.lower + gamma * anchor, 0, 1),
            np.clip((1 - gamma) * self.upper + gamma * anchor, 0, 1),
            self.H,
            (1 - gamma) * self.h + gamma * (self.H @ anchor),
            model_id=self.model_id,
            calibration_id=self.calibration_id,
        )


def _chord(slopes, slack):
    pos, neg = slopes > 1e-12, slopes < -1e-12
    hi = np.min(slack[pos] / slopes[pos], initial=np.inf)
    lo = np.max(slack[neg] / slopes[neg], initial=-np.inf)
    return lo, hi


def hard_envelope(space, H, limits):
    """GO-HP feasible region: actuator constraints and the static coupling caps."""
    return Envelope(space, np.zeros(space.dim), np.ones(space.dim), H, limits, reason="hard")


def base_contract(space):
    return hard_envelope(space, np.empty((0, space.dim)), np.empty(0))


def fallback_envelope(space, H, limits, radius=0.15):
    """Fixed box around the neutral action, intersected with the GO-HP region."""
    if not np.isfinite(radius) or not 0 < radius <= 1:
        raise ValueError("Fallback radius must be within (0, 1]")
    neutral = space.neutral()
    fallback = Envelope(
        space,
        np.maximum(neutral - radius, 0),
        np.minimum(neutral + radius, 1),
        H,
        limits,
        fallback=True,
        reason="neutral-fallback",
    )
    if not fallback.contains(neutral):
        raise ValueError("Neutral action violates the operator's hard limits")
    return fallback


# Older clients imported Contract and passed calibration actions to fallback_contract.
Contract = Envelope


def fallback_contract(space, actions, H, limits):
    return fallback_envelope(space, H, limits)
