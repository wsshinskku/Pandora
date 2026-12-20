"""Joint commands [demand_U, steering_UxG, priority_3] and operator limits."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy import sparse


def simplex_projection(values):
    """Euclidean projection onto unit simplexes along the last axis."""
    a = np.asarray(values, dtype=float)
    if a.ndim < 1 or a.shape[-1] == 0 or not np.isfinite(a).all():
        raise ValueError("Expected finite nonempty steering vectors")
    if a.shape[-1] == 2:
        first = np.clip((1 + a[..., 0] - a[..., 1]) / 2, 0, 1)
        return np.stack((first, 1 - first), axis=-1)
    ordered = np.sort(a, axis=-1)[..., ::-1]
    shift = (np.cumsum(ordered, axis=-1) - 1) / np.arange(1, a.shape[-1] + 1)
    active = (ordered > shift).sum(axis=-1, keepdims=True)
    return np.maximum(a - np.take_along_axis(shift, active - 1, axis=-1), 0)


def _capped_box(rows, budget):
    """Project onto [0,1]^d intersected with a sum cap using the common KKT offset."""
    result = np.clip(rows, 0, 1)
    exceeded = result.sum(axis=1) > budget
    if exceeded.any():
        a = rows[exceeded]
        hi = a.max(axis=1, keepdims=True)
        lo = np.zeros_like(hi)
        for _ in range(48):
            mid = (lo + hi) / 2
            over = np.clip(a - mid, 0, 1).sum(axis=1, keepdims=True) > budget
            lo, hi = np.where(over, mid, lo), np.where(over, hi, mid)
        result[exceeded] = np.clip(a - hi, 0, 1)
    return result


@dataclass(frozen=True)
class ActionSpace:
    users: int
    cells: int
    slices: ClassVar[int] = 3

    def __post_init__(self):
        if any(not isinstance(n, (int, np.integer)) or n < 1 for n in (self.users, self.cells)):
            raise ValueError("Expected positive user and cell counts")

    @property
    def dim(self):
        return self.users * (self.cells + 1) + self.slices

    @property
    def blocks(self):
        n, g = self.users, self.cells
        return slice(0, n), slice(n, n + n * g), slice(n + n * g, self.dim)

    def split(self, action):
        a = np.asarray(action, dtype=float)
        if a.shape != (self.dim,) or not np.isfinite(a).all():
            raise ValueError(f"Action must be a finite vector of length {self.dim}")
        r, v, w = self.blocks
        return a[r], a[v].reshape(self.users, self.cells), a[w]

    def join(self, rho, nu, omega):
        blocks = [np.ravel(x) for x in (rho, nu, omega)]
        if any(len(x) != sl.stop - sl.start for x, sl in zip(blocks, self.blocks)):
            raise ValueError(
                "Expected one demand per UE, steering per UE/cell and three priorities"
            )
        return np.concatenate(blocks).astype(float, copy=False)

    def neutral(self):
        return self.join(
            np.full(self.users, 0.5),
            np.full((self.users, self.cells), 1 / self.cells),
            np.full(self.slices, 0.5),
        )

    def tangent(self, directions, fixed=None):
        """Project vectors onto ker(E), optionally holding fixed coordinates at zero."""
        d = np.array(directions, dtype=float, copy=True, order="C")
        if d.shape[-1] != self.dim:
            raise ValueError("Invalid direction dimension")
        v = self.blocks[1]
        steering = d[..., v].reshape(*d.shape[:-1], self.users, self.cells)
        if fixed is None:
            steering -= steering.mean(axis=-1, keepdims=True)
        else:
            d[..., fixed] = 0
            free = ~fixed[v].reshape(self.users, self.cells)
            denom = np.maximum(free.sum(axis=-1, keepdims=True), 1)
            steering -= free * (steering.sum(axis=-1, keepdims=True) / denom)
        return d

    def normalize_many(self, actions):
        """Euclidean projection onto the actuator domain, before coupling constraints."""
        a = np.asarray(actions, dtype=float)
        if a.ndim != 2 or a.shape[1] != self.dim or not np.isfinite(a).all():
            raise ValueError(f"Expected finite actions of shape (n, {self.dim})")
        r, v, w = self.blocks
        z = np.empty_like(a)
        z[:, r] = _capped_box(a[:, r], 0.9 * self.users)
        z[:, v] = simplex_projection(a[:, v].reshape(-1, self.cells)).reshape(a[:, v].shape)
        z[:, w] = _capped_box(a[:, w], 2.7)
        return z

    def normalize(self, action):
        return self.normalize_many(np.asarray(action)[None])[0]

    def sample(self, rng, count):
        actions = rng.random((count, self.dim))
        actions[:, self.blocks[1]] = rng.dirichlet(
            np.ones(self.cells), size=(count, self.users)
        ).reshape(count, self.cells * self.users)
        return self.normalize_many(actions)

    def weights(self, blocks):
        """Diagonal of W. All three command blocks have unit coordinate ranges."""
        lam = np.asarray(blocks, dtype=float)
        if lam.shape != (3,) or not np.isfinite(lam).all() or np.any(lam <= 0):
            raise ValueError("Expected three positive finite block weights")
        sizes = np.array([s.stop - s.start for s in self.blocks])
        return np.repeat(lam / sizes, sizes)

    def linear_domain(self):
        """Steering equalities followed by mean-demand and total-priority constraints."""
        rows = np.zeros((self.users + 2, self.dim))
        r, v, w = self.blocks
        rows[: self.users, v] = np.repeat(np.eye(self.users), self.cells, axis=1)
        rows[-2, r] = 1 / self.users
        rows[-1, w] = 1
        lower = np.r_[np.ones(self.users), -np.inf, -np.inf]
        upper = np.r_[np.ones(self.users), 0.9, 2.7]
        return sparse.csc_matrix(rows), lower, upper

    def proposal_valid(self, action, tol=1e-6):
        """xApp proposals may violate joint budgets before coordination."""
        a = np.asarray(action)
        if a.shape != (self.dim,) or not np.isfinite(a).all():
            return False
        _, nu, _ = self.split(a)
        return bool(
            np.all(a >= -tol) and np.all(a <= 1 + tol) and np.all(np.abs(nu.sum(axis=1) - 1) <= tol)
        )

    def valid(self, action, tol=1e-6):
        if not self.proposal_valid(action, tol):
            return False
        r, _, w = self.blocks
        return bool(np.mean(action[r]) <= 0.9 + tol and np.sum(action[w]) <= 2.7 + tol)

    def coupling_template(self, slices):
        """Cell, slice and slice-cell rows, omitting empty groups in small cases."""
        labels = np.asarray(slices)
        if labels.shape != (self.users,) or not np.isin(labels, np.arange(self.slices)).all():
            raise ValueError("Expected one slice ID (0, 1 or 2) per user")
        groups = np.unique(labels)
        cell_rows, slice_rows, pair_rows = [], [], []
        for cell in range(self.cells):
            row = np.zeros(self.dim)
            rho, nu, _ = self.split(row)
            rho[:] = -1 / self.users
            nu[:, cell] = 1 / self.users
            cell_rows.append(row)
        for sid in groups:
            members = labels == sid
            row = np.zeros(self.dim)
            rho, _, omega = self.split(row)
            rho[members] = -1 / members.sum()
            omega[int(sid)] = 1
            slice_rows.append(row)
            for cell in range(self.cells):
                pair = row.copy()
                _, nu, _ = self.split(pair)
                nu[members, cell] = 1 / members.sum()
                pair_rows.append(pair)
        limits = [0.65] * (len(cell_rows) + len(slice_rows)) + [1.10] * len(pair_rows)
        return np.array(cell_rows + slice_rows + pair_rows), np.array(limits)
