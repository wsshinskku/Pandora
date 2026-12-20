"""Validated import of exported UE/cell SINR samples; no fabricated QuaDRiGa traces."""

import csv

import numpy as np


def import_sinr_csv(path, slots, users, cells, bandwidth_mhz):
    if min(slots, users, cells) < 1 or not np.isfinite(bandwidth_mhz) or bandwidth_mhz <= 0:
        raise ValueError("Positive trace dimensions and bandwidth are required")
    sinr = np.full((slots, users, cells), np.nan)
    with open(path, encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"slot", "ue", "cell", "sinr_db"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV requires slot,ue,cell,sinr_db columns (zero-based indices)")
        for row in reader:
            key = tuple(int(row[k]) for k in ("slot", "ue", "cell"))
            if any(index < 0 or index >= limit for index, limit in zip(key, sinr.shape)):
                raise ValueError("Trace index outside configured dimensions")
            if np.isfinite(sinr[key]):
                raise ValueError(f"Duplicate SINR sample {key}")
            value = float(row["sinr_db"])
            if not np.isfinite(value) or abs(value) > 300:
                raise ValueError("SINR must be finite dB with magnitude <= 300")
            sinr[key] = value
    if not np.isfinite(sinr).all():
        raise ValueError("Trace is incomplete; one value per slot/UE/cell is required")
    return bandwidth_mhz * np.log2(1 + np.power(10.0, sinr / 10))


def synthetic_channels(config, rng, *, fading_rng=None):
    """Paired synthetic moving links for the analytical sandbox.

    Sample a piecewise-linear walk once per slot in a strip of 500 m cells.
    Fold the path at site boundaries. The large-scale SINR approximation here
    is only a local test fixture, not the ns-O-RAN/QuaDRiGa channel model.
    """
    n, g = config.users, config.cells
    size = np.array([500.0 * g, 500.0])
    cells = np.column_stack(((np.arange(g) + 0.5) * 500, np.full(g, 250.0)))
    start = rng.uniform(0, size, size=(n, 2))
    walk = rng.uniform(0, 2 * np.pi, size=(config.slots, n))
    # Random segment lengths, common initial positions and headings across speeds.
    travel = config.speed_kmh / 3.6 * config.slot_seconds
    leg = np.zeros(n, dtype=int)
    lengths = rng.uniform(50.0, 250.0, size=(config.slots, n))
    remaining = lengths[0].copy()
    position = start.copy()
    users = np.arange(n)
    capacities = np.empty((config.slots, n, g))
    # Use a unit-mean average of independent Rayleigh power gains, one per
    # analytical service window. Keep stationary links fixed within an episode.
    windows = max(1, int(np.ceil(config.slot_seconds / 0.1)))
    fading = 1.0
    for k in range(config.slots):
        if fading_rng is not None and (k == 0 or travel > 0):
            fading = fading_rng.gamma(windows, 1.0 / windows, size=(n, g))
        folded = size - np.abs(position % (2 * size) - size)
        distance = np.sqrt(((folded[:, None] - cells) ** 2).sum(axis=-1) + 23.5**2)
        signal = 10 * (250 / distance) ** 3.5 * fading
        interference = 0.02 * (signal.sum(axis=1, keepdims=True) - signal)
        capacities[k] = config.bandwidth_mhz * np.log2(1 + signal / (1 + interference))

        angle = walk[leg, users]
        position += travel * np.column_stack((np.cos(angle), np.sin(angle)))
        remaining -= travel
        turn = remaining <= 0
        leg[turn] = np.minimum(leg[turn] + 1, config.slots - 1)
        remaining[turn] = lengths[leg[turn], users[turn]]
    return capacities
