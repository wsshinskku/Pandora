"""Plot scored site-slots with bounded memory, even for the 50-repetition runs."""

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from random import Random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

_SAMPLE_SIZE = 20_000


@dataclass
class _Series:
    # Identically seeded reservoirs pair the same slot indices across methods.
    rng: Random = field(default_factory=lambda: Random(741))
    sample: np.ndarray = field(default_factory=lambda: np.empty((_SAMPLE_SIZE, 2)))
    slots: int = 0
    interventions: int = 0

    def add(self, throughput, delay, intervention):
        self.slots += 1
        self.interventions += intervention
        # Reservoir sampling gives every row equal inclusion probability.
        index = self.slots - 1 if self.slots <= _SAMPLE_SIZE else self.rng.randrange(self.slots)
        if index < _SAMPLE_SIZE:
            self.sample[index] = float(throughput), float(delay)


def _read_telemetry(path):
    series = defaultdict(_Series)
    with path.open(newline="", encoding="utf-8") as stream:
        rows = csv.reader(stream)
        header = next(rows, None)
        if not header:
            raise ValueError("No telemetry to plot")
        method, throughput, delay, intervention = (
            header.index(key) for key in ("method", "throughput_mbps", "delay_ms", "intervention")
        )
        scored = header.index("scored") if "scored" in header else None
        for row in rows:
            if not row or (scored is not None and row[scored].lower() in {"false", "0"}):
                continue
            series[row[method]].add(
                row[throughput], row[delay], row[intervention].lower() in {"true", "1"}
            )
    if not series:
        raise ValueError("No scored telemetry to plot")
    return series


def plot_run(directory):
    directory = Path(directory)
    series = _read_telemetry(directory / "telemetry.csv")
    sampled = any(s.slots > _SAMPLE_SIZE for s in series.values())
    colors = plt.get_cmap("tab10" if len(series) <= 10 else "tab20")
    fig, axes = plt.subplots(
        1, 3, figsize=(14, max(4.2, 0.35 * len(series) + 1.8)), layout="constrained"
    )
    for i, (method, s) in enumerate(series.items()):
        data = s.sample[: s.slots]
        p = np.arange(len(data) + 1) / len(data)
        color = colors(i % colors.N)
        style = "-" if i < colors.N else "--"
        for col, prob in enumerate((p, 1 - p)):
            values = np.sort(data[:, col])
            axes[col].step(
                np.r_[values[0], values],
                prob,
                where="post",
                color=color,
                linestyle=style,
                label=method,
            )
        axes[2].barh(method, s.interventions / s.slots, color=color, height=0.6)
        if len(series) > 5:
            # A line key next to each name stays visible even for zero interventions.
            axes[2].plot(
                [-0.08, -0.015],
                [i, i],
                transform=axes[2].get_yaxis_transform(),
                color=color,
                linestyle=style,
                clip_on=False,
            )
    axes[0].set(xlabel="Site throughput (Mbps)", ylabel="CDF", title="Throughput distribution")
    axes[1].set(xlabel="Site delay (ms)", ylabel="CCDF", title="Delay distribution")
    axes[2].set(xlabel="Scored slots", xlim=(0, 1), title="Intervention rate")
    axes[2].xaxis.set_major_formatter(PercentFormatter(1))
    axes[2].invert_yaxis()
    if len(series) <= 5:
        axes[0].legend(fontsize=8)
    else:
        axes[2].tick_params(axis="y", length=0, pad=30)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax is axes[2] else "both", alpha=0.2)
    if sampled:
        fig.supxlabel(
            f"Curves use up to {_SAMPLE_SIZE:,} sampled site-slots per method. "
            "Intervention rates use all scored slots.",
            fontsize=9,
        )
    destination = directory / "performance.png"
    try:
        fig.savefig(destination, dpi=160)
    finally:
        plt.close(fig)
    return destination
