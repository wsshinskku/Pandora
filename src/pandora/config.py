"""Validated experiment configuration; paper values and implementation choices are documented."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml


@dataclass
class EnvelopeConfig:
    period: int = 30
    epsilon: float = 0.10
    kappa: float = 0.10
    delta_cal: float = 0.10
    support_quantile: float = 0.95
    lower_quantile: float = 0.05
    upper_quantile: float = 0.95
    coupling_quantile: float = 0.95
    candidates: int = 128
    minimum_safe: int = 16
    verification_samples: int = 32
    shrink_factor: float = 0.50
    max_shrinks: int = 3
    deadline_ms: float = 20.0
    correction_budget: float = 0.15
    weights: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    solver_tolerance: float = 1e-6


# Keep old imports and the serialized checkpoint key readable.
ContractConfig = EnvelopeConfig


@dataclass
class LearningConfig:
    fl_period: int = 60
    epochs: int = 5
    batch_size: int = 128
    learning_rate: float = 1e-3
    risk_weight: float = 1.0
    adapter_penalty: float = 1e-4
    personalize: bool = True
    federate: bool = True
    calibrate: bool = True
    coupling: bool = True
    pooled: bool = False


@dataclass
class SimulationConfig:
    sites: int = 4
    users: int = 20
    cells: int = 2
    slots: int = 600
    warmup: int = 0
    load: float = 1.0
    speed_kmh: float = 3.0
    independent_routes: bool = False
    controller_family: str = "reference"
    train_episodes: int = 4
    slot_seconds: float = 1.0
    bandwidth_mhz: float = 100.0
    buffer_mbit: float = 5.0
    min_rate_mbps: list[float] = field(default_factory=lambda: [5.0, 1.0, 0.5])
    max_delay_ms: list[float] = field(default_factory=lambda: [100.0, 20.0, 150.0])
    profiles: list[str] = field(default_factory=lambda: ["embb", "latency", "mixed", "bursty"])
    aggressiveness: float = 1.0


@dataclass
class Config:
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    contract: ContractConfig = field(default_factory=ContractConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)
    seeds: list[int] = field(default_factory=lambda: list(range(20)))
    repetitions: int = 1
    bootstrap_samples: int = 10000
    threads: int = 1

    @property
    def envelope(self):
        return self.contract

    def validate(self):
        s, c, learning = self.simulation, self.contract, self.learning
        for name, value in {
            "sites": s.sites,
            "users": s.users,
            "cells": s.cells,
            "slots": s.slots,
            "train_episodes": s.train_episodes,
            "period": c.period,
            "fl_period": learning.fl_period,
            "epochs": learning.epochs,
            "batch_size": learning.batch_size,
            "minimum_safe": c.minimum_safe,
            "verification_samples": c.verification_samples,
            "bootstrap_samples": self.bootstrap_samples,
            "threads": self.threads,
            "repetitions": self.repetitions,
            "candidates": c.candidates,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if s.cells > s.users or s.slots < 2:
            raise ValueError("Require users >= cells and at least two slots")
        for name in (
            "epsilon",
            "kappa",
            "delta_cal",
            "support_quantile",
            "lower_quantile",
            "upper_quantile",
            "coupling_quantile",
            "shrink_factor",
        ):
            if not 0 < getattr(c, name) < 1:
                raise ValueError(f"envelope.{name} must lie strictly between 0 and 1")
        if type(s.warmup) is not int or not 0 <= s.warmup < s.slots:
            raise ValueError("warmup must leave at least one scored slot")
        if s.controller_family not in {"reference", "alternative"}:
            raise ValueError("Unknown xApp controller family")
        if not all(
            type(flag) is bool
            for flag in (
                s.independent_routes,
                learning.personalize,
                learning.federate,
                learning.calibrate,
                learning.coupling,
                learning.pooled,
            )
        ):
            raise ValueError("Expected boolean route and learning flags")
        if learning.pooled and learning.federate:
            raise ValueError("Pooled training and federated averaging are mutually exclusive")
        if not np.isfinite(s.speed_kmh) or s.speed_kmh < 0:
            raise ValueError("Speed must be finite and nonnegative")
        if c.candidates % 8 or not 0 < c.correction_budget <= 1:
            raise ValueError("Candidates must be a multiple of 8 and budget in (0,1]")
        if c.lower_quantile >= c.upper_quantile or not 1 <= c.minimum_safe <= c.candidates:
            raise ValueError("Invalid envelope quantiles or minimum_safe")
        if not isinstance(c.max_shrinks, int) or c.max_shrinks < 0:
            raise ValueError("max_shrinks must be a nonnegative integer")
        positive = [
            *c.weights,
            c.solver_tolerance,
            c.deadline_ms,
            s.load,
            s.slot_seconds,
            s.bandwidth_mhz,
            s.buffer_mbit,
            *s.min_rate_mbps,
            *s.max_delay_ms,
            learning.learning_rate,
            learning.risk_weight,
        ]
        if not np.all(np.isfinite(positive)) or min(positive) <= 0:
            raise ValueError(
                "Scales, thresholds, learning rate and weights must be finite and positive"
            )
        if len(c.weights) != 3 or len(s.min_rate_mbps) != 3 or len(s.max_delay_ms) != 3:
            raise ValueError("Exactly three action weights and three slice SLAs are required")
        if (
            not np.isfinite(s.aggressiveness)
            or s.aggressiveness < 0
            or not np.isfinite(learning.adapter_penalty)
            or learning.adapter_penalty < 0
        ):
            raise ValueError("Invalid aggressiveness or adapter penalty")
        if not s.profiles or set(s.profiles) - {"embb", "latency", "mixed", "bursty"}:
            raise ValueError("Unknown traffic profile")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Seeds must be nonempty and unique")
        if any(type(x) is not int or x < 0 for x in self.seeds):
            raise ValueError("Seeds must be nonnegative integers")
        return self

    def to_dict(self):
        return asdict(self)


def load_config(path: str | Path | None = None) -> Config:
    if path is None:
        raw = {}
    else:
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        raw = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a mapping")
    raw = dict(raw)
    if "envelope" in raw:
        if "contract" in raw:
            raise ValueError("Specify only one envelope configuration")
        raw["contract"] = raw.pop("envelope")
    return Config(
        simulation=SimulationConfig(**raw.pop("simulation", {})),
        contract=ContractConfig(**raw.pop("contract", {})),
        learning=LearningConfig(**raw.pop("learning", {})),
        **raw,
    ).validate()
