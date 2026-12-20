"""Console entry points; stdout is reserved for protocol responses in control mode."""

import argparse
import copy
import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import yaml

from .config import load_config
from .experiment import METHODS, run_experiment
from .integration import JsonlSession, load_controller
from .offline import train_from_directory
from .plotting import plot_run
from .traces import import_sinr_csv

_ABLATIONS = [m for m in METHODS if m.startswith("pandora")]
_SWEEPS = {
    "period": ("envelope", (1, 5, 15, 30, 60)),
    "load": ("simulation", (0.75, 1.0, 1.25)),
    "speed_kmh": ("simulation", (0, 3, 30, 60)),
    "users": ("simulation", (20, 40, 80)),
    "kappa": ("envelope", (0.05, 0.10, 0.15)),
    "candidates": ("envelope", (64, 128, 256, 512)),
    "correction_budget": ("envelope", (0.05, 0.10, 0.15, 0.20, 0.25)),
    "weights": ("envelope", tuple(permutations((1.0, 1.5, 2.0)))),
    "aggressiveness": ("simulation", (0.5, 1.0, 1.5)),
}


def _sweep_runs(config, output, parameter, values):
    """Validate the entire grid before launching any of its experiments."""
    section, defaults = _SWEEPS[parameter]
    if parameter == "weights" and values is not None:
        if len(values) % 3:
            raise ValueError("Weights require triples for demand, steering and priority")
        values = [tuple(values[i : i + 3]) for i in range(0, len(values), 3)]
    values = defaults if values is None else values
    if not values or not np.isfinite(values).all() or len(set(values)) != len(values):
        raise ValueError("Sweep values must be finite and unique")
    prefix = "gamma" if parameter == "aggressiveness" else parameter
    runs = []
    for value in values:
        current = copy.deepcopy(config)
        if parameter in {"period", "users", "candidates"}:
            if value != int(value):
                raise ValueError(f"{parameter} requires integer values")
            value = int(value)
        if parameter == "weights":
            current.envelope.weights = list(value)
            coordinates = value
        else:
            setattr(getattr(current, section), parameter, value)
            coordinates = (value,)
        label = "-".join(str(int(x)) if x == int(x) else str(x) for x in coordinates)
        runs.append((current.validate(), Path(output) / f"{prefix}-{label}"))
    return runs


def _control(session):
    for line in sys.stdin:
        request = None
        try:
            request = json.loads(line)
            response = session.handle(request)
        except (ValueError, TypeError, KeyError) as error:
            version = request.get("version") if isinstance(request, dict) else None
            if type(version) is not int or version not in (1, 2):
                version = 2
            response = {"version": version, "error": str(error)}
        print(json.dumps(response, allow_nan=False), flush=True)
        if session.finished:
            return
    raise ValueError("Control stream ended before the finish request")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="pandora", description="Pandora federated operating-envelope experiments"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "ablate", "sweep"):
        command = sub.add_parser(name)
        command.add_argument("--config", default="configs/smoke.yaml")
        command.add_argument("--output", required=True)
        command.add_argument("--seeds", nargs="+", type=int)
        command.add_argument("--repetitions", type=int, help="Override the repetition count")
        command.add_argument(
            "--methods", nargs="+", choices=_ABLATIONS if name == "ablate" else METHODS
        )
        if name == "sweep":
            command.add_argument("--parameter", choices=_SWEEPS, default="aggressiveness")
            command.add_argument(
                "--values",
                nargs="+",
                type=float,
                help="Override the preset grid (use successive triples for weights)",
            )
    plot = sub.add_parser("plot")
    plot.add_argument("directory")
    validate = sub.add_parser("validate")
    validate.add_argument("--config", default="configs/paper.yaml")
    trace = sub.add_parser("import-trace")
    trace.add_argument("csv")
    trace.add_argument("--output", required=True)
    for name in ("slots", "users", "cells"):
        trace.add_argument(f"--{name}", required=True, type=int)
    trace.add_argument("--bandwidth-mhz", type=float, default=100)
    control = sub.add_parser("control")
    control.add_argument("--checkpoint", required=True)
    control.add_argument("--calibration", required=True)
    control.add_argument("--slices", required=True, help="Comma-separated UE slice IDs (0,1,2)")
    control.add_argument("--audit", required=True)
    train = sub.add_parser("train")
    train.add_argument("--config", required=True)
    train.add_argument(
        "--data", required=True, help="Directory with site-N/train-*.npz and calibration-*.npz"
    )
    train.add_argument("--output", required=True)
    train.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            print(json.dumps(load_config(args.config).to_dict(), indent=2))
        elif args.command == "plot":
            print(plot_run(args.directory))
        elif args.command == "import-trace":
            capacity = import_sinr_csv(
                args.csv, args.slots, args.users, args.cells, args.bandwidth_mhz
            )
            destination = Path(args.output)
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(destination, capacity_mbps=capacity)
            print(destination)
        elif args.command == "train":
            print(train_from_directory(load_config(args.config), args.data, args.output, args.seed))
        elif args.command == "control":
            controller = load_controller(
                args.checkpoint, args.calibration, [int(x) for x in args.slices.split(",")]
            )
            _control(JsonlSession(controller, args.audit))
        else:
            config = load_config(args.config)
            if args.seeds is not None:
                config.seeds = args.seeds
            if args.repetitions is not None:
                config.repetitions = args.repetitions
            config.validate()
            if args.command == "ablate":
                methods = args.methods or _ABLATIONS
            elif args.command == "sweep" and args.parameter == "correction_budget":
                methods = args.methods or ["risk-targeted", "random-selection"]
            else:
                methods = args.methods or ["independent", "go-hp", "pandora"]
            if args.command == "sweep":
                for current, destination in _sweep_runs(
                    config, args.output, args.parameter, args.values
                ):
                    run_experiment(current, destination, methods)
                    print(plot_run(destination))
            else:
                run_experiment(config, args.output, methods)
                print(plot_run(args.output))
    except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.exit(2, f"pandora: {error}\n")


if __name__ == "__main__":
    main()
