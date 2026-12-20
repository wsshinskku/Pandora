"""Drive the v2 JSONL protocol from the analytical backend, one site at a time.

Usage: python examples/external_loop.py --run runs/smoke --output runs/external-audit.jsonl
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from pandora.config import load_config
from pandora.simulator import AnalyticalRAN
from pandora.xapps import ReferenceXApps


def exchange(process, kind, slot, **fields):
    request = {"version": 2, "type": kind, "slot": slot, **fields}
    process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
    process.stdin.flush()
    line = process.stdout.readline()
    if not line:
        raise RuntimeError("Policy process ended before acknowledging a request")
    reply = json.loads(line)
    if "error" in reply:
        raise RuntimeError(reply["error"])
    if reply.get("version") != 2 or reply.get("slot") != slot:
        raise RuntimeError("Unexpected policy response")
    return reply


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--method", default="pandora", help="Name of a saved method checkpoint")
    args = parser.parse_args()
    run = Path(args.run)
    config = load_config(run / "config.json")
    seed = config.seeds[0]
    env = AnalyticalRAN(config.simulation, seed, 0, config.simulation.train_episodes + 1)
    apps = ReferenceXApps(env.space, config.simulation)
    folder = run / "rep-0" if (run / "rep-0").is_dir() else run
    local = folder / f"seed-{seed}" / "site-0"
    checkpoint = local / f"{args.method}.pt"
    if not checkpoint.is_file():
        parser.error(f"No saved controller at {checkpoint}. Check the run and --method.")
    command = [
        sys.executable,
        "-m",
        "pandora",
        "control",
        "--checkpoint",
        str(checkpoint),
        "--calibration",
        str(local / f"calibration-{config.simulation.train_episodes}.npz"),
        "--slices",
        ",".join(map(str, env.slices)),
        "--audit",
        args.output,
    ]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8"
    ) as process:
        feedback = None
        for slot in range(config.simulation.slots):
            telemetry = env.observe()
            reply = exchange(
                process,
                "step",
                slot,
                feedback=feedback,
                observation=telemetry.vector(config.simulation.buffer_mbit).tolist(),
                proposal=apps.propose(telemetry).tolist(),
            )
            for _ in range(2):
                # Identity read-back in this example. A live bridge supplies the
                # actuator's actual return value or null on failed delivery.
                applied = reply["action"]
                reply = exchange(
                    process,
                    "readback",
                    slot,
                    attempt=reply["attempt"],
                    executed=applied,
                )
                if reply["accepted"]:
                    break
            else:
                raise RuntimeError("Could not confirm neutral delivery")
            # Advance exactly one service window, after checking the read-back.
            feedback = {"slot": slot, "kpis": env.step(np.asarray(applied)).tolist()}
        final = exchange(process, "finish", config.simulation.slots, feedback=feedback)
        if not final.get("finished"):
            raise RuntimeError("The last transition was not acknowledged")
        process.stdin.close()
        if process.wait(timeout=30):
            raise RuntimeError("Policy subprocess failed")
    print(f"Recorded {config.simulation.slots} acknowledged transitions in {args.output}")


if __name__ == "__main__":
    main()
