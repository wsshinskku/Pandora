# External RAN integration

`pandora control` reads newline-delimited JSON from stdin and writes one reply per
line to stdout. One process owns one site's frozen model, calibration, envelope
state and local audit for a single episode.

The runnable example uses the analytical Python environment. The paper uses
ns-3.38 from ns-O-RAN (revision `8898dc9`) with QuaDRiGa 2.8.1. That setup
requires platform-side callbacks for fractional steering, scheduling, command
read-back and packet-level measurement. This repository supplies the policy
interface. It does not include those native callbacks, E2AP/E2SM transport,
the paper's channel traces or the simulator build.

## Try the loop

After installing the checkout, run these commands from the repository root.

```bash
pandora run --config configs/smoke.yaml --methods pandora --output runs/bridge-training
python examples/external_loop.py --run runs/bridge-training --output runs/bridge-audit.jsonl
```

The example selects the first repetition, first seed and site 0. It reads
`config.json` from the run, derives the site's slice IDs and launches the
controller. For another saved policy, add its name to the training run's
`--methods` list and pass, for example, `--method go-hp` to the Python script.
Use a fresh output directory and audit path for each run.

To use your own data, supply a local YAML file to `pandora train --config` and
point `--data` at directories named `site-0`, `site-1`, etc. Each site supplies
`train-*.npz` and one `calibration-*.npz` in the format written by
`pandora.data.Episode.save`. Use independent episode IDs and keep test episodes
out of training and calibration. A local config can specify `simulation.users`,
`simulation.cells`, `simulation.sites`, `simulation.train_episodes`, `envelope`,
`learning` and `threads`. The controller reads the saved settings from its
checkpoint, so it takes no extra YAML file.

For a trained external site, set `UE_SLICE_IDS` to its comma-separated slice IDs
in UE order and launch the policy as a child process.

```bash
pandora control --checkpoint runs/trained/site-0/pandora.pt \
  --calibration runs/trained/site-0/calibration.npz \
  --slices "${UE_SLICE_IDS}" --audit runs/site-0-audit.jsonl
```

For a `pandora run` checkpoint the site directory is
`seed-<seed>/site-<site>`, nested inside `rep-<index>` for multiple repetitions.
Its calibration file is `calibration-<train_episodes>.npz`. Pair each checkpoint
with its exact calibration file. Format 2 records the method, dispatch seed,
local predictor state, preprocessing parameters, configuration and calibration
file digest. The loader checks dimensions and slice order against available
calibration features. Older checkpoints with one priority per UE require
retraining. Keep site checkpoints, calibration records and audits private.

## Observation and action layout

Use raw physical units. The predictor applies training-set standardization.
A missing observation entry uses JSON `null` and the stored training median.
All other array entries must be finite numbers. UE, cell and slice order must
stay fixed. Slice IDs 0, 1 and 2 denote eMBB, latency-sensitive and best-effort
traffic.

For `U` users and `G` cells the action has `A = U + U*G + 3` entries. Concatenate
demand weights `rho[U]`, steering shares `nu[U,G]` in UE-major order and slice
priorities `omega[3]`. Every block uses [0, 1] and each UE's shares sum to one.
Raw proposals may exceed the aggregate budgets. Delivered commands must also
satisfy mean demand at most 0.9 and total priority at most 2.7. The neutral
command has demand and priority 0.5 and equal shares `1/G`.

| Observation block in wire order | Length | Units |
|---|---:|---|
| Previous-window arrivals | U | Mbps |
| Queue occupancy | U | Mbit |
| UE–cell capacity estimate, UE-major | U × G | Mbps |
| Slice one-hot indicators, UE-major | U × 3 | 0 or 1 |
| Previous per-UE throughput | U | Mbps |
| Previous per-UE delay | U | ms |
| Previous per-UE confirmed loss | U | ratio |
| Previous cell utilization | G | ratio |
| Previous delivered command | A | action order above |

The observation length is `O = U*(8+G) + G + A`. The 20-UE, two-cell setup
uses 265 observation values, 63 action values and 328 predictor inputs. The
six-UE smoke configuration uses 83, 21 and 104 respectively. At initialization
the example uses the neutral command for the previous action.

## Protocol v2

Keep the platform paused through dispatch and read-back. Slots start at zero
and increase by one. Every request includes `version: 2`, `type` and `slot`.
The executable example builds numeric messages in the required order.

1. Send a `step` with `observation`, `proposal` and `feedback`. Set `feedback` to
   `null` for slot 0. The reply contains the command in `action`, `attempt: 0`,
   the preliminary fallback and intervention flags, projection distance and
   reason. Refreshes and candidate queries do not advance simulated service.
2. Apply the command at the scheduling interface. Send a `readback` for the
   **same slot and attempt** with `executed` set to the actual applied vector.
   Report a failed delivery as `null`. The example assumes identity read-back.
   A platform that clips or quantizes the command must report that change.
3. A changed command must satisfy the hard domain, current support and risk
   checks. Failure returns `accepted: false`, `attempt: 1` and the neutral
   `action`. Dispatch that command and send a second `readback` for the same
   slot with `attempt: 1`. Only exact neutral confirmation completes this retry.
   On an error keep the platform paused. The controller preserves the first
   failure reason.
4. After `accepted: true`, advance exactly one service window and collect the
   KPIs. The next `step` includes `feedback` with the completed slot number
   and five `kpis` in the order below. An optional `executed` echo must equal
   the confirmed vector.
5. After the last service window, send `finish` at the next slot with the last
   feedback. This commits the final audit record. A successful reply contains
   `finished: true`.

For example, a failed initial delivery at slot 0 is reported as

```json
{"version":2,"type":"readback","slot":0,"attempt":0,"executed":null}
```

KPI order is total throughput (Mbps), mean delay (ms), online loss ratio,
UE violation ratio and Jain fairness. Online loss uses confirmed drops divided
by drops plus deliveries in that window, with zero for an empty denominator.
Exclude end-of-episode drain results from online features and feedback.

Each completed slot produces one JSON audit record with the imputed observation,
proposal, selected command (`projected`), confirmed delivery (`executed`), KPIs,
final path, first failure reason, neutral retry flag, model and calibration IDs,
and refresh diagnostics. `planning_ms` measures controller computation after the
refresh and before the external read-back. Measure IPC, actuator and read-back
latency separately when checking a deployment's end-to-end budget.

An identical repeat of the latest accepted request returns its cached reply.
Errors contain an `error` field. Do not mix protocol versions, skip slots or
resume an old audit. The legacy v1 interface accepts delayed `executed` and
`kpis` together in feedback for existing clients. That timing cannot provide
a same-window neutral retry. Use v2 for Algorithm 2.

## Channel trace import

Export a CSV with header `slot,ue,cell,sinr_db` and exactly one row per
zero-based `(slot, ue, cell)` combination. The importer converts dB to linear
SINR and applies the Shannon capacity formula.

```bash
pandora import-trace data/sinr.csv --slots 600 --users 20 --cells 2 \
  --bandwidth-mhz 100 --output data/channel.npz
```

```python
import numpy as np
from pandora.config import load_config
from pandora.simulator import AnalyticalRAN

config = load_config("configs/paper.yaml")
with np.load("data/channel.npz", allow_pickle=False) as trace:
    ran = AnalyticalRAN(
        config.simulation, seed=0, site=0, episode=0, channel_trace=trace["capacity_mbps"]
    )
```

Imported capacities replace the channel draw only. The backend still computes
analytical queueing, service and KPIs. For native experiments, collect outcomes
on the simulator side and feed them through the control protocol. Consult the
[ns-O-RAN framework](https://openrangym.com/ran-frameworks/ns-o-ran),
[O-RAN SC ns-3 E2 module](https://github.com/o-ran-sc/sim-ns3-o-ran-e2)
and [QuaDRiGa](https://github.com/fraunhoferhhi/QuaDRiGa) projects for their
respective distributions and licensing.
