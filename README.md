# Pandora

**Joint Operating Envelopes with Federated Prediction for Open RAN xApp Coordination**

[![Tests](https://github.com/wsshinskku/Pandora/actions/workflows/ci.yml/badge.svg)](https://github.com/wsshinskku/Pandora/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![License](https://img.shields.io/badge/License-MIT-green)

[한국어](README.ko.md) · [Paper to code](docs/paper-to-code.md) · [Experiments](docs/reproducibility.md) · [External RAN](docs/integration.md) · [Validation](docs/validation.md)

Pandora coordinates three independent xApps before their commands reach a radio scheduler. A site estimates which joint commands are admissible, makes the smallest weighted correction inside that operating envelope and checks the result against current conditions. It records the proposal, projection and delivered command separately.

This repository includes the controller, training code, an analytical Python simulator and a JSONL bridge. The simulator uses synthetic channels and batched packet service. The manuscript's ns-3.38/ns-O-RAN callbacks and QuaDRiGa traces are external. Local runs report the backend and generate their own measurements.

## Run a small experiment

Use Python 3.10 or later and a CPU. Run the commands from the repository root in a virtual environment. Each experiment needs a fresh output directory.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m pytest -q
python -m pandora run --config configs/smoke.yaml --output runs/first
python examples/external_loop.py --run runs/first --output runs/first-audit.jsonl
```

The first run compares independent execution, GO-HP and Pandora. Open `runs/first/summary.csv` for service and timing metrics and `runs/first/diagnostics.json` for accepted scores, fallback, block corrections and predictor quality. The external example loads the site checkpoint and confirms command delivery over a separate process. See [the protocol](docs/integration.md) for the observation layout and read-back sequence.

## From proposals to delivery

| Stage | Default four-site configuration |
|---|---|
| Command | 20 demand weights, 40 routing shares and 3 slice priorities. Each UE's routing shares sum to one. |
| Prediction | 265 observations and 63 command coordinates enter a 328–256–128 network with five KPI outputs and one exceedance score. Each site keeps its residual 128–32–128 adapter and preprocessing statistics private. |
| Learning | Every 60 completed slots, fit the full available training prefix. Exchange shared parameters and sample counts, then recalibrate locally. Freeze predictor and calibration for testing. |
| Construction | Every 30 slots, generate 128 candidates, screen for support and risk, and fit bounds and 11 coupling limits around the nearest passing anchor. Verify sampled commands and shrink toward the anchor if needed. |
| Dispatch | Preserve a passing proposal when possible. Otherwise solve a weighted QP with equal block weights by default. Validate the current output and check any change on read-back. |
| Fallback | Use a neutral-centered envelope under the hard caps. Retry the known neutral command after a failed delivery. These checks enforce represented command constraints. Service can still miss its SLA. |

## Experiments

```bash
pandora run --config configs/paper.yaml --seeds 0 --repetitions 1 --methods independent go-hp pandora --output runs/one-seed
pandora ablate --config configs/smoke.yaml --output runs/ablations
pandora sweep --config configs/smoke.yaml --parameter period --values 5 15 30 --output runs/period
pandora sweep --config configs/smoke.yaml --parameter correction_budget --output runs/budget
pandora train --config configs/smoke.yaml --data runs/first/seed-0 --output runs/offline
```

[The full configuration](configs/paper.yaml) uses four sites, two cells and 20 UEs per site. Of 600 slots, the final 360 count toward service metrics. With no overrides this is **50 repetitions × 20 paired seeds**. Start with the one-seed command above to check runtime and storage. The analytical workload pairs mobility routes by default and draws traffic and fading separately per episode. Set `simulation.independent_routes: true` to test generalization to new routes.

| Comparison | CLI names |
|---|---|
| Primary | `pandora`, `go-hp`, `per-slot-repair`, `independent` |
| Individual controllers | `neutral`, `resource-only`, `steering-only`, `qos-only` |
| Reference policies | `adaptive`, `scheduler-inspired`, `qacm-inspired`, `frl-adapted`, `safeslice-adapted` |
| Learning | `pandora-no-fl`, `pandora-no-personalization`, `pandora-pooled` |
| Envelope | `pandora-static`, `pandora-fallback`, `pandora-no-margin`, `pandora-box-only`, `pandora-no-cell`, `pandora-no-slice`, `pandora-no-slice-cell` |
| Correction budget | `risk-targeted`, `random-selection` |

The adapted policies use documented approximations and fixed settings. The [experiment guide](docs/reproducibility.md) explains the splits, random streams and paired bootstrap. The [method mapping](docs/paper-to-code.md) details the simulation boundary.

## Upgrading and contributing

Version 0.2 changes the action layout and site checkpoints. Retrain older models and pair each new checkpoint with its exact calibration file. The YAML key `envelope` describes the operating envelope. The older key `contract` remains readable for compatibility.

See [validation](docs/validation.md) for local CI commands and [contributing](CONTRIBUTING.md) for implementation conventions. To run the bundled smoke workload in Docker, use `docker build -t pandora .` and `docker run --rm -v "${PWD}/runs:/app/runs" pandora`.

Cite the software using [CITATION.cff](CITATION.cff) and include the Git revision. The repository code is available under the [MIT License](LICENSE). External simulators and traces retain their own licenses.
