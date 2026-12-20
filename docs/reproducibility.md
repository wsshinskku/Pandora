# Reproducible experiments

## Choose the workload

Run from the repository root after installation. Use a new output directory for every run.

```bash
pandora validate --config configs/paper.yaml
pandora run --config configs/smoke.yaml --output runs/smoke --methods independent go-hp pandora
pandora run --config configs/paper.yaml --output runs/one-seed --seeds 0 --repetitions 1 --methods go-hp pandora
```

The smoke configuration uses two sites, six UEs per site and 90 slots. The last command checks the four-site topology with one seed and one repetition. Omit **both** overrides for 50 repetitions of the same 20 seeds. That workload trains models for 1,000 seed–repetition pairs and can require substantial time and storage. Both configurations run the [Python analytical backend](paper-to-code.md#simulation-boundary).

Use `pandora ablate` to run the Pandora variants. Select a sweep explicitly with `--parameter`. The correction-budget sweep defaults to the risk-targeted and random selectors. Other sweeps default to independent execution, GO-HP and Pandora.

```bash
pandora ablate --config configs/smoke.yaml --output runs/ablation
pandora sweep --config configs/smoke.yaml --output runs/refresh --parameter period --values 5 15 30
pandora sweep --config configs/smoke.yaml --output runs/budgets --parameter correction_budget
```

## Data and random streams

- Each site and seed has four training episodes, one calibration episode and one service test episode. When evaluating a gated method, the runner collects a separate prediction episode. All learning scopes use the same held-out actions and outcomes. The collection policy draws a normalized proposal (60%), neutral (20%) or a local perturbation of the previous command (20%). Only executed commands enter supervised features.
- Trace seeds fix traffic, topology and channels across methods and repetitions for a given condition. Each policy evolves its own queues. The implementation uses separate repetition-dependent seeds for model training and candidate sampling. For repetition zero the fit seed equals the trace seed. Later repetitions derive it from the trace seed and repetition index using NumPy’s `SeedSequence`. The dispatch seed is `1000 * fit_seed + site + 17`. This seed schedule is a local implementation choice.
- The analytical simulator fixes waypoint routes by site and seed. It draws independent episode traffic and unit-mean Rayleigh power gains averaged across service windows. Stationary links keep their first gain. For a route-shift test, set `simulation.independent_routes` to `true` in a copy of the config. A new route can put even valid proposals outside local support. Check `supported` and `fallback_input` before interpreting differences. These channel choices apply only to synthetic traces.
- Each 60-slot learning round uses the cumulative training prefix. Four 600-slot training episodes yield 40 rounds. The pooled comparison interleaves site minibatches and shares the optimizer across sites. Calibration estimates local support and risk margins without gradient updates.
- Evaluation freezes model parameters and calibration. Load and mobility sweeps change the service and prediction environments. Training and calibration always use nominal load and 3 km/h. Envelopes still refresh during dispatch. A change in UE count changes the input and action dimensions and requires retraining.

## Scoring and uncertainty

For the paper configuration, each policy observes all 600 one-second slots. Service scoring excludes the first 240. Pool the remaining 360 slots across 20 seeds and four sites to obtain **28,800 scored site-slots per repetition**. Offline packet loss covers the full episode and a drain of up to five seconds with arrivals stopped. In summary.csv, `offline_loss_ratio` counts undelivered packets after the drain, while `loss_ratio` averages the online slot loss from confirmed drops and deliveries.

Compute mean throughput and delay, the lowest throughput decile mean (B10), the highest delay decile mean (W10) and timing p99 within each repetition. Average these summaries over repetitions. Pool event counts and denominators for rates. The strict `violation_ratio > 0.10` test requires at least three of 20 UEs to violate an SLA.

Paired differences use **Pandora minus comparator** within the same repetition, before rounding. Positive throughput and negative delay differences favor Pandora. Strict wins exclude ties. The paper configuration resamples whole repetitions 10,000 times for 95% percentile intervals. These intervals capture variability across runs with fixed traces. One repetition yields a null interval regardless of seed count.

The runner scores every post-warm-up prediction record. With 20 seeds this yields 7,200 records per site per repetition. The paper reports 7,128, and its record selection is unavailable here. Prediction metrics use raw risk probabilities for AUROC, Brier score and ECE. The code defaults to ten equal-width ECE bins and returns null AUROC for a single class. KPI errors are available in physical units and training-set standard deviations. Dispatch diagnostics separately group accepted adjusted scores, fallbacks and ungated actions.

The 20 ms dispatch deadline starts after any synchronous refresh. Refresh timing includes only refresh calls. Amortized time averages dispatch plus refresh over all scored slots, counting zero refresh time between calls. Timing and deadline-triggered fallback can vary by host even with fixed random streams.

## Outputs

| Path | Contents |
|---|---|
| `config.json`, `manifest.json` | Resolved settings, backend, package versions, source hash and run status |
| `summary.csv` | Method and metric estimates with interval endpoints and repetition counts |
| `metrics.json` | `summary`, `repetition_metrics` and `paired_difference_from_pandora` (Pandora minus comparator) |
| `telemetry.csv` | Scored slots only, including service, timing, dispatch paths and per-block changes |
| `performance.png` | Throughput CDF, delay CCDF and intervention rates |
| `rep-{rep}/diagnostics.json` | Per-method dispatch and score bins, screening counts, offline packet counts, site summaries and per-site predictor evaluation for gated methods |
| `rep-{rep}/training-{seed}-{method}.json` | Training rounds, sample counts, losses, calibration margins and upload sizes |
| `rep-{rep}/seed-{seed}/site-{site}/` | Full NPZ episodes including warm-up, offline loss by packet size and, for gated methods, checkpoints and envelope logs |

A single repetition omits the `rep-{rep}/` directory. The CLI plots up to 20,000 scored site-slots per method using deterministic reservoir sampling. Intervention rates and all tabulated estimates use the full scored data.

## External episodes

Use `data.Episode.save` to write `site-{site}/train-*.npz` and one `site-{site}/calibration-*.npz` under a common root. Keep episode IDs unique within each site and maintain equal training horizons and compatible observation/action layouts across sites. Record proposals, projections and delivered commands separately. The training command reads only the training and calibration files.

```bash
pandora train --config configs/smoke.yaml --data runs/smoke/seed-0 --output runs/offline --seed 0
```

See [external integration](integration.md) for the control protocol and [validation](validation.md) for checks on a small run.
