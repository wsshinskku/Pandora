# TNSM manuscript to code

The implementation follows the operating-envelope formulation in Sections III–V. Paths in the table are relative to [src/pandora](../src/pandora/). The numerical settings below refer to [paper.yaml](../configs/paper.yaml).

| Manuscript | Implementation | What to inspect |
|---|---|---|
| III-A/B, observations and commands | `simulator.Telemetry.vector`, `xapps.ReferenceXApps`, `actions.ActionSpace` | For 20 UEs and two cells, 265 observation features plus 20 demand weights, 40 steering shares and three slice priorities give 328 predictor inputs. Both xApp families use the same layout. |
| III-C, Eqs. (6)–(8) | `actions.ActionSpace.weights`, `contracts.Envelope.project` | Unit bounds, a steering simplex per UE, mean demand ≤ 0.9 and total priority ≤ 2.7. Each block weight is divided by its dimension. Feasible commands pass unchanged. OSQP uses a 4,000-iteration limit and a tolerance of 10⁻⁶. |
| III-D, service risk | `simulator.AnalyticalRAN`, `metrics.episode_metrics` | A UE counts once if its throughput or delay misses its target. Exceedance requires a violation fraction strictly above `epsilon`. |
| IV-A/B, supervision and learning | `data.Episode.features`, `learning.ImpactModel`, `learning.federated_average` | Train on observations and executed commands. Sample-weighted updates include the 256–128 trunk and both heads. The residual 128–32–128 adapter and training statistics remain local. |
| IV-C, support and risk | `calibration.RiskCalibrator` | Use training scales and block-normalized distances. Fit the 95th percentile of leave-one-out distances and the nonnegative 90th-percentile residual margin on calibration data. The default adjusted-risk cutoff is 0.10. |
| IV-D/E, Algorithm 1 | `synthesis.candidate_actions`, `synthesis.EnvelopeSynthesizer`, `contracts.Envelope.sample` | Repair and deduplicate 32 anchors, 48 coupling-directed perturbations and 48 block perturbations. Require 16 survivors. Anchor the 5th/95th percentile box and the 95th percentile coupling limits at the closest passing candidate. Verify 32 hit-and-run samples per attempt, with up to three half-size shrinks toward the anchor. |
| Algorithm 2 | `controller.PandoraController`, `integration.JsonlSession` | Check proposal support and envelope version, project as needed, then check current output support and risk. Recheck changed deliveries. A failed delivery or rejected read-back triggers a neutral retry. |
| V, evaluation | `experiment.run_experiment`, `metrics.repetition_metrics`, `metrics.summarize_repetitions` | Pair traces, pool scored site-slots within each repetition and bootstrap paired repetitions. See the [protocol and output guide](reproducibility.md). |

## Matched comparisons

The coupling template has two cell, three slice and six slice–cell rows with respective caps of 0.65, 0.65 and 1.10. GO-HP uses the static hard region with Pandora's input and output checks. Pandora adapts the bounds and coupling levels every 30 slots. Removing fitted row families preserves directed sampling, static candidate repair and the fallback limits. The fallback envelope intersects the static hard region with a radius-0.15 box around neutral.

Per-slot repair screens fresh candidates on each supported proposal. The static-envelope ablation freezes the fitted region after calibration. Budgeted selectors limit optional corrections while preserving mandatory fallback. The learning comparisons include local-only, shared-only and centralized pooled updates. `learning.adapt_site` fits a fresh private adapter with frozen shared parameters. The four-site configuration does not supply a fifth-site trace.

The reference comparators use fixed settings. The runner omits the paper's hyperparameter search.

- `scheduler-inspired` selects the largest deficit with cyclic tie-breaking and holds the other two command blocks at their previous values. `qacm-inspired` uses a proportional-fair service proxy and at most 32 coordinate trials.
- `frl-adapted` learns a 256–128 resource actor through a frozen local one-step critic, using normalized throughput, union-SLA violations and RMS resource change. It averages the actor weights by sample count.
- `safeslice-adapted` uses a local cost predictor to compare the original allocation and ±0.10 resource changes. It adds normalized predicted delay and exceedance probability. Both resource-only adaptations retain the common steering and priority proposals subject to the hard-domain constraints.
- The older names `scheduler-reference`, `qos-reference` and `pandora-no-calibration` select the scheduler, QACM and zero-margin variants respectively. `static` uses the fixed fallback envelope. `pandora-static` freezes a fitted envelope.

## Simulation boundary

`AnalyticalRAN` approximates packet routing, FIFO delay and proportional-fair scheduling in batches of up to 100 ms. The default channel generator uses synthetic links. Importing SINR changes capacity inputs only. The repository omits the paper's ns-3/ns-O-RAN callbacks, QuaDRiGa traces, PHY retransmissions and packet-level reordering measurements. The [external interface](integration.md) requires a separate platform to supply those measurements.
