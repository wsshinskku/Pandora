# Validation guide

Run these checks from a checkout installed with the `dev` dependencies. Use fresh output paths. The [CI workflow](../.github/workflows/) also runs lint, formatting, tests, a smoke experiment, the external-process example and a package build.

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
python -m pandora validate --config configs/paper.yaml
python -m pandora run --config configs/smoke.yaml --output runs/check --methods independent go-hp pandora
python examples/external_loop.py --run runs/check --output runs/check-audit.jsonl
python -m build
```

## What the checks cover

- **Geometry and dispatch.** Compare weighted projection against closed-form and independent constrained solutions. Test steering equalities, hard caps, neutral feasibility, anchor retention, verification failures and fallback.
- **Learning.** Check executed-action supervision, disjoint episode IDs, private training scales and adapters, sample-weighted aggregation, pooled updates, frozen shared parameters during adaptation and leave-one-out calibration.
- **Statistics.** Test warm-up exclusion, strict exceedance, tail direction, averaged repetition p99, rate denominators, first fallback causes, paired differences, tied risk scores and one-class AUROC.
- **Simulation.** Check packet conservation, queue expiry, offline drain accounting, proportional-fair service, steering persistence and alternative xApp behavior.
- **Integration.** Exercise trace pairing, checkpoint loading, changed deliveries, retries and final acknowledgements. The external-process example runs against the Python plant.

## Inspect a run

Check that `manifest.json` reports completion. For each method, the default smoke run has 2 sites × 1 seed × (90 − 30) slots = **120 scored site-slots**. A single repetition has no confidence interval. For Pandora, the unchanged, corrected and fallback shares sum to one. The first-cause shares sum to the fallback share.

To exercise pairing and the multi-repetition directory layout, repeat the smoke run with `--seeds 0 1 --repetitions 2` and a new output directory. Each method then contributes 240 scored site-slots per repetition. Two repetitions suffice to test the statistics code but provide little information about run-to-run variability.

These checks cover the Python implementation and its interfaces. They cannot establish the manuscript's radio performance, real-time feasibility on another host, or deployment safety. A high fallback share can reflect poor support, a large calibration margin or a missed deadline. Inspect the first-cause counts and calibration data before interpreting service metrics.

## Interpreting the analytical checks

A four-site local check with `configs/paper.yaml --seeds 0 --repetitions 1` exercised all three Pandora dispatch paths, 40 training rounds and 1,440 scored site-slots per method. In this synthetic run none of Independent, GO-HP or Pandora exceeded the slot threshold. This is useful for checking the pipeline but cannot establish a service advantage. More demanding traces and the external radio platform are needed for that comparison. The files under [assets](assets/) predate the current action layout.
