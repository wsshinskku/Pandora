"""Site-slot metrics and paired repetition-level inference for the TNSM protocol."""

from collections import Counter

import numpy as np
from scipy.stats import rankdata

_KPIS = ("throughput_mbps", "delay_ms", "loss_ratio", "violation_ratio", "fairness")
_FIRST_CAUSE = {
    "unsupported-proposal": "fallback_input",
    "envelope-unavailable": "fallback_envelope",
    "output-unsupported": "fallback_support",
    "output-risk": "fallback_risk",
    "solver-deadline-failure": "fallback_solver",
    "delivery-failure": "fallback_delivery",
}
# Each rate below has all scored slots as denominator (fixed users per site).
_SLOT_RATES = {
    "violation_ratio",
    "exceedance_probability",
    "exceedance_excl_structural",
    "intervention",
    "fallback",
    "unchanged",
    "corrected",
    "supported",
    "deadline_missed",
    *_FIRST_CAUSE.values(),
    "fallback_other",
}
_HIGHER_BETTER = {
    "throughput_mbps",
    "throughput_top10_mbps",
    "throughput_bottom10_mbps",
    "throughput_b10_mbps",
    "fairness",
    "supported",
}
_LOWER_BETTER = {
    "delay_ms",
    "delay_top10_ms",
    "delay_bottom10_ms",
    "delay_w10_ms",
    "loss_ratio",
    "offline_loss_ratio",
    "violation_ratio",
    "exceedance_probability",
    "exceedance_excl_structural",
    "fallback",
    "dispatch_ms",
    "dispatch_p99_ms",
    "refresh_ms",
    "refresh_p99_ms",
    "amortized_ms",
    "deadline_missed",
}


def tail_mean(values, highest=False, fraction=0.1):
    x = np.sort(np.asarray(values, dtype=float))
    if not len(x) or not 0 < fraction <= 1:
        raise ValueError("Expected a nonempty sample and fraction in (0, 1]")
    count = max(1, int(np.ceil(len(x) * fraction)))
    return float(x[-count:].mean() if highest else x[:count].mean())


def _kpis(values):
    y = np.asarray(values)
    if y.ndim != 2 or not len(y) or y.shape[1] != len(_KPIS) or not np.isfinite(y).all():
        raise ValueError("Expected a nonempty finite matrix with five KPI columns")
    return y


def episode_metrics(kpis, epsilon):
    """Compute tails over the supplied scored slots, retaining the legacy metric keys."""
    y = _kpis(kpis)
    b10 = tail_mean(y[:, 0])
    w10 = tail_mean(y[:, 1], highest=True)
    return {
        "throughput_mbps": float(y[:, 0].mean()),
        "throughput_top10_mbps": tail_mean(y[:, 0], highest=True),
        "throughput_bottom10_mbps": b10,
        "throughput_b10_mbps": b10,
        "delay_ms": float(y[:, 1].mean()),
        "delay_top10_ms": tail_mean(y[:, 1]),
        "delay_bottom10_ms": w10,
        "delay_w10_ms": w10,
        "loss_ratio": float(y[:, 2].mean()),
        "violation_ratio": float(y[:, 3].mean()),
        "fairness": float(y[:, 4].mean()),
        "exceedance_probability": float((y[:, 3] > epsilon).mean()),
    }


def prediction_metrics(actual, predicted, probability, epsilon, bins=10, *, kpi_scale=None):
    """Score raw probabilities on held-out outcomes. Scales must come from training."""
    y, pred = _kpis(actual), _kpis(predicted)
    p = np.asarray(probability, dtype=float)
    if p.ndim == 2 and p.shape[1] == 1:
        p = p[:, 0]
    if y.shape != pred.shape or p.shape != (len(y),):
        raise ValueError("Expected one KPI vector and one risk probability per record")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected probabilities in [0, 1]")
    if not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer")
    labels = y[:, 3] > epsilon
    positive = int(labels.sum())
    negative = len(labels) - positive
    auc = None
    if positive and negative:
        ranks = rankdata(p, method="average")
        auc = float((ranks[labels].sum() - positive * (positive + 1) / 2) / (positive * negative))
    # Summing signed residuals per bin before taking absolute values weights by bin size.
    bucket = np.minimum((p * bins).astype(int), bins - 1)
    gap = np.bincount(bucket, weights=p - labels)
    errors = np.abs(y.astype(float) - pred)
    metrics = {
        "kpi_mae": errors.mean(axis=0).tolist(),
        "risk_auroc": auc,
        "risk_brier": float(np.mean((p - labels) ** 2)),
        "risk_ece": float(np.abs(gap).sum() / len(p)),
    }
    if kpi_scale is not None:
        scale = np.asarray(kpi_scale, dtype=float)
        if (
            scale.shape not in ((y.shape[1],), y.shape)
            or not np.isfinite(scale).all()
            or np.any(scale <= 0)
        ):
            raise ValueError("Expected positive training-set standard deviations for all KPIs")
        metrics["kpi_mae_standardized"] = (errors / scale).mean(axis=0).tolist()
    return metrics


_BLOCKS = ("rho", "nu", "omega")


def block_changes(space, proposal, projected, executed, tol):
    """Unweighted normalized squared displacements, with unit ranges for all controls."""
    actions = np.asarray([proposal, projected, executed], dtype=float)
    if actions.shape != (3, space.dim) or not np.isfinite(actions).all() or tol < 0:
        raise ValueError("Expected three finite command vectors and a nonnegative tolerance")
    projected_delta, executed_delta = actions[1:] - actions[0]
    result = {}
    for name, sl in zip(_BLOCKS, space.blocks):
        p, e = projected_delta[sl], executed_delta[sl]
        result[f"{name}_proj_delta"] = float(p @ p / len(p))
        result[f"{name}_exec_delta"] = float(e @ e / len(e))
        result[f"{name}_changed"] = bool(np.any(np.abs(e) > tol))
    return result


def dispatch_diagnostics(rows, epsilon, kappa=0.10):
    """Count accepted scores, fallback and ungated dispatch separately.

    Score bins are left-closed and the last includes the cutoff. Each route's
    block means and shares use all its slots, including unchanged proposals.
    """
    rows = [r for r in rows if r.get("scored", True)]
    if not rows or not 0 < kappa <= 1:
        raise ValueError("Expected scored rows and kappa in (0, 1]")
    violations = np.asarray([r["violation_ratio"] for r in rows], dtype=float)
    if not np.isfinite(violations).all():
        raise ValueError("Expected finite violation ratios")
    exceed = violations > epsilon
    fallback = np.array(
        [r.get("path") == "fallback" or r.get("fallback", False) for r in rows], dtype=bool
    )
    has_score = np.array([r.get("adjusted_risk") is not None for r in rows])
    learned = ~fallback & has_score
    scores = np.array(
        [r["adjusted_risk"] for r, accept in zip(rows, learned) if accept], dtype=float
    )
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > kappa + 1e-10)):
        raise ValueError("Accepted scores must lie within the risk threshold")

    def counts(flags):
        hits = int(flags.sum())
        return {
            "slots": len(flags),
            "exceedances": hits,
            "exceedance_probability": hits / len(flags) if len(flags) else None,
        }

    edges = np.round(np.linspace(0, kappa, 5), 15)
    bucket = np.searchsorted(edges[1:-1], scores, side="right")
    accepted = exceed[learned]
    score_bins = [
        {"lower": float(lo), "upper": float(hi), **counts(accepted[bucket == i])}
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]))
    ]
    routes = {}
    for name, mask in (
        ("learned", learned),
        ("fallback", fallback),
        ("ungated", ~fallback & ~has_score),
    ):
        routes[name] = counts(exceed[mask])
        if mask.any() and "rho_proj_delta" in rows[0]:
            subset = [r for r, keep in zip(rows, mask) if keep]
            routes[name]["blocks"] = {
                block: {
                    key: float(np.mean([r[f"{block}_{key}"] for r in subset]))
                    for key in ("proj_delta", "exec_delta", "changed")
                }
                for block in _BLOCKS
            }
    return {**counts(exceed), "routes": routes, "score_bins": score_bins}


def repetition_metrics(rows, epsilon):
    """Pool one method's numeric telemetry across sites and seeds before taking tails.

    Use one row per site-slot. Callers can pre-filter the warm-up or include a
    boolean scored flag. Absent optional telemetry does not count as zero.
    """
    rows = [row for row in rows if row.get("scored", True)]
    if not rows:
        raise ValueError("No scored site-slots")
    for field in ("method", "repetition"):
        if any(row.get(field) != rows[0].get(field) for row in rows):
            raise ValueError(f"Expected a single {field}")
    kpis = [[row[name] for name in _KPIS] for row in rows]
    result = episode_metrics(kpis, epsilon)
    result["slots"] = len(rows)

    def present(name):
        return rows[0].get(name) is not None

    def column(name):
        values = np.asarray([row[name] for row in rows], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite telemetry for {name}")
        return values

    for name in (
        "intervention",
        "fallback",
        "projection_distance",
        "normalized_distance",
        "supported",
        "deadline_missed",
    ):
        if present(name):
            result[name] = float(column(name).mean())
    if present("violation_ratio_excl_structural"):
        ratio = column("violation_ratio_excl_structural")
        result["exceedance_excl_structural"] = float((ratio > epsilon).mean())
    if present("path"):
        paths = Counter(row["path"] for row in rows)
        if paths.keys() - {"unchanged", "corrected", "fallback"}:
            raise ValueError("Unexpected dispatch path")
        for path in ("unchanged", "corrected", "fallback"):
            result[path] = paths[path] / len(rows)
        causes = Counter(
            _FIRST_CAUSE.get(row.get("reason"), "fallback_other")
            for row in rows
            if row["path"] == "fallback"
        )
        for name in (*_FIRST_CAUSE.values(), "fallback_other"):
            result[name] = causes[name] / len(rows)
    if present("dispatch_ms"):
        dispatch = column("dispatch_ms")
        result["dispatch_ms"] = float(dispatch.mean())
        result["dispatch_p99_ms"] = float(np.quantile(dispatch, 0.99))
        # An absent refresh costs zero. Refresh percentiles condition on actual refreshes.
        refresh = column("refresh_ms") if present("refresh_ms") else np.zeros(len(rows))
        result["amortized_ms"] = float((dispatch + refresh).mean())
        calls = refresh[refresh > 0]
        if len(calls):
            result["refresh_ms"] = float(calls.mean())
            result["refresh_p99_ms"] = float(np.quantile(calls, 0.99))
    return result


def _estimate(values, indices, weights=None):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Bootstrap requires finite observations")
    mean = float(np.average(values, weights=weights))
    interval = None
    if indices is not None:
        samples = np.average(
            values[indices], axis=1, weights=None if weights is None else weights[indices]
        )
        interval = np.quantile(samples, [0.025, 0.975]).tolist()
    return {"mean": mean, "ci95": interval}


def _draws(count, rng, resamples):
    if count < 1 or resamples < 1:
        raise ValueError("Expected at least one observation and a positive bootstrap sample count")
    return rng.integers(count, size=(resamples, count)) if count > 1 else None


def summarize_repetitions(rep_metrics, rng, resamples=10000, reference="pandora"):
    """Return summaries and reference-minus-comparator paired differences.

    Input is method -> repetition ID -> flat numeric metrics. Draw the same
    repetition IDs for each method and metric. All rates are fractions.
    """
    if not rep_metrics:
        raise ValueError("Expected at least one method")
    ids = sorted(next(iter(rep_metrics.values())))
    indices = _draws(len(ids), rng, resamples)
    summary, columns = {}, {}
    for method, records in rep_metrics.items():
        if sorted(records) != ids:
            raise ValueError("Paired comparison requires identical repetition IDs")
        # Some methods never refresh, or never provide support diagnostics.
        names = set.intersection(*(set(r) for r in records.values()))
        data = {
            name: np.array([records[i][name] for i in ids], dtype=float) for name in sorted(names)
        }
        columns[method] = data
        summary[method] = {}
        slots = data.get("slots")
        if slots is not None:
            if not np.isfinite(slots).all() or np.any(slots <= 0):
                raise ValueError("Expected positive scored slot counts")
            if np.all(slots == slots[0]):
                slots = None
        for name, values in data.items():
            weights = slots if name in _SLOT_RATES else None
            summary[method][name] = {
                **_estimate(values, indices, weights),
                "repetitions": len(ids),
            }
    differences = {}
    if reference in columns:
        base = columns[reference]
        for method, data in columns.items():
            if method == reference:
                continue
            differences[method] = {}
            for name in sorted((base.keys() & data.keys()) - {"slots"}):
                delta = base[name] - data[name]
                entry = {**_estimate(delta, indices), "repetitions": len(ids)}
                if name in _HIGHER_BETTER:
                    entry["wins"] = int((delta > 0).sum())
                elif name in _LOWER_BETTER:
                    entry["wins"] = int((delta < 0).sum())
                differences[method][name] = entry
    return summary, differences


def bootstrap_mean(values, rng, resamples=10000):
    """Legacy seed summary. TNSM experiments use summarize_repetitions instead."""
    indices = _draws(len(values), rng, resamples)
    return {**_estimate(values, indices), "seeds": len(values)}


def paired_difference(reference, variant, rng, resamples=10000):
    """Legacy variant-minus-reference summary for paired seed IDs."""
    if set(reference) != set(variant):
        raise ValueError("Paired comparison requires identical seed IDs")
    seeds = sorted(reference)
    return bootstrap_mean([variant[s] - reference[s] for s in seeds], rng, resamples)
