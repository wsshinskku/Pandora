"""Checks for the manuscript's units of observation and pairing."""

import numpy as np
import pytest

from pandora.actions import ActionSpace
from pandora.metrics import (
    block_changes,
    bootstrap_mean,
    dispatch_diagnostics,
    paired_difference,
    prediction_metrics,
    repetition_metrics,
    summarize_repetitions,
)


def slot(index, site=0):
    return {
        "site": site,
        "slot": index,
        "throughput_mbps": index + site * 100,
        "delay_ms": index + site * 100,
        "loss_ratio": 0.0,
        "violation_ratio": 0.10 if index % 2 else 0.15,
        "violation_ratio_excl_structural": 0.10,
        "fairness": 0.9,
        "dispatch_ms": index,
        "refresh_ms": 20 if index == 1 else 0,
        "path": "fallback" if index == 3 else "unchanged",
        "reason": "output-risk" if index == 3 else "accepted",
    }


def test_pooled_site_slots_exclude_warmup_and_strict_exceedance():
    rows = [dict(slot(5000), scored=False)]
    rows.extend(slot(i, site) for site in range(2) for i in range(1, 11))
    result = repetition_metrics(rows, 0.10)
    assert result["slots"] == 20
    assert result["throughput_b10_mbps"] == 1.5
    assert result["delay_w10_ms"] == 109.5
    assert result["exceedance_probability"] == 0.5
    assert result["exceedance_excl_structural"] == 0
    assert result["violation_ratio"] == pytest.approx(0.125)
    assert result["refresh_ms"] == result["refresh_p99_ms"] == 20
    assert result["dispatch_ms"] == 5.5
    assert result["dispatch_p99_ms"] == 10
    assert result["amortized_ms"] == 7.5
    assert result["fallback"] == result["fallback_risk"] == 0.1
    assert sum(result[k] for k in ("unchanged", "corrected", "fallback")) == 1


def test_first_causes_are_disjoint_and_denominator_is_all_scored_slots():
    causes = [
        "unsupported-proposal",
        "envelope-unavailable",
        "output-unsupported",
        "output-risk",
        "solver-deadline-failure",
        "delivery-failure",
    ]
    rows = [dict(slot(i), path="fallback", reason=reason) for i, reason in enumerate(causes, 5)]
    rows += [dict(slot(2), path="corrected"), slot(4)]
    result = repetition_metrics(rows, 0.10)
    assert result["fallback_input"] == result["fallback_solver"] == 1 / 8
    assert result["fallback_delivery"] == result["corrected"] == 1 / 8
    assert result["fallback"] == sum(v for k, v in result.items() if k.startswith("fallback_"))
    assert "refresh_ms" not in result
    assert result["amortized_ms"] == result["dispatch_ms"]


def test_tied_ranks_closed_top_bin_and_training_normalized_kpis():
    actual = np.zeros((4, 5))
    actual[:, 3] = [0, 0.10, 0.15, 0.20]
    pred = actual + 2
    p = np.array([[0.0], [0.5], [0.5], [1.0]])
    result = prediction_metrics(actual, pred, p, 0.10, bins=2, kpi_scale=[1, 2, 4, 2, 1])
    assert result["risk_auroc"] == 0.875
    assert result["risk_brier"] == 0.125
    assert result["risk_ece"] == pytest.approx(0)
    np.testing.assert_allclose(result["kpi_mae_standardized"], [2, 1, 0.5, 1, 2])
    with pytest.raises(ValueError, match="probabilities"):
        prediction_metrics(actual, pred, p + 1, 0.10)
    with pytest.raises(ValueError, match="standard deviations"):
        prediction_metrics(actual, pred, p, 0.10, kpi_scale=np.zeros(5))
    assert prediction_metrics(actual, pred, p, 0.5)["risk_auroc"] is None


def test_bootstrap_uses_paired_repetitions_not_slots_and_counts_strict_wins():
    data = {
        "pandora": {
            0: {"slots": 10, "throughput_b10_mbps": 11, "delay_w10_ms": 20, "refresh_ms": 3},
            1: {"slots": 10, "throughput_b10_mbps": 71, "delay_w10_ms": 80, "refresh_ms": 6},
        },
        "go-hp": {
            1: {"slots": 10, "throughput_b10_mbps": 70, "delay_w10_ms": 80},
            0: {"slots": 10, "throughput_b10_mbps": 10, "delay_w10_ms": 25},
        },
    }
    summary, differences = summarize_repetitions(data, np.random.default_rng(7))
    assert summary["pandora"]["delay_w10_ms"]["mean"] == 50
    assert differences["go-hp"]["throughput_b10_mbps"] == {
        "mean": 1.0,
        "ci95": [1.0, 1.0],
        "wins": 2,
        "repetitions": 2,
    }
    assert differences["go-hp"]["delay_w10_ms"]["mean"] == -2.5
    assert differences["go-hp"]["delay_w10_ms"]["wins"] == 1
    assert "refresh_ms" not in differences["go-hp"]
    del data["go-hp"][1]
    with pytest.raises(ValueError, match="identical repetition IDs"):
        summarize_repetitions(data, np.random.default_rng(1))


def test_rates_pool_denominators_but_p99_is_average_over_repetitions():
    data = {
        "go-hp": {
            0: {"slots": 1, "fallback": 1.0, "dispatch_p99_ms": 100},
            1: {"slots": 9, "fallback": 0.0, "dispatch_p99_ms": 10},
        }
    }
    summary, paired = summarize_repetitions(data, np.random.default_rng(2))
    assert paired == {}
    assert summary["go-hp"]["fallback"]["mean"] == 0.1
    assert summary["go-hp"]["dispatch_p99_ms"]["mean"] == 55
    del data["go-hp"][0]
    summary, _ = summarize_repetitions(data, np.random.default_rng(2))
    assert summary["go-hp"]["fallback"]["ci95"] is None


def test_no_silent_empty_or_pooled_methods():
    with pytest.raises(ValueError, match="No scored"):
        repetition_metrics([dict(slot(1), scored=False)], 0.1)
    with pytest.raises(ValueError, match="single method"):
        repetition_metrics([dict(slot(1), method="a"), dict(slot(2), method="b")], 0.1)


def test_legacy_seed_helpers_preserve_direction_and_metadata():
    rng = np.random.default_rng(99)
    assert bootstrap_mean([4], rng) == {"mean": 4.0, "ci95": None, "seeds": 1}
    assert paired_difference({1: 2, 2: 3}, {1: 3, 2: 4}, rng)["mean"] == 1


def test_route_deltas_distinguish_projection_from_delivery():
    space = ActionSpace(4, 2)
    proposal = space.neutral()
    selected = proposal.copy()
    selected[0] += 0.25
    executed = proposal.copy()
    executed[-1] += 0.125
    changes = block_changes(space, proposal, selected, executed, 1e-6)
    assert changes["rho_proj_delta"] == pytest.approx(0.25**2 / 4)
    assert changes["rho_exec_delta"] == 0.0
    assert not changes["rho_changed"]
    assert changes["omega_exec_delta"] == pytest.approx(0.125**2 / 3)
    assert changes["omega_changed"]
    unchanged = block_changes(space, proposal, proposal, proposal, 1e-6)
    rows = [
        {**slot(1), "path": "corrected", "adjusted_risk": 0.04, **changes},
        {**slot(2), "adjusted_risk": 0.03, **unchanged},
        {**slot(3), "adjusted_risk": None, **unchanged},
    ]
    result = dispatch_diagnostics(rows, 0.10)
    assert result["routes"]["learned"]["blocks"]["omega"]["changed"] == 0.5
    assert result["routes"]["learned"]["blocks"]["rho"]["proj_delta"] == 0.25**2 / 8
    assert result["routes"]["fallback"]["blocks"]["rho"]["proj_delta"] == 0.0


def test_score_bin_boundaries_with_ungated_and_fallback_routes():
    rows = [
        dict(slot(i), path="unchanged", adjusted_risk=p)
        for i, p in enumerate([0.0, 0.025, 0.05, 0.075, 0.1])
    ]
    rows.append(dict(slot(3), adjusted_risk=0.4))  # rejected proposal
    rows.append(dict(slot(4), adjusted_risk=None))  # ungated
    rows.append(dict(slot(5), adjusted_risk=0.2, scored=False))
    result = dispatch_diagnostics(rows, 0.10)
    assert result["slots"] == 7
    assert [b["slots"] for b in result["score_bins"]] == [1, 1, 1, 2]
    assert [b["exceedances"] for b in result["score_bins"]] == [1, 0, 1, 1]
    assert result["routes"]["fallback"]["slots"] == 1
    assert result["routes"]["ungated"]["slots"] == 1
    assert result["routes"]["learned"]["exceedance_probability"] == 0.6
    assert dispatch_diagnostics(rows[:1], 0.10)["score_bins"][-1]["exceedance_probability"] is None
    with pytest.raises(ValueError, match="Accepted"):
        dispatch_diagnostics(rows, 0.10, 0.05)
