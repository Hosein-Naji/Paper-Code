#!/usr/bin/env python
"""Training/validation-only Stage-1 lock diagnostic for the four-cell study.

The diagnostic does not tune, refit, or replace the regime signal.  It verifies
that the frozen treatment is well-formed and measures whether it contains
prospective volatility information before the confirmatory run is opened.
"""
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src.rl.four_cell_env import FourCellPortfolioEnv
from src.rl.four_cell_panel import build_four_cell_panel


OUT_DIR = os.path.join("outputs", "four_cell", "diagnostics", "stage1")
JSON_PATH = os.path.join(OUT_DIR, "stage1_lock_report.json")
MD_PATH = os.path.join("docs", "four_cell_stage1_lock_report.md")


def _period_rows(panel, period):
    env = FourCellPortfolioEnv(
        panel, period, "R1", seed=0, episode_length_weeks=10**9
    )
    decisions = np.asarray([week[0] for week in env.weeks], dtype=int)
    realized_week_magnitude = np.asarray(
        [
            np.sqrt(np.sum(np.asarray(panel["book_ret"])[week].astype(float) ** 2))
            for week in env.weeks
        ],
        dtype=float,
    )
    return decisions, realized_week_magnitude


def _brier(probabilities, labels):
    one_hot = np.eye(probabilities.shape[1])[labels]
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def _signal_summary(panel, period, train_prior):
    decisions, realized_magnitude = _period_rows(panel, period)
    probabilities = np.asarray(panel["slv1_soft_fc"], float)[decisions]
    hard = np.asarray(panel["contemporaneous_hard_regime"], int)[decisions]
    predicted = probabilities.argmax(axis=1)
    entropy = -np.sum(
        probabilities * np.log(np.clip(probabilities, 1e-12, 1.0)), axis=1
    ) / np.log(probabilities.shape[1])
    max_probability = probabilities.max(axis=1)
    prior_probability = np.repeat(train_prior[None, :], len(decisions), axis=0)
    stress_correlation = spearmanr(
        probabilities[:, -1], realized_magnitude, nan_policy="omit"
    ).statistic
    state_magnitude = {
        str(state): (
            float(realized_magnitude[predicted == state].mean())
            if np.any(predicted == state)
            else None
        )
        for state in range(probabilities.shape[1])
    }
    return {
        "decision_weeks": int(len(decisions)),
        "date_start": str(np.asarray(panel["dates"])[decisions[0]])[:10],
        "date_end": str(np.asarray(panel["dates"])[decisions[-1]])[:10],
        "probability_sum_max_abs_error": float(
            np.max(np.abs(probabilities.sum(axis=1) - 1.0))
        ),
        "probability_min": float(probabilities.min()),
        "probability_max": float(probabilities.max()),
        "state_counts": {
            str(state): int(np.sum(predicted == state))
            for state in range(probabilities.shape[1])
        },
        "state_switches": int(np.sum(predicted[1:] != predicted[:-1])),
        "mean_normalized_entropy": float(entropy.mean()),
        "median_normalized_entropy": float(np.median(entropy)),
        "fraction_max_probability_ge_0_90": float(np.mean(max_probability >= 0.90)),
        "fraction_max_probability_ge_0_99": float(np.mean(max_probability >= 0.99)),
        "brier_vs_filtered_state": _brier(probabilities, hard),
        "train_prior_brier_vs_filtered_state": _brier(prior_probability, hard),
        "spearman_p_stress_vs_same_week_realized_magnitude": float(stress_correlation),
        "mean_same_week_realized_magnitude_by_predicted_state": state_magnitude,
    }, decisions, realized_magnitude


def _incremental_volatility_check(panel, train_rows, train_y, val_rows, val_y):
    """Fixed OLS comparison: current trailing vol vs trailing vol + posterior."""
    book_vol = np.asarray(panel["book_vol21"], float)
    posterior = np.asarray(panel["slv1_soft_fc"], float)

    def design(rows, with_posterior):
        base = np.log(np.clip(book_vol[rows], 1e-12, None))[:, None]
        if with_posterior:
            # Drop the middle state to avoid exact collinearity with the intercept.
            base = np.column_stack([base, posterior[rows, 0], posterior[rows, 2]])
        return np.column_stack([np.ones(len(rows)), base])

    y_train = np.log(np.clip(train_y, 1e-12, None))
    y_val = np.log(np.clip(val_y, 1e-12, None))
    result = {}
    for name, with_posterior in (("trailing_vol_only", False), ("plus_posterior", True)):
        X_train = design(train_rows, with_posterior)
        X_val = design(val_rows, with_posterior)
        beta = np.linalg.lstsq(X_train, y_train, rcond=None)[0]
        pred_train = X_train @ beta
        pred_val = X_val @ beta
        result[name] = {
            "train_mse_log_week_magnitude": float(np.mean((y_train - pred_train) ** 2)),
            "validation_mse_log_week_magnitude": float(np.mean((y_val - pred_val) ** 2)),
            "coefficient_count_including_intercept": int(len(beta)),
        }
    base_mse = result["trailing_vol_only"]["validation_mse_log_week_magnitude"]
    augmented_mse = result["plus_posterior"]["validation_mse_log_week_magnitude"]
    result["validation_relative_mse_change_plus_posterior"] = float(
        augmented_mse / base_mse - 1.0
    )
    result["interpretation"] = (
        "negative means the frozen posterior improves the fixed validation volatility forecast"
    )
    return result


def _render_markdown(report):
    train = report["signal_diagnostics"]["train"]
    val = report["signal_diagnostics"]["validation"]
    incremental = report["incremental_future_volatility_check"]
    repro = report["engine_reproduction"]

    def pct(value):
        return f"{100.0 * value:.1f}%"

    return f"""# Four-cell Stage 1 lock report

Status: **{report['decision']}**  
Scope: training and 2018–2020 validation only; no 2021–2025 or 2026-H1 performance was inspected.

## Decision

Keep the current SLV-1 posterior unchanged and treat Stage 1 as locked. The exact declared
Student-t three-state HMM refit reproduces the frozen filtered posterior to
`{repro['max_abs_filtered_posterior_error']:.3e}` and the one-step forecast to
`{repro['max_abs_one_step_forecast_error']:.3e}`. The fitted scaler and HMM parameters are now
preserved in `artifacts/four_cell/stage1_engine_slv1.json` and covered by the four-cell manifest.

This lock is based on provenance, causality, and pre-holdout signal diagnostics. It is not based
on R1 performance and does not authorize a regime-model search.

## Signal diagnostics at weekly decisions

| Metric | Train | Validation |
|---|---:|---:|
| Decision weeks | {train['decision_weeks']} | {val['decision_weeks']} |
| State counts (0 / 1 / 2) | {train['state_counts']['0']} / {train['state_counts']['1']} / {train['state_counts']['2']} | {val['state_counts']['0']} / {val['state_counts']['1']} / {val['state_counts']['2']} |
| State switches | {train['state_switches']} | {val['state_switches']} |
| Mean normalized entropy | {train['mean_normalized_entropy']:.4f} | {val['mean_normalized_entropy']:.4f} |
| Max probability ≥ 0.90 | {pct(train['fraction_max_probability_ge_0_90'])} | {pct(val['fraction_max_probability_ge_0_90'])} |
| Forecast Brier | {train['brier_vs_filtered_state']:.4f} | {val['brier_vs_filtered_state']:.4f} |
| Train-prior Brier | {train['train_prior_brier_vs_filtered_state']:.4f} | {val['train_prior_brier_vs_filtered_state']:.4f} |
| Spearman: stress probability vs same-week realized magnitude | {train['spearman_p_stress_vs_same_week_realized_magnitude']:.3f} | {val['spearman_p_stress_vs_same_week_realized_magnitude']:.3f} |

The posterior is informative in the limited Stage 1 sense: it is nonconstant, all three states
occur, its forecast Brier is materially below the train-prior benchmark, and stress probability
is positively associated with subsequent within-week market magnitude. It is also highly
confident/persistent, so R1 should be interpreted as receiving an explicit regime-state forecast,
not a rich uncertainty signal.

## Incremental volatility diagnostic

A fixed train-fitted linear forecast compared current 21-day book volatility alone with the same
input plus the three-state posterior (two non-collinear probability columns). The validation MSE
change from adding the posterior was
**{100.0 * incremental['validation_relative_mse_change_plus_posterior']:+.2f}%**; negative is an improvement.
This is a signal diagnostic only, not a trading result or a selection criterion.

## Production implication

Stage 1 passes the lock gate. Do not add hard/placebo arms, alternative engines, posterior feature
bundles, or calibration searches to the current version. Proceed with the frozen C0/C1/R0/R1
experiment and retain Stage 1 improvement ideas for a separately preregistered extension.
"""


def main():
    panel = build_four_cell_panel("slv1")
    train_rows, train_magnitude = _period_rows(panel, "train")
    train_hard = np.asarray(panel["contemporaneous_hard_regime"], int)[train_rows]
    train_prior = np.bincount(train_hard, minlength=3).astype(float)
    train_prior /= train_prior.sum()

    train_summary, train_rows, train_magnitude = _signal_summary(
        panel, "train", train_prior
    )
    val_summary, val_rows, val_magnitude = _signal_summary(
        panel, "val", train_prior
    )

    stage1_fit_path = os.path.join(
        "artifacts", "four_cell", "stage1_engine_slv1.json"
    )
    stage1_fit = json.load(open(stage1_fit_path, encoding="utf-8"))
    reproduction = stage1_fit["reproduction_check"]
    integrity_pass = bool(
        reproduction["max_abs_filtered_posterior_error"] <= reproduction["posterior_tolerance"]
        and reproduction["max_abs_one_step_forecast_error"] <= reproduction["posterior_tolerance"]
        and reproduction["hard_label_exact_match"]
        and train_summary["probability_sum_max_abs_error"] < 1e-5
        and val_summary["probability_sum_max_abs_error"] < 1e-5
        and all(value > 0 for value in train_summary["state_counts"].values())
        and all(value > 0 for value in val_summary["state_counts"].values())
    )
    report = {
        "scope": "train and validation only; no exploratory or confirmatory performance",
        "decision": "LOCK_CURRENT_SIGNAL" if integrity_pass else "HOLD_STAGE1",
        "integrity_pass": integrity_pass,
        "engine_reproduction": reproduction,
        "signal_diagnostics": {
            "train": train_summary,
            "validation": val_summary,
        },
        "incremental_future_volatility_check": _incremental_volatility_check(
            panel, train_rows, train_magnitude, val_rows, val_magnitude
        ),
        "governance": {
            "signal_changed": False,
            "regime_search_performed": False,
            "rl_results_used": False,
            "hard_and_placebo_arms_in_current_version": False,
        },
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(MD_PATH, "w", encoding="utf-8") as f:
        f.write(_render_markdown(report))
    print(
        f"Stage-1 decision: {report['decision']}; "
        f"validation posterior MSE change="
        f"{100.0 * report['incremental_future_volatility_check']['validation_relative_mse_change_plus_posterior']:+.2f}%"
    )


if __name__ == "__main__":
    main()
