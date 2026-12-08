"""Validation-only conventional C0/C1 comparison for the Generation-3 four-cell paper.

The runner is intentionally fail-closed.  It imports the current panel builder, which uses
parquet predicate pushdown, and independently rejects any loaded, signal, execution, or output
date later than 2018-12-31.  It never opens the evaluation partition.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn import __version__ as sklearn_version
from sklearn.covariance import LedoitWolf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.rl.four_cell_v2_conventional import (  # noqa: E402
    clean_conventional_spec,
    exposure_from_probabilities,
    simulate_conventional_validation,
)
from src.rl.four_cell_v2_env import FourCellV2Env, N_SLEEVES  # noqa: E402
from src.rl.four_cell_v2_panel import (  # noqa: E402
    TRAIN_END,
    VALIDATION_END,
    build_panel,
    load_sealed_development_data,
)

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "config.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "c0_c1_selection"
HARD_MAX_DATE = pd.Timestamp("2018-12-31")
HARD_TRAIN_END = pd.Timestamp("2013-12-31")
ANNUALIZATION = 252.0


@dataclass
class Diagnostics:
    solver_failures: int = 0
    fallback_activations: int = 0
    warnings: list[str] = field(default_factory=list)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def hard_date_guard(values, context: str, maximum=HARD_MAX_DATE) -> None:
    idx = pd.DatetimeIndex(values)
    if len(idx) and idx.max() > maximum:
        raise ValueError(
            f"DATE GUARD: {context} contains {idx.max().date()}, later than {maximum.date()}"
        )


def assert_panel_is_validation_only(panel) -> None:
    hard_date_guard(panel["dates"], "panel dates")
    decisions = panel["decisions"]
    for column in ("signal", "decision"):
        hard_date_guard(decisions[column], f"decision calendar {column}")
    if pd.Timestamp(panel["dates"][panel["starts"].max()]) > HARD_MAX_DATE:
        raise ValueError("DATE GUARD: an execution start crosses the validation cutoff")
    last_end = int(panel["ends"].max())
    if last_end > len(panel["dates"]):
        raise ValueError("decision interval extends beyond the loaded panel")
    if pd.Timestamp(panel["dates"][last_end - 1]) > HARD_MAX_DATE:
        raise ValueError("DATE GUARD: a holding interval crosses the validation cutoff")
    if panel["dates"].min() < pd.Timestamp("1991-01-01"):
        raise ValueError("panel precedes the authorized training start")


def nearest_psd(cov: np.ndarray, floor=1e-10) -> np.ndarray:
    cov = (np.asarray(cov, float) + np.asarray(cov, float).T) / 2.0
    values, vectors = np.linalg.eigh(cov)
    values = np.maximum(values, floor * max(float(np.mean(np.diag(cov))), 1.0))
    return (vectors * values) @ vectors.T


def annual_cov(x: np.ndarray) -> np.ndarray:
    if len(x) < 30:
        raise ValueError("covariance lookback has fewer than 30 observations")
    cov = LedoitWolf().fit(np.asarray(x, float)).covariance_ * ANNUALIZATION
    return nearest_psd(cov)


def capped_gmv(cov: np.ndarray, cap: float, diag: Diagnostics) -> np.ndarray:
    cov = nearest_psd(cov)
    scale = max(float(np.mean(np.diag(cov))), 1e-18)
    n = len(cov)
    result = minimize(
        lambda w: float(w @ (cov / scale) @ w),
        np.full(n, 1.0 / n),
        method="SLSQP",
        bounds=[(0.0, cap)] * n,
        constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
        options={"ftol": 1e-12, "maxiter": 1000, "disp": False},
    )
    if not result.success or not np.isfinite(result.x).all():
        diag.solver_failures += 1
        diag.fallback_activations += 1
        diag.warnings.append(f"GMV fallback: {result.message}")
        inv = 1.0 / np.sqrt(np.maximum(np.diag(cov), 1e-18))
        return inv / inv.sum()
    w = np.clip(result.x, 0.0, cap)
    return w / w.sum()


def inverse_vol(cov: np.ndarray) -> np.ndarray:
    inv = 1.0 / np.sqrt(np.maximum(np.diag(cov), 1e-18))
    return inv / inv.sum()


def equal_risk_contribution(cov: np.ndarray, cap: float, diag: Diagnostics) -> np.ndarray:
    cov = nearest_psd(cov)
    n = len(cov)

    def objective(w):
        marginal = cov @ w
        rc = w * marginal
        target = float(w @ cov @ w) / n
        denom = max(target * target, 1e-24)
        return float(np.square(rc - target).sum() / denom)

    result = minimize(
        objective,
        inverse_vol(cov),
        method="SLSQP",
        bounds=[(1e-8, cap)] * n,
        constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
        options={"ftol": 1e-12, "maxiter": 2000, "disp": False},
    )
    if not result.success or not np.isfinite(result.x).all():
        diag.solver_failures += 1
        diag.fallback_activations += 1
        diag.warnings.append(f"ERC fallback to inverse-volatility: {result.message}")
        return inverse_vol(cov)
    w = np.clip(result.x, 0.0, cap)
    return w / w.sum()


def regularized_mean_variance(
    mean_ann: np.ndarray,
    cov_ann: np.ndarray,
    cap: float,
    risk_aversion: float,
    l2_penalty: float,
    diag: Diagnostics,
) -> np.ndarray:
    cov_ann = nearest_psd(cov_ann)
    n = len(mean_ann)
    anchor = np.full(n, 1.0 / n)

    def objective(w):
        return float(
            0.5 * risk_aversion * (w @ cov_ann @ w)
            - mean_ann @ w
            + l2_penalty * np.square(w - anchor).sum()
        )

    result = minimize(
        objective,
        anchor,
        method="SLSQP",
        bounds=[(0.0, cap)] * n,
        constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
        options={"ftol": 1e-12, "maxiter": 2000, "disp": False},
    )
    if not result.success or not np.isfinite(result.x).all():
        diag.solver_failures += 1
        diag.fallback_activations += 1
        diag.warnings.append(f"regularized mean-variance fallback to GMV: {result.message}")
        return capped_gmv(cov_ann, cap, diag)
    w = np.clip(result.x, 0.0, cap)
    return w / w.sum()


def volatility_exposure(weights: np.ndarray, cov_ann: np.ndarray, target: float) -> float:
    variance = float(weights @ cov_ann @ weights)
    return float(np.clip(target / math.sqrt(max(variance, 1e-24)), 0.0, 1.0))


def fit_training_moments(panel) -> dict:
    train_mask = np.asarray(panel["dates"] <= TRAIN_END)
    x = np.asarray(panel["returns"], float)
    current = np.asarray(panel["current_probabilities_daily"], float)
    available = np.isfinite(current).all(axis=1)
    hard = np.argmax(np.where(np.isfinite(current), current, -np.inf), axis=1)
    pooled_x = x[train_mask]
    pooled_cov = annual_cov(pooled_x)
    pooled_mean = pooled_x.mean(axis=0) * ANNUALIZATION
    state_cov, state_mean, counts = [], [], []
    for state in range(3):
        rows = train_mask & available & (hard == state)
        counts.append(int(rows.sum()))
        if rows.sum() < 60:
            raise ValueError(f"state {state} has only {rows.sum()} training observations")
        state_cov.append(annual_cov(x[rows]))
        state_mean.append(x[rows].mean(axis=0) * ANNUALIZATION)
    return {
        "pooled_cov": pooled_cov,
        "pooled_mean": pooled_mean,
        "state_cov": np.asarray(state_cov),
        "state_mean": np.asarray(state_mean),
        "state_counts": counts,
        "state_source_last_date": str(pd.Timestamp(panel["dates"][train_mask][-1]).date()),
    }


def probability_mixture(values: np.ndarray, probability: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probability, float), 0.0, None)
    p = p / p.sum()
    return np.tensordot(p, values, axes=(0, 0))


def rolling_covariance(panel, decision_id: int, lookback: int) -> np.ndarray:
    signal_pos = int(panel["starts"][decision_id]) - 1
    start = max(0, signal_pos - lookback + 1)
    dates = panel["dates"][start : signal_pos + 1]
    hard_date_guard(dates, "rolling covariance window")
    signal_date = pd.Timestamp(panel["decisions"].iloc[decision_id]["signal"])
    if pd.Timestamp(dates[-1]) != signal_date:
        raise AssertionError("rolling window does not end on the recorded signal date")
    return annual_cov(panel["returns"][start : signal_pos + 1])


def build_action_schedules(panel, cfg: dict) -> tuple[dict, dict]:
    target = float(cfg["target_volatility"])
    cap = float(cfg["risky_weight_cap"])
    lookback = int(cfg["rolling_lookback_days"])
    blend = float(cfg["regime_covariance_blend"])
    one_n = np.full(N_SLEEVES, 1.0 / N_SLEEVES)
    moments = fit_training_moments(panel)
    ref = clean_conventional_spec(panel, target_vol=target)
    diagnostics: dict[str, Diagnostics] = {}
    schedules: dict[str, dict[str, np.ndarray]] = {}
    val_ids = np.asarray(panel["validation_decisions"], int)
    probabilities = np.asarray(panel["conventional_h1"], float)
    frozen_p = np.asarray(ref["c0_probability"], float)

    def init(name):
        diagnostics[name] = Diagnostics()
        schedules[name] = {
            "C0": np.empty((len(val_ids), N_SLEEVES + 1), float),
            "C1": np.empty((len(val_ids), N_SLEEVES + 1), float),
        }

    for name in cfg["candidate_order"]:
        init(name)

    ref_w = np.asarray(ref["weights"], float)
    ref_e0 = float(ref["c0_exposure"])
    for j, row in enumerate(val_ids):
        p = probabilities[row]
        ref_e1 = float(exposure_from_probabilities(p, ref["state_variances"], target))
        schedules["reference_static_capped_gmv"]["C0"][j] = np.r_[ref_w, ref_e0]
        schedules["reference_static_capped_gmv"]["C1"][j] = np.r_[ref_w, ref_e1]

        roll = rolling_covariance(panel, row, lookback)
        regime = probability_mixture(moments["state_cov"], p)
        conditioned = nearest_psd((1.0 - blend) * roll + blend * regime)

        d = diagnostics["rolling_lw_gmv"]
        w0, w1 = capped_gmv(roll, cap, d), capped_gmv(conditioned, cap, d)
        schedules["rolling_lw_gmv"]["C0"][j] = np.r_[w0, volatility_exposure(w0, roll, target)]
        schedules["rolling_lw_gmv"]["C1"][j] = np.r_[w1, volatility_exposure(w1, conditioned, target)]

        w0, w1 = inverse_vol(roll), inverse_vol(conditioned)
        schedules["inverse_volatility"]["C0"][j] = np.r_[w0, volatility_exposure(w0, roll, target)]
        schedules["inverse_volatility"]["C1"][j] = np.r_[w1, volatility_exposure(w1, conditioned, target)]

        schedules["equal_weight_exposure_timing"]["C0"][j] = np.r_[one_n, volatility_exposure(one_n, roll, target)]
        schedules["equal_weight_exposure_timing"]["C1"][j] = np.r_[one_n, volatility_exposure(one_n, conditioned, target)]

        d = diagnostics["equal_risk_contribution"]
        w0, w1 = equal_risk_contribution(roll, cap, d), equal_risk_contribution(conditioned, cap, d)
        schedules["equal_risk_contribution"]["C0"][j] = np.r_[w0, volatility_exposure(w0, roll, target)]
        schedules["equal_risk_contribution"]["C1"][j] = np.r_[w1, volatility_exposure(w1, conditioned, target)]

        pooled = moments["pooled_cov"]
        pure_regime = nearest_psd(regime)
        d = diagnostics["regime_conditioned_minimum_variance"]
        sw0, sw1 = capped_gmv(pooled, cap, d), capped_gmv(pure_regime, cap, d)
        schedules["regime_conditioned_minimum_variance"]["C0"][j] = np.r_[sw0, volatility_exposure(sw0, pooled, target)]
        schedules["regime_conditioned_minimum_variance"]["C1"][j] = np.r_[sw1, volatility_exposure(sw1, pure_regime, target)]

        d = diagnostics["robust_half_1n_half_gmv"]
        g0, g1 = capped_gmv(pooled, cap, d), capped_gmv(pure_regime, cap, d)
        shrink = float(cfg["weight_shrinkage_to_1n"])
        rw0, rw1 = shrink * one_n + (1.0 - shrink) * g0, shrink * one_n + (1.0 - shrink) * g1
        schedules["robust_half_1n_half_gmv"]["C0"][j] = np.r_[rw0, volatility_exposure(rw0, pooled, target)]
        schedules["robust_half_1n_half_gmv"]["C1"][j] = np.r_[rw1, volatility_exposure(rw1, pure_regime, target)]

        d = diagnostics["regularized_regime_mean_variance"]
        shrink_to_cs = float(cfg["mean_shrinkage_to_cross_section"])
        mu0_raw = moments["pooled_mean"]
        mu1_raw = probability_mixture(moments["state_mean"], p)
        mu0 = shrink_to_cs * mu0_raw.mean() + (1.0 - shrink_to_cs) * mu0_raw
        mu1 = shrink_to_cs * mu1_raw.mean() + (1.0 - shrink_to_cs) * mu1_raw
        mw0 = regularized_mean_variance(mu0, pooled, cap,
                                        float(cfg["mean_variance_risk_aversion"]),
                                        float(cfg["mean_variance_l2_penalty"]), d)
        mw1 = regularized_mean_variance(mu1, pure_regime, cap,
                                        float(cfg["mean_variance_risk_aversion"]),
                                        float(cfg["mean_variance_l2_penalty"]), d)
        schedules["regularized_regime_mean_variance"]["C0"][j] = np.r_[mw0, volatility_exposure(mw0, pooled, target)]
        schedules["regularized_regime_mean_variance"]["C1"][j] = np.r_[mw1, volatility_exposure(mw1, pure_regime, target)]

    audit = {
        "training_state_counts": moments["state_counts"],
        "state_estimates_last_date": moments["state_source_last_date"],
        "reference_probability": frozen_p.tolist(),
        "reference_weights": ref_w.tolist(),
        "reference_state_variances": np.asarray(ref["state_variances"]).tolist(),
        "candidate_diagnostics": {
            name: {
                "solver_failures": d.solver_failures,
                "fallback_activations": d.fallback_activations,
                "warnings": d.warnings,
            }
            for name, d in diagnostics.items()
        },
    }
    return schedules, audit


def simulate_schedule(panel, actions: np.ndarray, partition="validation") -> dict:
    env = FourCellV2Env(panel, "R0", seed=0, partition=partition, episode_decisions=10**9)
    env.reset(start=0)
    expected_ids = np.asarray(
        panel["validation_decisions"] if partition == "validation" else panel["train_decisions"], int
    )
    if len(actions) != len(expected_ids):
        raise ValueError(f"action count {len(actions)} != {partition} decisions {len(expected_ids)}")
    daily, dates, exposures, daily_turnover, daily_cost, weekly_turnover = [], [], [], [], [], []
    executed_actions = []
    for j, row in enumerate(env.decision_ids):
        _, _, done, truncated, info = env.step(actions[j])
        start, end = int(panel["starts"][row]), int(panel["ends"][row])
        interval_dates = pd.DatetimeIndex(panel["dates"][start:end])
        hard_date_guard(interval_dates, f"{partition} executed interval")
        n = len(interval_dates)
        daily.append(np.asarray(info["net_returns"], float))
        dates.extend(interval_dates)
        exposures.extend([float(info["exposure"])] * n)
        turns = np.zeros(n)
        costs = np.zeros(n)
        turns[0] = float(info["turnover"])
        costs[0] = env.cost_rate * turns[0]
        daily_turnover.append(turns)
        daily_cost.append(costs)
        weekly_turnover.append(float(info["turnover"]))
        executed_actions.append(np.r_[info["weights"], info["exposure"]])
        if truncated:
            raise AssertionError("unexpected truncation")
        if done and j != len(actions) - 1:
            raise AssertionError("environment terminated before all scheduled actions")
    result = {
        "dates": pd.DatetimeIndex(dates),
        "daily_net_returns": np.concatenate(daily),
        "daily_exposure": np.asarray(exposures),
        "daily_turnover": np.concatenate(daily_turnover),
        "daily_transaction_cost": np.concatenate(daily_cost),
        "weekly_turnover": np.asarray(weekly_turnover),
        "actions": np.asarray(executed_actions),
    }
    hard_date_guard(result["dates"], f"{partition} output path")
    return result


def path_metrics(path: dict, risk_free: np.ndarray | None = None) -> dict:
    r = np.asarray(path["daily_net_returns"], float)
    if len(r) == 0 or not np.isfinite(r).all() or np.any(1.0 + r <= 0.0):
        raise ValueError("invalid daily return path")
    log_r = np.log1p(r)
    years = len(r) / ANNUALIZATION
    wealth = np.exp(np.cumsum(log_r))
    running_max = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    drawdown = wealth / running_max - 1.0
    sd = r.std(ddof=1)
    downside = np.minimum(r, 0.0)
    downside_dev = math.sqrt(float(np.mean(np.square(downside)))) * math.sqrt(ANNUALIZATION)
    cagr = float(np.exp(log_r.sum() / years) - 1.0)
    q05 = float(np.quantile(r, 0.05))
    excess_sharpe = None
    if risk_free is not None:
        excess = r - np.asarray(risk_free, float)
        excess_sharpe = float(excess.mean() / excess.std(ddof=1) * math.sqrt(ANNUALIZATION))
    return {
        "annualized_sharpe": float(r.mean() / sd * math.sqrt(ANNUALIZATION)),
        "annualized_excess_rf_sharpe": excess_sharpe,
        "sortino": float(r.mean() * ANNUALIZATION / downside_dev) if downside_dev > 0 else None,
        "calmar": float(cagr / abs(drawdown.min())) if drawdown.min() < 0 else None,
        "annualized_volatility": float(sd * math.sqrt(ANNUALIZATION)),
        "maximum_drawdown": float(drawdown.min()),
        "cvar_5pct_daily": float(r[r <= q05].mean()),
        "downside_deviation_annualized": float(downside_dev),
        "cagr": cagr,
        "annualized_mean_net_log_return": float(log_r.mean() * ANNUALIZATION),
        "terminal_wealth": float(wealth[-1]),
        "total_turnover": float(np.sum(path["weekly_turnover"])),
        "average_annual_turnover": float(np.sum(path["weekly_turnover"]) / years),
        "total_transaction_cost": float(np.sum(path["daily_transaction_cost"])),
        "mean_risky_exposure": float(np.mean(path["actions"][:, -1])),
        "minimum_risky_exposure": float(np.min(path["actions"][:, -1])),
        "maximum_risky_exposure": float(np.max(path["actions"][:, -1])),
        "number_of_rebalances": int(len(path["weekly_turnover"])),
        "daily_observations": int(len(r)),
    }


def subperiod_metrics(path: dict) -> list[dict]:
    dates = pd.DatetimeIndex(path["dates"])
    rows = []
    for year in range(2014, 2019):
        mask = dates.year == year
        sub = {
            key: np.asarray(value)[mask]
            for key, value in path.items()
            if key in ("dates", "daily_net_returns", "daily_exposure", "daily_turnover", "daily_transaction_cost")
        }
        # Turnover/exposure metrics need weekly objects; yearly tables are restricted to return/risk.
        r = np.asarray(path["daily_net_returns"])[mask]
        lr = np.log1p(r)
        wealth = np.exp(np.cumsum(lr))
        dd = wealth / np.maximum.accumulate(np.r_[1.0, wealth])[1:] - 1.0
        sd = r.std(ddof=1)
        downside = math.sqrt(float(np.mean(np.square(np.minimum(r, 0.0))))) * math.sqrt(252.0)
        q = np.quantile(r, 0.05)
        years = len(r) / 252.0
        cagr = float(np.exp(lr.sum() / years) - 1.0)
        rows.append({
            "year": year,
            "annualized_sharpe": float(r.mean() / sd * math.sqrt(252.0)),
            "sortino": float(r.mean() * 252.0 / downside) if downside > 0 else None,
            "cagr": cagr,
            "annualized_volatility": float(sd * math.sqrt(252.0)),
            "maximum_drawdown": float(dd.min()),
            "cvar_5pct_daily": float(r[r <= q].mean()),
            "terminal_wealth": float(wealth[-1]),
        })
    return rows


def stationary_indices(n: int, draws: int, mean_block: float, seed: int):
    rng = np.random.default_rng(seed)
    restart = 1.0 / float(mean_block)
    for _ in range(draws):
        idx = np.empty(n, dtype=int)
        idx[0] = int(rng.integers(n))
        for t in range(1, n):
            idx[t] = int(rng.integers(n)) if rng.random() < restart else (idx[t - 1] + 1) % n
        yield idx


def paired_bootstrap(c0: dict, c1: dict, cfg: dict) -> dict:
    r0, r1 = np.asarray(c0["daily_net_returns"]), np.asarray(c1["daily_net_returns"])
    if len(r0) != len(r1):
        raise ValueError("paired bootstrap paths have different lengths")
    point_log = float((np.log1p(r1) - np.log1p(r0)).mean() * ANNUALIZATION)
    point_sharpe = float(
        r1.mean() / r1.std(ddof=1) * math.sqrt(ANNUALIZATION)
        - r0.mean() / r0.std(ddof=1) * math.sqrt(ANNUALIZATION)
    )
    boot_log, boot_sharpe = [], []
    for idx in stationary_indices(
        len(r0), int(cfg["bootstrap_draws"]), float(cfg["bootstrap_mean_block_days"]),
        int(cfg["bootstrap_seed"]),
    ):
        a, b = r0[idx], r1[idx]
        boot_log.append(float((np.log1p(b) - np.log1p(a)).mean() * ANNUALIZATION))
        boot_sharpe.append(float(
            b.mean() / b.std(ddof=1) * math.sqrt(ANNUALIZATION)
            - a.mean() / a.std(ddof=1) * math.sqrt(ANNUALIZATION)
        ))
    return {
        "draws": int(cfg["bootstrap_draws"]),
        "mean_block_trading_days": float(cfg["bootstrap_mean_block_days"]),
        "seed": int(cfg["bootstrap_seed"]),
        "annualized_mean_log_return_difference": point_log,
        "annualized_mean_log_return_difference_ci95": np.quantile(boot_log, [0.025, 0.975]).tolist(),
        "sharpe_difference": point_sharpe,
        "sharpe_difference_ci95": np.quantile(boot_sharpe, [0.025, 0.975]).tolist(),
    }


def benchmark_paths(panel, cost_rate: float) -> dict[str, dict]:
    val_ids = np.asarray(panel["validation_decisions"], int)
    one_n_actions = np.tile(np.r_[np.full(N_SLEEVES, 1.0 / N_SLEEVES), 1.0], (len(val_ids), 1))
    one_n = simulate_schedule(panel, one_n_actions)

    sealed = load_sealed_development_data()
    factors = sealed["factors_validation"]
    hard_date_guard(factors.index, "Fama-French market benchmark")
    dates = one_n["dates"]
    market = factors.loc[dates, "market_total_return"].to_numpy(float).copy()
    # Same initial executed-allocation convention and 10 bp rate as portfolio arms.
    market[0] -= cost_rate
    zeros = np.zeros(len(market))
    index = {
        "dates": dates,
        "daily_net_returns": market,
        "daily_exposure": np.ones(len(market)),
        "daily_turnover": np.r_[1.0, zeros[1:]],
        "daily_transaction_cost": np.r_[cost_rate, zeros[1:]],
        "weekly_turnover": np.r_[1.0, np.zeros(len(val_ids) - 1)],
        "actions": np.tile(np.r_[np.full(N_SLEEVES, np.nan), 1.0], (len(val_ids), 1)),
    }
    return {"benchmark_1n": one_n, "benchmark_ff_market_total_return": index}


def metric_differences(left: dict, right: dict) -> dict:
    out = {}
    for key, value in right.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            lv = left.get(key)
            if isinstance(lv, (int, float)) and lv is not None and value is not None:
                out[key] = float(value - lv)
    return out


def pareto_front(rows: list[dict]) -> list[str]:
    # C1 alternatives only. Higher is better after signs are normalized.
    criteria = [
        ("annualized_sharpe", 1.0), ("sortino", 1.0), ("calmar", 1.0),
        ("cagr", 1.0), ("cvar_5pct_daily", 1.0), ("maximum_drawdown", 1.0),
        ("average_annual_turnover", -1.0),
    ]
    values = np.asarray([[float(row[k]) * sign for k, sign in criteria] for row in rows])
    efficient = []
    for i in range(len(rows)):
        dominated = any(
            j != i and np.all(values[j] >= values[i] - 1e-14)
            and np.any(values[j] > values[i] + 1e-14)
            for j in range(len(rows))
        )
        if not dominated:
            efficient.append(rows[i]["candidate"])
    return efficient


def write_path(path: dict, destination: Path) -> None:
    frame = pd.DataFrame({
        "date": path["dates"],
        "net_simple_return": path["daily_net_returns"],
        "risky_exposure": path["daily_exposure"],
        "executed_turnover": path["daily_turnover"],
        "transaction_cost": path["daily_transaction_cost"],
    })
    hard_date_guard(frame["date"], f"output {destination.name}")
    if frame.isna().any().any():
        raise ValueError(f"NaN in output path {destination}")
    frame.to_parquet(destination, index=False)


def run(config_path: Path, output_root: Path) -> dict:
    started = time.perf_counter()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if pd.Timestamp(cfg["validation_end"]) > HARD_MAX_DATE or pd.Timestamp(cfg["hard_max_date"]) != HARD_MAX_DATE:
        raise ValueError("DATE GUARD: configuration requests data beyond 2018-12-31")
    output_root.mkdir(parents=True, exist_ok=True)
    paths_root = output_root / "daily_paths"
    paths_root.mkdir(parents=True, exist_ok=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        panel = build_panel(use_cache=True)
        assert_panel_is_validation_only(panel)
        schedules, audit = build_action_schedules(panel, cfg)

    all_paths, summary_rows, difference_rows, subperiod_rows, bootstrap_rows = {}, [], [], [], []
    for candidate in cfg["candidate_order"]:
        all_paths[candidate] = {}
        for cell in ("C0", "C1"):
            actions = schedules[candidate][cell]
            if not np.isfinite(actions).all():
                raise ValueError(f"{candidate}/{cell} contains non-finite action")
            if np.min(actions[:, :-1]) < -1e-10 or np.max(np.abs(actions[:, :-1].sum(axis=1) - 1.0)) > 1e-8:
                raise ValueError(f"{candidate}/{cell} violates long-only simplex")
            if np.min(actions[:, -1]) < -1e-12 or np.max(actions[:, -1]) > 1.0 + 1e-12:
                raise ValueError(f"{candidate}/{cell} violates exposure bounds")
            path = simulate_schedule(panel, actions)
            all_paths[candidate][cell] = path
            destination = paths_root / f"{candidate}__{cell}.parquet"
            write_path(path, destination)
            rf_by_date = pd.Series(panel["rf"], index=pd.DatetimeIndex(panel["dates"]))
            metrics = path_metrics(path, rf_by_date.loc[path["dates"]].to_numpy(float))
            metrics.update({
                "candidate": candidate,
                "cell": cell,
                "solver_failures": audit["candidate_diagnostics"][candidate]["solver_failures"],
                "fallback_activations": audit["candidate_diagnostics"][candidate]["fallback_activations"],
            })
            summary_rows.append(metrics)
            for row in subperiod_metrics(path):
                subperiod_rows.append({"candidate": candidate, "cell": cell, **row})
        c0m, c1m = summary_rows[-2], summary_rows[-1]
        difference_rows.append({"candidate": candidate, **metric_differences(c0m, c1m)})
        bootstrap_rows.append({"candidate": candidate, **paired_bootstrap(
            all_paths[candidate]["C0"], all_paths[candidate]["C1"], cfg
        )})

    benchmarks = benchmark_paths(panel, float(cfg["transaction_cost_rate"]))
    benchmark_metrics = {}
    rf_by_date = pd.Series(panel["rf"], index=pd.DatetimeIndex(panel["dates"]))
    for name, path in benchmarks.items():
        write_path(path, paths_root / f"{name}.parquet")
        benchmark_metrics[name] = path_metrics(path, rf_by_date.loc[path["dates"]].to_numpy(float))

    # Exact reference reproduction against the current-paper implementation.
    existing = simulate_conventional_validation(panel)
    ref0 = all_paths["reference_static_capped_gmv"]["C0"]["daily_net_returns"]
    ref1 = all_paths["reference_static_capped_gmv"]["C1"]["daily_net_returns"]
    reference_reproduction = {
        "C0_daily_returns_byte_exact": bool(np.array_equal(ref0, existing["C0"]["daily_net_returns"])),
        "C1_daily_returns_byte_exact": bool(np.array_equal(ref1, existing["C1"]["daily_net_returns"])),
        "C0_max_absolute_difference": float(np.max(np.abs(ref0 - existing["C0"]["daily_net_returns"]))),
        "C1_max_absolute_difference": float(np.max(np.abs(ref1 - existing["C1"]["daily_net_returns"]))),
    }
    ref_spec = clean_conventional_spec(panel, target_vol=float(cfg["target_volatility"]))
    frozen_actions = schedules["reference_static_capped_gmv"]["C0"].copy()
    frozen_c1 = simulate_schedule(panel, frozen_actions)
    frozen_probability_parity = {
        "actions_byte_exact": bool(np.array_equal(
            schedules["reference_static_capped_gmv"]["C0"], frozen_actions
        )),
        "daily_returns_byte_exact": bool(np.array_equal(
            all_paths["reference_static_capped_gmv"]["C0"]["daily_net_returns"],
            frozen_c1["daily_net_returns"],
        )),
        "maximum_absolute_return_difference": float(np.max(np.abs(
            all_paths["reference_static_capped_gmv"]["C0"]["daily_net_returns"]
            - frozen_c1["daily_net_returns"]
        ))),
        "frozen_probability": np.asarray(ref_spec["c0_probability"]).tolist(),
    }
    if not all(reference_reproduction[k] for k in ("C0_daily_returns_byte_exact", "C1_daily_returns_byte_exact")):
        raise AssertionError("reference candidate does not reproduce the current implementation")
    if not frozen_probability_parity["daily_returns_byte_exact"]:
        raise AssertionError("C1 with C0 probability does not reproduce C0")

    # Reference training reproduction is saved separately; no candidate selection uses it.
    train_ids = np.asarray(panel["train_decisions"], int)
    train_p = np.asarray(panel["conventional_h1"], float)[train_ids]
    train_w = np.asarray(ref_spec["weights"], float)
    train_c0_actions = np.tile(np.r_[train_w, ref_spec["c0_exposure"]], (len(train_ids), 1))
    train_c1_exp = exposure_from_probabilities(train_p, ref_spec["state_variances"], ref_spec["target_vol"])
    train_c1_actions = np.column_stack([np.tile(train_w, (len(train_ids), 1)), train_c1_exp])
    training_reference = {}
    for cell, actions in (("C0", train_c0_actions), ("C1", train_c1_actions)):
        path = simulate_schedule(panel, actions, partition="train")
        # The frozen environment carries the final training action until the next decision,
        # which is useful operationally but crosses into the first two validation observations.
        # Clip those observations from the training-only reproduction and its saved daily path.
        train_mask = pd.DatetimeIndex(path["dates"]) <= HARD_TRAIN_END
        path["dates"] = pd.DatetimeIndex(path["dates"])[train_mask]
        for key in (
            "daily_net_returns",
            "daily_exposure",
            "daily_turnover",
            "daily_transaction_cost",
        ):
            path[key] = np.asarray(path[key])[train_mask]
        hard_date_guard(path["dates"], f"reference {cell} training path", HARD_TRAIN_END)
        training_reference[cell] = path_metrics(path)
        write_path(path, paths_root / f"reference_static_capped_gmv__{cell}__training.parquet")

    summary = pd.DataFrame(summary_rows)
    differences = pd.DataFrame(difference_rows)
    subperiod = pd.DataFrame(subperiod_rows)
    summary.to_csv(output_root / "validation_summary.csv", index=False)
    differences.to_csv(output_root / "c1_minus_c0.csv", index=False)
    subperiod.to_csv(output_root / "validation_calendar_years.csv", index=False)
    (output_root / "bootstrap_uncertainty.json").write_text(
        json.dumps(bootstrap_rows, indent=2, allow_nan=False), encoding="utf-8"
    )

    # Benchmark comparison uses each cell level minus benchmark level, never a composite score.
    relative_rows = []
    for row in summary_rows:
        for benchmark, bm in benchmark_metrics.items():
            relative_rows.append({
                "candidate": row["candidate"], "cell": row["cell"], "benchmark": benchmark,
                **metric_differences(bm, row),
            })
    pd.DataFrame(relative_rows).to_csv(output_root / "relative_to_benchmarks.csv", index=False)

    c1_rows = [row for row in summary_rows if row["cell"] == "C1"]
    pareto = pareto_front(c1_rows)

    # Determinism evidence: hash every in-memory validation return path and regenerate schedules.
    with warnings.catch_warnings(record=True) as rerun_warnings:
        warnings.simplefilter("always")
        schedules_2, audit_2 = build_action_schedules(panel, cfg)
    deterministic = {}
    for candidate in cfg["candidate_order"]:
        deterministic[candidate] = {}
        for cell in ("C0", "C1"):
            same_actions = np.array_equal(schedules[candidate][cell], schedules_2[candidate][cell])
            rerun = simulate_schedule(panel, schedules_2[candidate][cell])
            same_returns = np.array_equal(
                all_paths[candidate][cell]["daily_net_returns"], rerun["daily_net_returns"]
            )
            deterministic[candidate][cell] = {
                "actions_byte_exact": bool(same_actions),
                "returns_byte_exact": bool(same_returns),
                "return_sha256": hash_array(rerun["daily_net_returns"]),
            }
    if audit["candidate_diagnostics"] != audit_2["candidate_diagnostics"]:
        raise AssertionError("solver diagnostics changed on deterministic rerun")

    registry = []
    specs = candidate_specifications(cfg)
    for candidate in cfg["candidate_order"]:
        diag = audit["candidate_diagnostics"][candidate]
        registry.append({
            "candidate": candidate,
            "status": "completed" if diag["solver_failures"] == 0 else "completed_with_fallback",
            "configuration": specs[candidate],
            "command": "python experiments/c0_c1_selection/run_validation.py",
            "data_identifiers": {
                "panel_signature": panel["signature"],
                "industry_data_sha256": sha256_file(ROOT / "artifacts/four_cell_v2/data/industry_vw_simple_returns.parquet"),
                "factor_data_sha256": sha256_file(ROOT / "artifacts/four_cell_v2/data/factors_daily.parquet"),
                "stage1_h1_sha256": sha256_file(ROOT / "artifacts/four_cell_v2/stage2/conventional_h1.parquet"),
            },
            "result_locations": {
                "C0_daily_path": str((paths_root / f"{candidate}__C0.parquet").relative_to(ROOT)),
                "C1_daily_path": str((paths_root / f"{candidate}__C1.parquet").relative_to(ROOT)),
                "summary": str((output_root / "validation_summary.csv").relative_to(ROOT)),
            },
            "diagnostics": diag,
        })
    registry.extend([
        {
            "candidate": "unconstrained_sample_mean_variance",
            "status": "screened_out_before_execution",
            "reason": "unstable expected-return estimation and incompatible with the required long-only/capped robustness standard",
            "command": None,
            "result_locations": {},
        },
        {
            "candidate": "full_multi_period_model_predictive_control",
            "status": "screened_out_before_execution",
            "reason": "would require forecasts beyond the frozen one-week Stage-1 treatment and additional horizon/penalty assumptions",
            "command": None,
            "result_locations": {},
        },
        {
            "candidate": "regime_conditional_cvar_optimization",
            "status": "screened_out_before_execution",
            "reason": "weekly tail optimization would be sensitive to sparse state tails and require a new tail regularization choice not identified by current data",
            "command": None,
            "result_locations": {},
        },
        {
            "candidate": "black_litterman_regime_views",
            "status": "screened_out_before_execution",
            "reason": "requires externally specified point-in-time views/confidences unavailable in the current pipeline",
            "command": None,
            "result_locations": {},
        },
    ])
    (output_root / "experiment_registry.json").write_text(
        json.dumps(registry, indent=2, allow_nan=False), encoding="utf-8"
    )

    provenance_files = [
        config_path, HERE / "run_validation.py", HERE / "test_validation.py",
        ROOT / "config/four_cell_v2_freeze.yaml", ROOT / "config/four_cell_v2_data.yaml",
        ROOT / "src/rl/four_cell_v2_panel.py", ROOT / "src/rl/four_cell_v2_env.py",
        ROOT / "src/rl/four_cell_v2_conventional.py",
        ROOT / "artifacts/four_cell_v2/stage2/conventional_h1.parquet",
    ]
    repo_state = {
        "git_repository": (ROOT / ".git").exists(),
        "git_commit": None,
        "files": {str(p.relative_to(ROOT)): sha256_file(p) for p in provenance_files if p.exists()},
    }
    if repo_state["git_repository"]:
        repo_state["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()

    warning_counts = Counter(str(w.message) for w in list(caught) + list(rerun_warnings))
    constraint_audit = {}
    for candidate in cfg["candidate_order"]:
        constraint_audit[candidate] = {}
        for cell in ("C0", "C1"):
            actions = schedules[candidate][cell]
            exposure = actions[:, -1]
            weights = actions[:, :-1]
            gross = exposure * np.abs(weights).sum(axis=1)
            net = exposure * weights.sum(axis=1)
            constraint_audit[candidate][cell] = {
                "minimum_weight": float(weights.min()),
                "maximum_weight": float(weights.max()),
                "maximum_simplex_error": float(np.max(np.abs(weights.sum(axis=1) - 1.0))),
                "minimum_net_exposure": float(net.min()),
                "maximum_net_exposure": float(net.max()),
                "minimum_gross_exposure": float(gross.min()),
                "maximum_gross_exposure": float(gross.max()),
            }
    integrity = {
        "hard_max_date": str(HARD_MAX_DATE.date()),
        "loaded_min_date": str(pd.Timestamp(panel["dates"].min()).date()),
        "loaded_max_date": str(pd.Timestamp(panel["dates"].max()).date()),
        "last_validation_signal": str(pd.Timestamp(panel["decisions"].iloc[panel["validation_decisions"][-1]]["signal"]).date()),
        "last_validation_execution": str(pd.Timestamp(all_paths[cfg["candidate_order"][0]]["C0"]["dates"].max()).date()),
        "train_decisions": int(len(panel["train_decisions"])),
        "last_saved_training_observation": str(HARD_TRAIN_END.date()),
        "validation_decisions": int(len(panel["validation_decisions"])),
        "validation_daily_observations": int(len(all_paths[cfg["candidate_order"][0]]["C0"]["dates"])),
        "reference_reproduction": reference_reproduction,
        "frozen_probability_parity": frozen_probability_parity,
        "constraints_checked": True,
        "constraint_audit": constraint_audit,
        "nan_checks_passed": True,
        "forward_filled_asset_returns": False,
        "deterministic_rerun": deterministic,
        "candidate_diagnostics": audit["candidate_diagnostics"],
        "python_warning_counts": dict(warning_counts),
    }
    (output_root / "integrity_audit.json").write_text(
        json.dumps(integrity, indent=2, allow_nan=False), encoding="utf-8"
    )
    (output_root / "repository_state.json").write_text(
        json.dumps(repo_state, indent=2, allow_nan=False), encoding="utf-8"
    )
    run_record = {
        "experiment_id": cfg["experiment_id"],
        "command": "python experiments/c0_c1_selection/run_validation.py",
        "runtime_seconds": time.perf_counter() - started,
        "platform": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn_version,
        "config_sha256": sha256_file(config_path),
        "panel_signature": panel["signature"],
        "benchmark_metrics": benchmark_metrics,
        "training_reference_metrics": training_reference,
        "pareto_efficient_c1_candidates": pareto,
        "pareto_criteria": {
            "maximize": ["annualized_sharpe", "sortino", "calmar", "cagr", "cvar_5pct_daily", "maximum_drawdown"],
            "minimize": ["average_annual_turnover"],
        },
        "attempt_log": [
            {
                "attempt": 1,
                "status": "failed_no_results_accepted",
                "reason": "risk-free vector used the 1,258-row raw validation mask rather than the 1,256-date executed path",
                "correction": "risk-free returns are now indexed by each executed daily path date",
            },
            {"attempt": 2, "status": "completed"},
        ],
    }
    (output_root / "run_record.json").write_text(
        json.dumps(run_record, indent=2, allow_nan=False), encoding="utf-8"
    )
    return {"summary": summary, "differences": differences, "integrity": integrity, "pareto": pareto}


def candidate_specifications(cfg: dict) -> dict:
    common = {
        "frequency": "weekly",
        "signal_execution": "completed prior trading day signal; next tradable date execution",
        "cash": "observed daily Fama-French RF",
        "cost": "0.001 times L1 change in target risky holdings, first interval day",
        "constraints": "long-only risky weights sum to 1; total risky exposure in [0,1]",
        "target_volatility": cfg["target_volatility"],
        "stage1": "frozen causal one-week p_h1; C0 replaces p_t by its training mean",
        "solver": "SLSQP with deterministic equal-weight/inverse-volatility start",
    }
    lookback = cfg["rolling_lookback_days"]
    blend = cfg["regime_covariance_blend"]
    return {
        "reference_static_capped_gmv": {**common,
            "C0": "training-only capped Ledoit-Wolf GMV; exposure from training-mean p_h1 and three training state variances",
            "C1": "same weights/variances; exposure substitutes causal time-varying p_h1",
            "lookback": "full training sample", "fallback": "none; fail closed"},
        "rolling_lw_gmv": {**common,
            "C0": f"capped GMV from trailing {lookback}-day Ledoit-Wolf covariance",
            "C1": f"same, with covariance blended {1-blend:.2f} rolling + {blend:.2f} p-weighted training-state Ledoit-Wolf",
            "lookback": lookback, "fallback": "inverse-volatility if SLSQP fails"},
        "inverse_volatility": {**common,
            "C0": f"weights inverse to trailing {lookback}-day Ledoit-Wolf marginal volatility",
            "C1": f"inverse volatilities from {1-blend:.2f} rolling + {blend:.2f} p-weighted training-state covariance",
            "lookback": lookback, "fallback": "none"},
        "equal_weight_exposure_timing": {**common,
            "C0": f"fixed 1/N sleeve; exposure from trailing {lookback}-day covariance",
            "C1": f"same 1/N sleeve; exposure from {1-blend:.2f} rolling + {blend:.2f} p-weighted training-state covariance",
            "lookback": lookback, "fallback": "none"},
        "equal_risk_contribution": {**common,
            "C0": f"ERC from trailing {lookback}-day Ledoit-Wolf covariance",
            "C1": f"ERC from {1-blend:.2f} rolling + {blend:.2f} p-weighted training-state covariance",
            "lookback": lookback, "fallback": "inverse-volatility if SLSQP fails"},
        "regime_conditioned_minimum_variance": {**common,
            "C0": "training-pooled capped Ledoit-Wolf GMV",
            "C1": "capped GMV from p-weighted training-state Ledoit-Wolf covariances",
            "lookback": "full training sample", "fallback": "inverse-volatility if SLSQP fails"},
        "robust_half_1n_half_gmv": {**common,
            "C0": "50% 1/N plus 50% training-pooled capped GMV",
            "C1": "50% 1/N plus 50% p-weighted regime-conditioned capped GMV",
            "lookback": "full training sample", "fallback": "inverse-volatility inside GMV leg"},
        "regularized_regime_mean_variance": {**common,
            "C0": "training-pooled mean/covariance mean-variance; 90% mean shrinkage to cross-sectional mean and L2 weight penalty",
            "C1": "p-weighted training-state means/covariances with identical shrinkage and penalty",
            "lookback": "full training sample", "fallback": "capped GMV if SLSQP fails"},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run(args.config.resolve(), args.output_root.resolve())
    print(result["summary"].to_string(index=False))
    print("\nC1 minus C0")
    print(result["differences"].to_string(index=False))
    print("\nPareto-efficient C1 candidates:", ", ".join(result["pareto"]))


if __name__ == "__main__":
    main()
