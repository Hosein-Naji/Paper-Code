"""Corrected conventional allocation primitives.

This module contains no RL imports. All loaders predicate-filter or guard dates at 2018-12-31.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from experiments.regime_allocator_bakeoff.core import HARD_MAX, STATES, TRAIN_END, hard_guard


@dataclass
class SolverAudit:
    calls: int = 0
    failures: int = 0
    fallbacks: int = 0
    max_constraint_residual: float = 0.0
    records: list[dict] = field(default_factory=list)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def weekly_returns(daily: pd.DataFrame, signal_index: pd.DatetimeIndex) -> pd.DataFrame:
    hard_guard(daily, "weekly-return source")
    iso = daily.index.isocalendar()
    keys = pd.Series(list(zip(iso.year, iso.week)), index=daily.index)
    rows = []
    for _, locs in keys.groupby(keys, sort=False).groups.items():
        dates = pd.DatetimeIndex(locs)
        row = (1.0 + daily.loc[dates]).prod() - 1.0
        row.name = dates[-1]
        rows.append(row)
    result = pd.DataFrame(rows)
    result.index = pd.DatetimeIndex(result.index, name="date")
    return result.reindex(signal_index).dropna()


def weekly_rf(daily_rf: pd.Series, signal_index: pd.DatetimeIndex) -> pd.Series:
    hard_guard(daily_rf, "weekly RF source")
    iso = daily_rf.index.isocalendar()
    keys = pd.Series(list(zip(iso.year, iso.week)), index=daily_rf.index)
    rows = []
    for _, locs in keys.groupby(keys, sort=False).groups.items():
        dates = pd.DatetimeIndex(locs)
        rows.append((dates[-1], float((1.0 + daily_rf.loc[dates]).prod() - 1.0)))
    result = pd.Series([x[1] for x in rows], index=pd.DatetimeIndex([x[0] for x in rows]), name="RF")
    return result.reindex(signal_index)


def decision_calendar(calendar: pd.DatetimeIndex, start: str, end: str) -> pd.DataFrame:
    hard_guard(calendar, "decision calendar")
    iso = calendar.isocalendar()
    keys = list(zip(iso.year, iso.week))
    starts = [i for i in range(1, len(calendar)) if keys[i] != keys[i - 1]]
    rows = []
    for pos in starts:
        execution, signal = calendar[pos], calendar[pos - 1]
        if pd.Timestamp(start) <= execution <= pd.Timestamp(end):
            rows.append({"signal": signal, "execution": execution})
    result = pd.DataFrame(rows)
    hard_guard(result["signal"], "signal dates")
    hard_guard(result["execution"], "execution dates")
    return result


def capped_gmv(cov: np.ndarray, caps: np.ndarray) -> np.ndarray:
    n = len(caps)
    scale = max(float(np.mean(np.diag(cov))), 1e-18)
    x0 = np.minimum(np.full(n, 1.0 / n), caps)
    x0 /= x0.sum()
    result = minimize(lambda w: float(w @ (cov / scale) @ w), x0, method="SLSQP",
                      bounds=list(zip(np.zeros(n), caps)),
                      constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
                      options={"ftol": 1e-12, "maxiter": 1500})
    residual = max(abs(result.x.sum() - 1.0), max(0.0, float(np.max(result.x - caps))),
                   max(0.0, float(-np.min(result.x))))
    if not result.success or residual > 1e-7:
        raise RuntimeError(f"GMV failed: {result.message}; residual={residual}")
    answer = np.clip(result.x, 0.0, caps)
    return answer / answer.sum()


def erc(cov: np.ndarray, caps: np.ndarray) -> np.ndarray:
    n = len(caps)
    iv = 1.0 / np.sqrt(np.maximum(np.diag(cov), 1e-18))
    x0 = iv / iv.sum()
    def objective(w):
        variance = float(w @ cov @ w)
        contribution = w * (cov @ w)
        return float(np.square(contribution - variance / n).sum()) / max(variance * variance, 1e-24)
    result = minimize(objective, x0, method="SLSQP", bounds=list(zip(np.zeros(n), caps)),
                      constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
                      options={"ftol": 1e-12, "maxiter": 2000})
    if not result.success:
        raise RuntimeError(f"ERC failed: {result.message}")
    answer = np.clip(result.x, 0.0, caps)
    return answer / answer.sum()


def state_moments(weekly: pd.DataFrame, current_beliefs: pd.DataFrame,
                  fit_end: pd.Timestamp) -> dict:
    common = weekly.index.intersection(current_beliefs.index)
    common = common[common <= fit_end]
    if len(common) < 100:
        raise RuntimeError("insufficient training-only rows for state moments")
    returns = weekly.loc[common].to_numpy(float)
    probabilities = current_beliefs.loc[common].to_numpy(float)
    pooled_mu = returns.mean(axis=0)
    pooled_cov = LedoitWolf().fit(returns).covariance_
    state_mu, state_cov, ess = [], [], []
    for k in range(3):
        weights = probabilities[:, k]
        weights = weights / weights.sum()
        effective = float(1.0 / np.square(weights).sum())
        mu = (weights[:, None] * returns).sum(axis=0)
        centered = returns - mu
        cov = (centered * weights[:, None]).T @ centered
        alpha = min(0.35, 12.0 / max(effective, 1.0))
        cov = (1.0 - alpha) * cov + alpha * np.diag(np.diag(cov))
        cov = (cov + cov.T) / 2.0 + np.eye(len(mu)) * 1e-10
        state_mu.append(mu); state_cov.append(cov); ess.append(effective)
    return {"pooled_mu": pooled_mu, "pooled_cov": pooled_cov,
            "state_mu": np.asarray(state_mu), "state_cov": np.asarray(state_cov),
            "state_ess": ess, "rows": int(len(common))}


def mixture_moments(probability: np.ndarray, moments: dict, shrinkage: float) -> tuple[np.ndarray, np.ndarray]:
    means = (1.0 - shrinkage) * moments["state_mu"] + shrinkage * moments["pooled_mu"][None]
    mean = probability @ means
    second = sum(float(probability[k]) * (moments["state_cov"][k] + np.outer(means[k], means[k]))
                 for k in range(3))
    cov = (second - np.outer(mean, mean))
    cov = (cov + cov.T) / 2.0
    minimum = np.linalg.eigvalsh(cov).min()
    if minimum < 1e-10:
        cov += np.eye(len(mean)) * (1e-10 - minimum)
    return mean, cov


def solve_plan(mus_excess: np.ndarray, covariances: np.ndarray, previous: np.ndarray,
               caps: np.ndarray, risk_aversion: float, quadratic_turnover: float,
               transaction_cost_rate: float, audit: SolverAudit | None = None,
               context: str = "") -> np.ndarray:
    """One shared H-step objective; H1 versus H4 changes only the input horizon.

    Each weekly stage is -mu'w + gamma/2*w'Cov*w + 10bp*|dw|_1
    + eta/2*||dw||^2. The real cost is not folded into eta.
    """
    mus_excess = np.atleast_2d(np.asarray(mus_excess, float))
    covariances = np.asarray(covariances, float)
    horizon, n = mus_excess.shape
    if covariances.shape != (horizon, n, n):
        raise ValueError("forecast moment horizon mismatch")
    x0 = np.tile(np.clip(previous, 0.0, caps), (horizon, 1))
    def objective(flat):
        weights = flat.reshape(horizon, n)
        prior = previous
        value = 0.0
        for h in range(horizon):
            change = weights[h] - prior
            value += -mus_excess[h] @ weights[h]
            value += 0.5 * risk_aversion * weights[h] @ covariances[h] @ weights[h]
            value += transaction_cost_rate * np.abs(change).sum()
            value += 0.5 * quadratic_turnover * np.square(change).sum()
            prior = weights[h]
        return float(value)
    constraints = [{"type": "ineq", "fun": lambda flat, h=h:
                    1.0 - flat.reshape(horizon, n)[h].sum()} for h in range(horizon)]
    result = minimize(objective, x0.ravel(), method="SLSQP",
                      bounds=list(zip(np.zeros(horizon * n), np.tile(caps, horizon))),
                      constraints=constraints, options={"ftol": 1e-10, "maxiter": 1200})
    weights = result.x.reshape(horizon, n)
    residual = max(max(0.0, float(np.max(weights.sum(axis=1) - 1.0))),
                   max(0.0, float(np.max(weights - caps))), max(0.0, float(-np.min(weights))))
    if audit is not None:
        audit.calls += 1
        audit.max_constraint_residual = max(audit.max_constraint_residual, residual)
        audit.records.append({"context": context, "horizon": horizon,
                              "success": bool(result.success), "status": int(result.status),
                              "residual": residual, "objective": float(result.fun)})
    if not result.success or residual > 1e-7:
        if audit is not None:
            audit.failures += 1; audit.fallbacks += 1
        return np.clip(previous, 0.0, caps)
    return np.clip(weights[0], 0.0, caps)


def score_targets(targets: list[np.ndarray], realized: np.ndarray, rf: np.ndarray,
                  cost_rate: float) -> tuple[float, float]:
    if not targets:
        return -np.inf, 0.0
    previous = np.zeros_like(targets[0])
    returns, exposures = [], []
    for target, asset_return, cash_return in zip(targets, realized, rf):
        turnover = np.abs(target - previous).sum()
        gross = float(target @ asset_return + (1.0 - target.sum()) * cash_return)
        net = gross - cost_rate * turnover
        returns.append(net); exposures.append(target.sum())
        denominator = 1.0 + gross
        previous = target * (1.0 + asset_return) / denominator
    values = np.asarray(returns)
    excess = values - np.asarray(rf)
    volatility = excess.std(ddof=1)
    sharpe = float(excess.mean() / volatility * np.sqrt(52.0)) if volatility > 1e-12 else -np.inf
    return sharpe, float(np.mean(exposures))


def execute(actions: pd.DataFrame, assets: pd.DataFrame, rf: pd.Series,
            cost_rate: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    hard_guard(assets, "execution asset returns")
    names = list(assets.columns)
    positions = {d: i for i, d in enumerate(assets.index)}
    risky = np.zeros(len(names)); cash = 1.0; wealth = 1.0
    daily_rows, weekly_rows = [], []
    for j, row in actions.reset_index(drop=True).iterrows():
        execution = pd.Timestamp(row.execution)
        start = positions[execution]
        end = positions[pd.Timestamp(actions.iloc[j + 1].execution)] if j + 1 < len(actions) else len(assets)
        target = np.array([row[f"target_{name}"] for name in names], float)
        target_cash = 1.0 - target.sum()
        pretrade = risky.copy(); pretrade_cash = cash
        turnover = float(np.abs(target - pretrade).sum())
        cost_fraction = cost_rate * turnover
        cost_dollars = wealth * cost_fraction
        wealth_before = wealth
        wealth -= cost_dollars
        weekly = {"signal": row.signal, "execution": execution, "turnover": turnover,
                  "cost_fraction": cost_fraction, "cost_dollars": cost_dollars,
                  "wealth_before_trade": wealth_before, "wealth_after_cost": wealth,
                  "pretrade_cash": pretrade_cash, "posttrade_cash": target_cash}
        for i, name in enumerate(names):
            weekly[f"pretrade_{name}"] = pretrade[i]
            weekly[f"posttrade_{name}"] = target[i]
        risky = target.copy(); cash = target_cash
        for q in range(start, end):
            date = assets.index[q]
            asset_return = assets.iloc[q].to_numpy(float)
            cash_return = float(rf.iloc[q])
            risky_before = risky.copy(); cash_before = cash; prior_wealth = wealth
            gross = float(risky_before @ asset_return + cash_before * cash_return)
            wealth *= 1.0 + gross
            net = wealth / wealth_before - 1.0 if q == start else wealth / prior_wealth - 1.0
            denominator = 1.0 + gross
            risky = risky * (1.0 + asset_return) / denominator
            cash = cash * (1.0 + cash_return) / denominator
            item = {"date": date, "gross_simple_return": gross, "net_simple_return": net,
                    "rf_return": cash_return, "transaction_cost": cost_fraction if q == start else 0.0,
                    "cost_dollars": cost_dollars if q == start else 0.0, "wealth": wealth,
                    "risky_exposure": risky_before.sum(), "cash_weight": cash_before}
            for i, name in enumerate(names):
                item[f"weight_before_return_{name}"] = risky_before[i]
                item[f"contribution_{name}"] = risky_before[i] * asset_return[i]
            daily_rows.append(item)
        weekly_rows.append(weekly)
    daily = pd.DataFrame(daily_rows); weekly = pd.DataFrame(weekly_rows)
    if daily.empty or daily.date.max() > HARD_MAX:
        raise RuntimeError("empty path or date-boundary violation")
    if abs(float(daily.cost_dollars.sum() - weekly.cost_dollars.sum())) > 1e-10:
        raise RuntimeError("cost accounting failed")
    if not np.isfinite(daily.select_dtypes("number")).all().all():
        raise RuntimeError("non-finite path")
    return daily, weekly


def metrics(daily: pd.DataFrame, weekly: pd.DataFrame) -> dict:
    returns = daily.net_simple_return.to_numpy(float)
    rf = daily.rf_return.to_numpy(float)
    excess = returns - rf
    log_returns = np.log1p(returns)
    years = len(returns) / 252.0
    wealth = np.exp(np.cumsum(log_returns))
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    drawdown = wealth / peak - 1.0
    excess_sd = excess.std(ddof=1)
    raw_sd = returns.std(ddof=1)
    downside = np.minimum(excess, 0.0)
    downside_deviation = float(np.sqrt(np.mean(np.square(downside))) * np.sqrt(252.0))
    cagr = float(np.exp(log_returns.sum() / years) - 1.0)
    q = np.quantile(returns, 0.05)
    primary = float(excess.mean() / excess_sd * np.sqrt(252.0)) if excess_sd > 1e-12 else None
    return {"rf_excess_sharpe": primary,
            "active": bool(excess_sd > 1e-12 and daily.risky_exposure.mean() >= 0.05),
            "raw_sharpe_descriptive": float(returns.mean() / raw_sd * np.sqrt(252.0)) if raw_sd > 1e-12 else None,
            "sortino_rf_excess": float(excess.mean() * 252.0 / downside_deviation) if downside_deviation > 1e-12 else None,
            "calmar": float(cagr / abs(drawdown.min())) if abs(drawdown.min()) > 1e-12 else None,
            "maximum_drawdown": float(drawdown.min()), "cvar_5pct_daily": float(returns[returns <= q].mean()),
            "downside_deviation_rf_excess": downside_deviation, "cagr": cagr,
            "annualized_net_excess_return": float(excess.mean() * 252.0),
            "terminal_wealth": float(wealth[-1]), "annualized_volatility": float(raw_sd * np.sqrt(252.0)),
            "annualized_turnover": float(weekly.turnover.sum() / years),
            "total_transaction_cost_fraction": float(weekly.cost_fraction.sum()),
            "total_transaction_cost_dollars": float(weekly.cost_dollars.sum()),
            "average_risky_exposure": float(daily.risky_exposure.mean()),
            "average_cash_exposure": float(daily.cash_weight.mean()), "observations": int(len(daily)),
            "rebalances": int(len(weekly))}


def stationary_indices(n: int, draws: int, mean_block: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    result = np.empty((draws, n), np.int32)
    result[:, 0] = rng.integers(0, n, draws)
    probability = 1.0 / mean_block
    for t in range(1, n):
        restart = rng.random(draws) < probability
        result[:, t] = np.where(restart, rng.integers(0, n, draws), (result[:, t - 1] + 1) % n)
    return result


def bootstrap_sharpe_difference(a: pd.DataFrame, b: pd.DataFrame, draws: int,
                                mean_block: int, seed: int) -> dict:
    joined = a.set_index("date")[["net_simple_return", "rf_return"]].join(
        b.set_index("date")[["net_simple_return"]], how="inner", rsuffix="_b")
    ea = joined.net_simple_return.to_numpy() - joined.rf_return.to_numpy()
    eb = joined.net_simple_return_b.to_numpy() - joined.rf_return.to_numpy()
    def sr(x):
        sd = x.std(ddof=1, axis=1)
        return x.mean(axis=1) / np.where(sd > 1e-12, sd, np.nan) * np.sqrt(252.0)
    point = float(ea.mean() / ea.std(ddof=1) * np.sqrt(252.0) - eb.mean() / eb.std(ddof=1) * np.sqrt(252.0))
    idx = stationary_indices(len(joined), draws, mean_block, seed)
    values = sr(ea[idx]) - sr(eb[idx])
    values = values[np.isfinite(values)]
    return {"point_rf_excess_sharpe_difference": point,
            "ci_low": float(np.quantile(values, 0.025)), "ci_high": float(np.quantile(values, 0.975)),
            "raw_two_sided_p": float(min(1.0, 2.0 * min(np.mean(values <= 0), np.mean(values >= 0)))),
            "draws": int(draws), "mean_block_days": int(mean_block)}


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    keys = sorted(pvalues, key=pvalues.get); total = len(keys); running = 0.0; answer = {}
    for i, key in enumerate(keys):
        running = max(running, min(1.0, (total - i) * pvalues[key]))
        answer[key] = running
    return answer
