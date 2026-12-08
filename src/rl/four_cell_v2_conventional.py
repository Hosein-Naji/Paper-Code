"""Clean Generation-3 C0/C1 pair differing only in the probability input."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from .four_cell_v2_env import FourCellV2Env, N_SLEEVES
from .four_cell_v2_panel import TRAIN_END


def capped_gmv(covariance, cap=0.20):
    covariance = np.asarray(covariance, dtype=np.float64)
    objective_cov = covariance / max(float(np.mean(np.diag(covariance))), 1e-18)
    n = len(covariance)
    result = minimize(lambda weights: float(weights @ objective_cov @ weights),
                      np.full(n, 1.0 / n), method="SLSQP",
                      bounds=[(0.0, float(cap))] * n,
                      constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
                      options={"ftol": 1e-12, "maxiter": 1000})
    if not result.success:
        raise RuntimeError(f"capped GMV failed: {result.message}")
    weights = np.clip(result.x, 0.0, float(cap))
    return weights / weights.sum()


def exposure_from_probabilities(probabilities, state_variances, target_vol=0.10):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    variances = np.asarray(state_variances, dtype=np.float64)
    if probabilities.shape[-1] != 3 or variances.shape != (3,):
        raise ValueError("three state probabilities and variances are required")
    probabilities = np.clip(probabilities, 0.0, None)
    probabilities = probabilities / probabilities.sum(axis=-1, keepdims=True)
    mixture_variance = probabilities @ variances
    return np.clip(float(target_vol) / np.sqrt(np.maximum(mixture_variance, 1e-24)), 0.0, 1.0)


def clean_conventional_spec(panel, target_vol=0.10):
    """Fit shared weights/variances and the frozen C0 probability vector on training only."""
    train_days = panel["dates"] <= TRAIN_END
    covariance = LedoitWolf().fit(panel["returns"][train_days]).covariance_
    covariance = (covariance + covariance.T) / 2.0
    weights = capped_gmv(covariance, 0.20)
    portfolio_returns = panel["returns"] @ weights
    current = np.asarray(panel["current_probabilities_daily"], dtype=np.float64)
    available = np.isfinite(current).all(axis=1)
    hard_state = np.argmax(np.where(np.isfinite(current), current, -np.inf), axis=1)
    state_variances = np.asarray([
        np.var(portfolio_returns[train_days & available & (hard_state == state)], ddof=1) * 252.0
        for state in range(3)
    ], dtype=np.float64)
    if not np.isfinite(state_variances).all() or np.any(state_variances <= 0):
        raise ValueError("invalid training state-conditional portfolio variance")
    train_ids = np.asarray(panel["train_decisions"], dtype=int)
    p_h1 = np.asarray(panel["conventional_h1"], dtype=np.float64)
    c0_probability = p_h1[train_ids].mean(axis=0)
    c0_probability = c0_probability / c0_probability.sum()
    c0_exposure = float(exposure_from_probabilities(c0_probability, state_variances, target_vol))
    return {
        "weights": weights,
        "state_variances": state_variances,
        "c0_probability": c0_probability,
        "c0_exposure": c0_exposure,
        "target_vol": float(target_vol),
        "state_sample_counts": [int(np.sum(train_days & available & (hard_state == state)))
                                for state in range(3)],
    }


def conventional_exposures(panel, spec=None, c1_probabilities=None):
    spec = spec or clean_conventional_spec(panel)
    p1 = (np.asarray(panel["conventional_h1"], dtype=np.float64)
          if c1_probabilities is None else np.asarray(c1_probabilities, dtype=np.float64))
    if p1.shape != np.asarray(panel["conventional_h1"]).shape:
        raise ValueError("C1 probability path shape drift")
    c0 = np.full(len(p1), spec["c0_exposure"], dtype=np.float64)
    c1 = exposure_from_probabilities(p1, spec["state_variances"], spec["target_vol"])
    return {"C0": c0, "C1": np.asarray(c1, dtype=np.float64)}


def simulate_conventional_validation(panel, spec=None, c1_probabilities=None):
    spec = spec or clean_conventional_spec(panel)
    exposures = conventional_exposures(panel, spec, c1_probabilities)
    paths = {}
    for name in ("C0", "C1"):
        env = FourCellV2Env(panel, "R0", seed=0, partition="validation",
                            episode_decisions=10 ** 9)
        obs = env.reset(start=0)
        daily, rewards, actions, turnovers = [], [], [], []
        for position, row in enumerate(env.decision_ids):
            action = np.concatenate([spec["weights"], [exposures[name][row]]])
            obs, reward, done, truncated, info = env.step(action)
            daily.append(info["net_returns"])
            rewards.append(reward)
            actions.append(action)
            turnovers.append(info["turnover"])
            if done or truncated:
                break
        paths[name] = {
            "daily_net_returns": np.concatenate(daily),
            "rewards": np.asarray(rewards), "actions": np.asarray(actions),
            "total_turnover": float(np.sum(turnovers)),
            "log_wealth": float(np.log1p(np.concatenate(daily)).sum()),
        }
    return paths


def path_metrics(path):
    returns = np.asarray(path["daily_net_returns"], dtype=np.float64)
    log_returns = np.log1p(returns)
    years = len(returns) / 252.0
    wealth = np.exp(np.cumsum(log_returns))
    running_max = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    drawdown = wealth / running_max - 1.0
    sd = returns.std(ddof=1)
    return {
        "terminal_wealth": float(wealth[-1]),
        "net_cagr": float(np.exp(log_returns.sum() / years) - 1.0),
        "annualized_volatility": float(sd * np.sqrt(252.0)),
        "net_sharpe": float(returns.mean() / sd * np.sqrt(252.0)),
        "maximum_drawdown": float(drawdown.min()),
        "cvar_5pct": float(np.mean(returns[returns <= np.quantile(returns, 0.05)])),
        "total_turnover": float(path["total_turnover"]),
        "mean_exposure": float(np.asarray(path["actions"])[:, -1].mean()),
        "log_wealth": float(path["log_wealth"]),
    }
