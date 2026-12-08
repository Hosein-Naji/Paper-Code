"""Round-one metrics and synchronized historical-sample inference.

No fitted object or candidate selection is performed here. The primary statistic
compounds portfolio and RF gross returns separately in each ISO week, retains
partial weeks, subtracts the factors, and uses sample weekly standard deviation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.final_methodology_run.common import SLEEVES


def weekly_table(d: pd.DataFrame) -> pd.DataFrame:
    frame = d.copy()
    frame["date"] = pd.to_datetime(frame.date)
    iso = frame.date.dt.isocalendar()
    frame["iso_year"] = iso.year.to_numpy()
    frame["iso_week"] = iso.week.to_numpy()
    rows = []
    for (year, week), g in frame.groupby(["iso_year", "iso_week"], sort=False):
        pf = float(np.prod(1 + g.net_return.to_numpy(float)))
        rf = float(np.prod(1 + g.risk_free_return.to_numpy(float)))
        rows.append({"iso_year": int(year), "iso_week": int(week),
                     "first_date": g.date.iloc[0], "last_date": g.date.iloc[-1],
                     "observations": len(g), "portfolio_return": pf - 1,
                     "rf_return": rf - 1, "excess": pf - rf})
    return pd.DataFrame(rows)


def weekly_excess(d: pd.DataFrame) -> np.ndarray:
    return weekly_table(d).excess.to_numpy(float)


def sharpe(x):
    x = np.asarray(x, float)
    std = x.std(axis=-1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(std > 1e-15, x.mean(axis=-1) / std * np.sqrt(52), np.nan)
    return out


def portfolio_metrics(d: pd.DataFrame, w: pd.DataFrame) -> dict:
    if d.empty:
        raise ValueError("empty portfolio path")
    r = d.net_return.to_numpy(float)
    rf = d.risk_free_return.to_numpy(float)
    ex = r - rf
    years = len(r) / 252
    wealth = np.cumprod(1 + r)
    peaks = np.maximum.accumulate(np.r_[1., wealth])[1:]
    dd = wealth / peaks - 1
    down = float(np.sqrt(np.mean(np.minimum(ex, 0) ** 2)) * np.sqrt(252))
    daily_sd = float(ex.std(ddof=1))
    weekly = weekly_table(d)
    ww = weekly.excess.to_numpy(float)
    total_cost = float(w.cost_fraction.sum()) if "cost_fraction" in w else float(d.transaction_cost.sum())
    out = {"weekly_excess_sharpe": float(sharpe(ww)) if ww.std(ddof=1) > 1e-15 else None,
           "daily_excess_sharpe": float(ex.mean() / daily_sd * np.sqrt(252)) if daily_sd > 1e-15 else None,
           "cagr": float(np.exp(np.log1p(r).sum() / years) - 1),
           "terminal_wealth": float(wealth[-1]),
           "annualized_volatility": float(r.std(ddof=1) * np.sqrt(252)),
           "maximum_drawdown": float(dd.min()),
           "sortino": float(ex.mean() * 252 / down) if down > 1e-15 else None,
           "downside_deviation": down,
           "annualized_arithmetic_return": float(r.mean() * 252),
           "annualized_arithmetic_excess_return": float(ex.mean() * 252),
           "mean_risky_exposure": float(d.risky_exposure.mean()) if "risky_exposure" in d else None,
           "mean_cash": float(d.cash_weight.mean()) if "cash_weight" in d else None,
           "mean_vustx": float(d.weight_VUSTX.mean()) if "weight_VUSTX" in d else None,
           "annualized_turnover": float(w.turnover.sum() / years),
           "summed_contemporaneous_cost_fractions": total_cost,
           "daily_observations": len(d), "iso_weeks": len(weekly),
           "decision_intervals": len(w),
           "partial_week_policy": "retain all observed ISO weeks, including boundary partial weeks"}
    columns = [f"weight_{s}" for s in SLEEVES]
    if all(c in d for c in columns):
        risky = d[columns].to_numpy(float)
        exposure = risky.sum(axis=1)
        out["effective_risky_hhi"] = float(np.square(risky).sum(axis=1).mean())
        out["effective_weight_hhi"] = float((np.square(risky).sum(axis=1) + np.square(d.cash_weight.to_numpy(float))).mean())
        normalized = np.divide(risky, exposure[:, None], out=np.zeros_like(risky), where=exposure[:, None] > 1e-12)
        valid = exposure > 1e-12
        out["normalized_risky_hhi"] = float(np.square(normalized[valid]).sum(axis=1).mean()) if valid.any() else None
        out["zero_risky_exposure_rows"] = int((~valid).sum())
        out["normalized_hhi_zero_exposure_policy"] = "undefined; excluded from normalized concentration mean"
    return out


def stationary_indices(n: int, draws: int = 10000, block: int = 4, seed: int = 20261002):
    if n < 2 or block < 1:
        raise ValueError("at least two weeks and positive expected block length required")
    rng = np.random.default_rng(seed)
    idx = np.empty((draws, n), np.int32)
    idx[:, 0] = rng.integers(0, n, draws)
    for t in range(1, n):
        restart = rng.random(draws) < 1 / block
        idx[:, t] = np.where(restart, rng.integers(0, n, draws), (idx[:, t - 1] + 1) % n)
    return idx


def _record(point, boot, block, seed, individual=None, uncertainty="conditional_time"):
    boot = np.asarray(boot, float)
    valid = boot[np.isfinite(boot)]
    lo, hi = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
    p = (1 + np.sum(np.abs(valid - point) >= abs(point))) / (len(valid) + 1) if len(valid) else np.nan
    return {"estimate": float(point), "ci95_low": float(lo), "ci95_high": float(hi),
            "nominal_centered_null_p": float(p), "draws": len(boot), "valid_draws": len(valid),
            "expected_block_weeks": block, "rng_seed": seed,
            "uncertainty": uncertainty, "multiplicity_adjustment": "none; nominal exploratory historical inference",
            "individual_seed_estimates": individual,
            "seed_dispersion_std": float(np.std(individual, ddof=1)) if individual and len(individual) > 1 else None,
            "seed_count": len(individual) if individual else None}


def paired_inference(paths: dict, contrasts: dict, blocks=(2, 4, 8, 13), draws=10000,
                     seed=20261002, seed_time=False):
    """paths maps strategy to {seed: daily_frame}; deterministic paths use seed 0.

    contrasts maps name to (live, comparator). All strategies in a draw receive
    identical time indices. Seed resampling, if requested, samples whole pairs.
    The statistic is mean paired seed Sharpe difference, never average-path Sharpe.
    """
    arrays, keys = {}, None
    for strategy, seeded in paths.items():
        arrays[strategy] = {}
        for pair, d in seeded.items():
            tab = weekly_table(d)
            this = list(zip(tab.iso_year, tab.iso_week))
            if keys is None:
                keys = this
            if this != keys:
                raise RuntimeError(f"unsynchronized ISO weeks for {strategy}/{pair}")
            arrays[strategy][pair] = tab.excess.to_numpy(float)
    n = len(keys)
    rows = []
    for block in blocks:
        indices = stationary_indices(n, draws, block, seed)
        for name, (live, comparator) in contrasts.items():
            a, b = arrays[live], arrays[comparator]
            if set(a) != set(b):
                raise RuntimeError(f"unpaired seeds for {name}")
            ids = sorted(a)
            points = [float(sharpe(a[s]) - sharpe(b[s])) for s in ids]
            boot_pairs = np.column_stack([sharpe(a[s][indices]) - sharpe(b[s][indices]) for s in ids])
            point = float(np.mean(points))
            rows.append({"comparison": name, **_record(point, boot_pairs.mean(axis=1), block, seed,
                                                       points if len(ids) > 1 else None)})
            if seed_time and len(ids) > 1:
                rng = np.random.default_rng(seed + 100000 + block)
                pair_indices = rng.integers(0, len(ids), (draws, len(ids)))
                seed_boot = np.take_along_axis(boot_pairs, pair_indices, axis=1).mean(axis=1)
                rows.append({"comparison": name, **_record(point, seed_boot, block, seed, points, "whole_seed_pairs_and_time")})
    return pd.DataFrame(rows)


def annual_metrics(d, w):
    dates = pd.to_datetime(d.date)
    executions = pd.to_datetime(w.execution_date)
    return pd.DataFrame([{"calendar_year": int(y), **portfolio_metrics(d.loc[dates.dt.year == y], w.loc[executions.dt.year == y])}
                         for y in sorted(dates.dt.year.unique())])


def annual_and_loyo_contrasts(paths: dict, contrasts: dict):
    """Calendar-year weeks are re-compounded; exclusions affect Sharpe only.

    No artificial wealth or drawdown path is constructed by joining retained
    nonadjacent years. Seed pairing is preserved before taking the mean.
    """
    years = sorted(set(pd.to_datetime(next(iter(next(iter(paths.values())).values())).date).dt.year))
    rows = []
    for mode in ("annual", "leave_one_calendar_year_out"):
        for year in years:
            for comparison, (a, b) in contrasts.items():
                ids = sorted(paths[a])
                if set(ids) != set(paths[b]):
                    raise ValueError("seed pairing differs")
                effects = []
                for s in ids:
                    da, db = paths[a][s], paths[b][s]
                    maska = pd.to_datetime(da.date).dt.year == year
                    maskb = pd.to_datetime(db.date).dt.year == year
                    if mode.startswith("leave"):
                        maska, maskb = ~maska, ~maskb
                    xa, xb = weekly_excess(da.loc[maska]), weekly_excess(db.loc[maskb])
                    sa, sb = float(sharpe(xa)), float(sharpe(xb))
                    effect = sa - sb
                    effects.append(effect)
                    rows.append({"mode": mode, "calendar_year": int(year), "comparison": comparison,
                                 "unit": f"seed_{s}" if len(ids) > 1 else "deterministic", "seed": s,
                                 "live_weekly_sharpe": sa, "comparator_weekly_sharpe": sb,
                                 "difference": effect, "iso_weeks": len(xa),
                                 "calendar_boundary_policy": "regroup ISO weeks after selecting calendar dates; partial boundary weeks retained"})
                if len(ids) > 1:
                    rows.append({"mode": mode, "calendar_year": int(year), "comparison": comparison,
                                 "unit": "paired_seed_mean", "seed": None,
                                 "difference": float(np.mean(effects)), "iso_weeks": len(xa)})
    return pd.DataFrame(rows)
