"""Pure result summaries and publication exhibit builders for Generation 3.

No function in this module reads project data. Callers provide aligned daily/weekly frames, which
makes the statistics testable without opening the sealed evaluation window.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

STRATEGIES = ("C0", "C1", "R0", "R1")
COLORS = {"C0": "#6B7280", "C1": "#D97706", "R0": "#2563EB", "R1": "#DC2626"}


def _finite(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be non-empty and finite")
    return array


def performance_metrics(simple_returns, annualization=252):
    returns = _finite(simple_returns, "simple returns")
    if np.any(returns <= -1.0):
        raise ValueError("simple return at or below -100%")
    log_returns = np.log1p(returns)
    wealth = np.exp(np.cumsum(log_returns))
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    drawdown = wealth / peak - 1.0
    daily_sd = returns.std(ddof=1)
    volatility = daily_sd * np.sqrt(annualization)
    downside = np.minimum(returns, 0.0)
    downside_deviation = np.sqrt(np.mean(downside ** 2)) * np.sqrt(annualization)
    q05 = np.quantile(returns, 0.05)
    years = len(returns) / float(annualization)
    cagr = np.exp(log_returns.sum() / years) - 1.0
    return {
        "n_days": int(len(returns)),
        "terminal_wealth": float(wealth[-1]),
        "net_cagr": float(cagr),
        "annualized_mean_return": float(annualization * returns.mean()),
        "annualized_volatility": float(volatility),
        "net_sharpe": float(returns.mean() / daily_sd * np.sqrt(annualization))
        if daily_sd > 0 else np.nan,
        "sortino": float(annualization * returns.mean() / downside_deviation)
        if downside_deviation > 0 else np.nan,
        "maximum_drawdown": float(drawdown.min()),
        "cvar_5pct": float(returns[returns <= q05].mean()),
        "net_log_wealth": float(log_returns.sum()),
    }


def summarize_paths(daily, weekly):
    required_daily = {"date", "strategy", "seed", "net_return", "exposure"}
    required_weekly = {"decision_date", "strategy", "seed", "turnover", "effective_assets"}
    if not required_daily.issubset(daily) or not required_weekly.issubset(weekly):
        raise ValueError("path frame schema mismatch")
    rows = []
    for (strategy, seed), group in daily.groupby(["strategy", "seed"], sort=True):
        metrics = performance_metrics(group.sort_values("date")["net_return"])
        actions = weekly[(weekly["strategy"] == strategy) & (weekly["seed"] == seed)]
        metrics.update({
            "strategy": strategy, "seed": int(seed),
            "mean_exposure": float(group["exposure"].mean()),
            "total_turnover": float(actions["turnover"].sum()),
            "mean_effective_assets": float(actions["effective_assets"].mean()),
        })
        rows.append(metrics)
    return pd.DataFrame(rows).sort_values(["strategy", "seed"]).reset_index(drop=True)


def seed_distribution_table(per_seed):
    metrics = [column for column in (
        "terminal_wealth", "net_cagr", "annualized_volatility", "net_sharpe",
        "sortino", "maximum_drawdown", "cvar_5pct", "mean_exposure",
        "total_turnover", "mean_effective_assets") if column in per_seed]
    rows = []
    for strategy, group in per_seed.groupby("strategy", sort=False):
        for metric in metrics:
            values = group[metric].to_numpy(float)
            values = values[np.isfinite(values)]
            rows.append({"strategy": strategy, "metric": metric, "n": len(values),
                         "mean": values.mean() if len(values) else np.nan,
                         "sd": values.std(ddof=1) if len(values) > 1 else 0.0 if len(values) else np.nan,
                         "p10": np.quantile(values, 0.10) if len(values) else np.nan,
                         "median": np.median(values) if len(values) else np.nan,
                         "p90": np.quantile(values, 0.90) if len(values) else np.nan})
    return pd.DataFrame(rows)


def exposure_by_state(weekly):
    required = {"strategy", "seed", "state_h1", "exposure"}
    if not required.issubset(weekly):
        raise ValueError("weekly frame lacks common h1 state fields")
    seed_means = (weekly.groupby(["strategy", "seed", "state_h1"], as_index=False)
                  ["exposure"].mean())
    out = (seed_means.groupby(["strategy", "state_h1"])["exposure"]
           .agg(n="size", mean="mean", sd="std", p10=lambda x: x.quantile(.1),
                median="median", p90=lambda x: x.quantile(.9)).reset_index())
    return out


def transition_event_study(daily, regime_daily, target_state=2, pre=10, post=20):
    regimes = regime_daily.sort_values("date").drop_duplicates("date")
    states = regimes.set_index("date")["state_h1"]
    transitions = states.index[(states.eq(target_state) & states.shift(1).ne(target_state)).to_numpy()]
    rows = []
    paths = daily.sort_values("date")
    for event_id, event_date in enumerate(transitions):
        for (strategy, seed), group in paths.groupby(["strategy", "seed"]):
            values = group.set_index("date")["exposure"]
            position = values.index.searchsorted(event_date)
            for relative_day in range(-pre, post + 1):
                index = position + relative_day
                if 0 <= index < len(values):
                    rows.append({"event_id": event_id, "event_date": event_date,
                                 "strategy": strategy, "seed": int(seed),
                                 "relative_day": relative_day,
                                 "exposure": float(values.iloc[index])})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame, pd.DataFrame()
    event_seed = (frame.groupby(["event_id", "strategy", "seed", "relative_day"], as_index=False)
                  ["exposure"].mean())
    summary = (event_seed.groupby(["strategy", "relative_day"])["exposure"]
               .agg(n="size", mean="mean", p10=lambda x: x.quantile(.1),
                    median="median", p90=lambda x: x.quantile(.9)).reset_index())
    return frame, summary


def regime_forecast_accuracy(probabilities):
    required = {"date", "p_h1_low", "p_h1_intermediate", "p_h1_high", "state_current"}
    if not required.issubset(probabilities):
        raise ValueError("probability frame schema mismatch")
    frame = probabilities.sort_values("date").reset_index(drop=True)
    forecast = frame[["p_h1_low", "p_h1_intermediate", "p_h1_high"]].to_numpy(float)[:-1]
    outcome_state = frame["state_current"].to_numpy(int)[1:]
    outcome = np.eye(3)[outcome_state]
    detector_loss = np.square(forecast - outcome).sum(axis=1)
    current = frame[["p_current_low", "p_current_intermediate", "p_current_high"]].to_numpy(float)
    persistence = current[:-1]
    persistence_loss = np.square(persistence - outcome).sum(axis=1)
    difference = detector_loss - persistence_loss
    lag = min(5, len(difference) - 1)
    centered = difference - difference.mean()
    long_run_variance = float(centered @ centered / len(centered))
    for k in range(1, lag + 1):
        covariance = float(centered[k:] @ centered[:-k] / len(centered))
        long_run_variance += 2.0 * (1.0 - k / (lag + 1.0)) * covariance
    standard_error = np.sqrt(max(long_run_variance, 0.0) / len(difference))
    statistic = difference.mean() / standard_error if standard_error > 0 else np.nan
    return pd.DataFrame([
        {"series": "Regime detector h1", "brier_score": detector_loss.mean(),
         "n_forecasts": len(detector_loss), "dm_hac_t_vs_persistence": statistic},
        {"series": "Persistence benchmark", "brier_score": persistence_loss.mean(),
         "n_forecasts": len(detector_loss), "dm_hac_t_vs_persistence": np.nan},
    ])


def crisis_window_table(daily, windows):
    rows = []
    for label, (start, end) in windows.items():
        mask = daily["date"].between(pd.Timestamp(start), pd.Timestamp(end))
        for (strategy, seed), group in daily.loc[mask].groupby(["strategy", "seed"]):
            returns = group.sort_values("date")["net_return"].to_numpy(float)
            if not len(returns):
                continue
            metrics = performance_metrics(returns)
            rows.append({"window": label, "strategy": strategy, "seed": int(seed),
                         "total_return": float(np.prod(1.0 + returns) - 1.0),
                         "maximum_drawdown": metrics["maximum_drawdown"],
                         "mean_exposure": float(group["exposure"].mean())})
    return pd.DataFrame(rows)


def paired_seed_differences(per_seed, left, right, metrics=None):
    metrics = metrics or ["net_log_wealth", "net_sharpe", "maximum_drawdown", "mean_exposure"]
    l = per_seed[per_seed.strategy == left].set_index("seed")
    r = per_seed[per_seed.strategy == right].set_index("seed")
    if len(l) == 1 and len(r) > 1:
        row = l.iloc[0]
        l = pd.DataFrame([row] * len(r), index=r.index)
    if len(r) == 1 and len(l) > 1:
        row = r.iloc[0]
        r = pd.DataFrame([row] * len(l), index=l.index)
    seeds = l.index.intersection(r.index)
    return pd.DataFrame({"seed": seeds, "contrast": f"{left}-{right}", **{
        metric: l.loc[seeds, metric].to_numpy() - r.loc[seeds, metric].to_numpy()
        for metric in metrics}})


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 160})
    return plt


def plot_exposure_paths(daily, output):
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for strategy in STRATEGIES:
        subset = daily[daily.strategy == strategy]
        grouped = subset.groupby("date")["exposure"]
        median = grouped.median()
        ax.plot(median.index, median, color=COLORS[strategy], label=strategy, lw=1.5)
        if subset.seed.nunique() > 1:
            lo, hi = grouped.quantile(.25), grouped.quantile(.75)
            ax.fill_between(median.index, lo, hi, color=COLORS[strategy], alpha=.12, linewidth=0)
    ax.set(title="Executed market exposure", ylabel="Exposure", xlabel="")
    ax.set_ylim(0, 1.02); ax.legend(ncol=4, frameon=False)
    fig.tight_layout(); fig.savefig(output, bbox_inches="tight"); plt.close(fig)


def plot_exposure_by_state(summary, output):
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    x = np.arange(3); width = .19
    for offset, strategy in enumerate(STRATEGIES):
        data = summary[summary.strategy == strategy].set_index("state_h1").reindex(x)
        ax.bar(x + (offset - 1.5) * width, data["mean"], width, label=strategy,
               color=COLORS[strategy], alpha=.9)
    ax.set_xticks(x, ["Low", "Intermediate", "High"])
    ax.set(title="Mean exposure by causal h1 regime state", ylabel="Exposure", xlabel="State")
    ax.set_ylim(0, 1.02); ax.legend(ncol=4, frameon=False)
    fig.tight_layout(); fig.savefig(output, bbox_inches="tight"); plt.close(fig)


def plot_event_study(summary, output):
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for strategy in STRATEGIES:
        data = summary[summary.strategy == strategy].sort_values("relative_day")
        ax.plot(data.relative_day, data["mean"], color=COLORS[strategy], label=strategy, lw=1.6)
        ax.fill_between(data.relative_day, data.p10, data.p90,
                        color=COLORS[strategy], alpha=.10, linewidth=0)
    ax.axvline(0, color="black", ls="--", lw=1)
    ax.set(title="Exposure around transitions into the high-risk state",
           xlabel="Trading days from transition", ylabel="Exposure")
    ax.legend(ncol=4, frameon=False)
    fig.tight_layout(); fig.savefig(output, bbox_inches="tight"); plt.close(fig)


def plot_wealth_and_drawdown(daily, wealth_output, drawdown_output):
    plt = _pyplot()
    aggregated = (daily.groupby(["strategy", "date"], as_index=False)["net_return"].median()
                  .sort_values(["strategy", "date"]))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    fig_dd, ax_dd = plt.subplots(figsize=(9, 4.5))
    for strategy in STRATEGIES:
        data = aggregated[aggregated.strategy == strategy]
        wealth = np.exp(np.log1p(data.net_return.to_numpy()).cumsum())
        drawdown = wealth / np.maximum.accumulate(np.r_[1.0, wealth])[1:] - 1.0
        ax.plot(data.date, wealth, color=COLORS[strategy], label=strategy, lw=1.6)
        ax_dd.plot(data.date, drawdown, color=COLORS[strategy], label=strategy, lw=1.4)
    ax.set(title="Cumulative net wealth", ylabel="Growth of $1", xlabel="")
    ax_dd.set(title="Drawdown", ylabel="Drawdown", xlabel="")
    ax.legend(ncol=4, frameon=False); ax_dd.legend(ncol=4, frameon=False)
    fig.tight_layout(); fig_dd.tight_layout()
    fig.savefig(wealth_output, bbox_inches="tight"); fig_dd.savefig(drawdown_output, bbox_inches="tight")
    plt.close(fig); plt.close(fig_dd)


def plot_contrast_forest(inference, output):
    plt = _pyplot()
    names, estimate, lower, upper = [], [], [], []
    for name in ("H1", "H2", "H3", "H4"):
        record = inference[name]
        interval = record["unadjusted_95"]
        names.append(name); estimate.append(record["estimate_annualized_mean_daily_net_log_return_difference"])
        lower.append(interval[0]); upper.append(interval[1])
    y = np.arange(len(names))[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.errorbar(estimate, y, xerr=[np.asarray(estimate) - lower, np.asarray(upper) - estimate],
                fmt="o", color="#111827", capsize=3)
    ax.axvline(0, color="#6B7280", lw=1, ls="--")
    ax.set_yticks(y, names); ax.set(title="Confirmatory and descriptive contrasts",
                                   xlabel="Annualized mean daily net log-return difference")
    fig.tight_layout(); fig.savefig(output, bbox_inches="tight"); plt.close(fig)


def plot_sleeve_heatmap(weekly, output):
    plt = _pyplot()
    weight_columns = [column for column in weekly if column.startswith("weight_")]
    means = weekly.groupby(["strategy", "state_h1"])[weight_columns].mean()
    matrix = means.to_numpy()
    labels = [f"{strategy} / S{state}" for strategy, state in means.index]
    fig, ax = plt.subplots(figsize=(9, max(4.5, .32 * len(labels))))
    image = ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=0, vmax=max(.2, matrix.max()))
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_xticks(np.arange(len(weight_columns)), [c.replace("weight_", "") for c in weight_columns], rotation=45, ha="right")
    ax.set(title="Mean risky-sleeve weights by common h1 state")
    fig.colorbar(image, ax=ax, label="Weight", shrink=.8)
    fig.tight_layout(); fig.savefig(output, bbox_inches="tight"); plt.close(fig)


def plot_c0_c1_mechanism(weekly, output):
    plt = _pyplot()
    subset = weekly[weekly.strategy.isin(["C0", "C1"])]
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for strategy in ("C0", "C1"):
        data = subset[subset.strategy == strategy]
        ax.scatter(data.p_h1_high, data.exposure, s=10, alpha=.35,
                   color=COLORS[strategy], label=strategy)
    ax.set(title="C0/C1 one-input exposure mechanism", xlabel="Causal h1 high-state probability",
           ylabel="Exposure"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(output, bbox_inches="tight"); plt.close(fig)


def ensure_output_directories(root):
    root = Path(root)
    tables, figures, data = root / "tables", root / "figures", root / "data"
    for directory in (root, tables, figures, data):
        directory.mkdir(parents=True, exist_ok=True)
    return tables, figures, data
