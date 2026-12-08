"""Prepare the final controlled bake-off without importing or evaluating RL code."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.final_rl_bakeoff.core import CONFIGS, OUT, ROOT, SLEEVES, digest, atomic_json, named_stream_seeds

PRIOR = ROOT / "outputs" / "stage1_lock_rl_information_test"
TRAIN_END = pd.Timestamp("2013-12-31")
HARD_MAX = pd.Timestamp("2018-12-31")
SEEDS = (11, 23, 47)


def transform_spec(frame: pd.DataFrame) -> dict:
    lo, hi = frame.quantile(.01), frame.quantile(.99)
    clipped = frame.clip(lo, hi, axis="columns")
    mean, scale = clipped.mean(), clipped.std(ddof=0).replace(0, 1.0)
    return {"fit_end": "2013-12-31", "winsor_quantiles": [0.01, 0.99],
            "lower": lo.to_dict(), "upper": hi.to_dict(), "mean": mean.to_dict(), "scale": scale.to_dict()}


def apply_transform(frame: pd.DataFrame, spec: dict) -> pd.DataFrame:
    lo, hi = pd.Series(spec["lower"]), pd.Series(spec["upper"])
    return (frame.clip(lo, hi, axis="columns") - pd.Series(spec["mean"])) / pd.Series(spec["scale"])


def capped_gmv(cov: np.ndarray) -> np.ndarray:
    caps = np.r_[np.full(12, .20), 1.0]
    scale = max(float(np.diag(cov).mean()), 1e-18)
    x0 = np.minimum(np.full(13, 1 / 13), caps); x0 /= x0.sum()
    result = minimize(lambda w: float(w @ (cov / scale) @ w), x0, method="SLSQP",
                      bounds=list(zip(np.zeros(13), caps)), constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                      options={"ftol": 1e-12, "maxiter": 1500})
    if not result.success:
        raise RuntimeError(result.message)
    w = np.clip(result.x, 0, caps); return w / w.sum()


def load_bounded_sources():
    filters = [("date", ">=", pd.Timestamp("1991-01-01")), ("date", "<=", HARD_MAX)]
    industry = pd.read_parquet(ROOT / "artifacts/four_cell_v2/data/industry_vw_simple_returns.parquet", filters=filters)
    factors = pd.read_parquet(ROOT / "artifacts/four_cell_v2/data/factors_daily.parquet", filters=filters)
    vustx = pd.read_parquet(ROOT / "artifacts/regime_allocator_bakeoff/vustx_daily.parquet", filters=filters)
    industry.index = pd.DatetimeIndex(industry.index, name="date")
    factors.index = pd.DatetimeIndex(factors.index, name="date")
    vustx["date"] = pd.to_datetime(vustx.date); vustx = vustx.set_index("date")
    common = industry.index.intersection(factors.index).intersection(vustx.index)
    returns = industry.loc[common, list(SLEEVES[:-1])].join(
        vustx.loc[common, ["vustx_total_return"]].rename(columns={"vustx_total_return": "VUSTX"}))
    rf = factors.loc[common, "risk_free_return"]
    if common.max() > HARD_MAX or returns.isna().any().any() or rf.isna().any():
        raise ValueError("bounded-source guard failed")
    return returns, rf


def compact_features(returns: pd.DataFrame, rf: pd.Series, signal_dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, list[dict]]:
    # Label each week by its actual final trading date (including holiday-shortened weeks),
    # matching the locked S1 decision calendar rather than a synthetic Friday label.
    iso = returns.index.isocalendar(); keys = pd.Series(list(zip(iso.year, iso.week)), index=returns.index)
    weekly_return_rows, weekly_rf_rows = [], []
    for _, locs in keys.groupby(keys, sort=False).groups.items():
        dates = pd.DatetimeIndex(locs)
        row = (1 + returns.loc[dates]).prod() - 1; row.name = dates[-1]; weekly_return_rows.append(row)
        weekly_rf_rows.append((dates[-1], float((1 + rf.loc[dates]).prod() - 1)))
    weekly_simple = pd.DataFrame(weekly_return_rows)
    weekly_simple.index = pd.DatetimeIndex(weekly_simple.index)
    weekly_rf = pd.Series([x[1] for x in weekly_rf_rows], index=pd.DatetimeIndex([x[0] for x in weekly_rf_rows]))
    weekly_excess_log = np.log1p(weekly_simple).sub(np.log1p(weekly_rf), axis=0)
    f = pd.DataFrame(index=weekly_simple.index)
    catalog = []
    for sleeve in SLEEVES:
        for window in (4, 13):
            name = f"{sleeve}_excess_log_mom_{window}w"
            f[name] = weekly_excess_log[sleeve].rolling(window, min_periods=window).sum()
            catalog.append({"name": name, "formula": f"sum of {window} completed weekly [log1p({sleeve})-log1p(RF)]",
                            "lookback_weeks": window, "source": f"{sleeve} total return and Fama-French RF"})
    f["VUSTX_realized_vol_13w"] = weekly_simple.VUSTX.rolling(13, min_periods=13).std(ddof=1) * np.sqrt(52)
    equal_industry = weekly_simple[list(SLEEVES[:-1])].mean(axis=1)
    f["EW_industry_VUSTX_corr_13w"] = equal_industry.rolling(13, min_periods=13).corr(weekly_simple.VUSTX)
    catalog += [
        {"name": "VUSTX_realized_vol_13w", "formula": "sample standard deviation of 13 completed weekly VUSTX simple returns times sqrt(52)", "lookback_weeks": 13, "source": "VUSTX total return"},
        {"name": "EW_industry_VUSTX_corr_13w", "formula": "correlation of equal-weight 12-industry weekly simple return and VUSTX over 13 completed weeks", "lookback_weeks": 13, "source": "12 industry and VUSTX total returns"},
    ]
    f = f.reindex(signal_dates)
    for item in catalog:
        item.update({"availability": "window ends on the completed weekly signal date, before execution",
                     "publication_lag": "none beyond completed return window", "scaling": "training-only 1/99 winsorization and z-score",
                     "missing_handling": "common valid start; no fill", "first_usable_date": str(f[item["name"]].first_valid_index().date())})
    return f, catalog


def reference_path(returns: pd.DataFrame, rf: pd.Series, signal: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = signal[signal.execution_date <= TRAIN_END].copy()
    positions = pd.Series(np.arange(len(returns)), index=returns.index)
    prior = np.zeros(13); daily_rows, weekly_rows = [], []
    for i, row in rows.iterrows():
        history = returns.loc[:row.signal_date].tail(252)
        if len(history) < 252:
            continue
        w = capped_gmv(LedoitWolf().fit(history).covariance_)
        start = int(positions.loc[row.execution_date])
        next_exec = rows.loc[rows.index > i, "execution_date"]
        end = int(positions.loc[next_exec.iloc[0]]) if len(next_exec) else start + 1
        turnover = float(np.abs(w - prior).sum()); cost = .001 * turnover
        gross = returns.iloc[start:end].to_numpy() @ w
        net = gross.copy(); net[0] -= cost
        dates = returns.index[start:end]
        daily_rows.extend({"date": d, "gross_return": g, "net_return": n, "risk_free_return": float(rf.loc[d]),
                           "transaction_cost": cost if j == 0 else 0.0}
                          for j, (d, g, n) in enumerate(zip(dates, gross, net)))
        weekly_rows.append({"signal_date": row.signal_date, "execution_date": row.execution_date,
                            "log_growth": float(np.log1p(net).sum()), "quadratic_penalty": float(2.5 * np.square(net).sum()),
                            "turnover": turnover, "transaction_cost": cost})
        prior = w
    return pd.DataFrame(daily_rows), pd.DataFrame(weekly_rows)


def summary(x) -> dict:
    a = np.asarray(x, float)
    return {"n": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)),
            "mean_abs": float(np.abs(a).mean()), "median_abs": float(np.median(np.abs(a))),
            "p05": float(np.quantile(a, .05)), "p95": float(np.quantile(a, .95)), "max_abs": float(np.abs(a).max())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("stage1_signal_weekly.csv", "base_feature_block_B.csv"):
        shutil.copy2(PRIOR / name, OUT / name)
    signal = pd.read_csv(OUT / "stage1_signal_weekly.csv", parse_dates=["signal_date", "execution_date"])
    base = pd.read_csv(OUT / "base_feature_block_B.csv", parse_dates=["signal_date", "execution_date"])
    if signal.execution_date.max() > HARD_MAX or base.execution_date.max() > HARD_MAX:
        raise ValueError("copied frozen input crossed hard maximum")
    returns, rf = load_bounded_sources()
    raw_compact, catalog = compact_features(returns, rf, pd.DatetimeIndex(signal.signal_date))
    valid = raw_compact.notna().all(axis=1)
    # Existing S1/B common start is later than the compact windows; no row is lost in practice.
    if not valid.all():
        keep_dates = pd.DatetimeIndex(raw_compact.index[valid])
        signal = signal[signal.signal_date.isin(keep_dates)].reset_index(drop=True)
        base = base[base.signal_date.isin(keep_dates)].reset_index(drop=True)
        raw_compact = raw_compact.loc[keep_dates]
        signal.to_csv(OUT / "stage1_signal_weekly.csv", index=False)
        base.to_csv(OUT / "base_feature_block_B.csv", index=False)
    training = signal.execution_date <= TRAIN_END
    compact_train = raw_compact.loc[training.to_numpy()]
    base_cols = [c for c in base.columns if c not in ("signal_date", "execution_date")]
    base_train = base.loc[training, base_cols].set_index(raw_compact.index[training])
    # Training-only deterministic redundancy rule.
    all_train = pd.concat([base_train, compact_train], axis=1)
    retained, removed = [], []
    for col in raw_compact.columns:
        variance = float(compact_train[col].var(ddof=0))
        predecessors = base_cols + retained
        max_corr = float(all_train[predecessors].corrwith(all_train[col]).abs().max()) if predecessors else 0.0
        if variance <= 1e-12 or max_corr >= .995:
            removed.append({"name": col, "variance": variance, "max_abs_correlation": max_corr,
                            "rule": "removed when training variance <=1e-12 or max absolute predecessor correlation >=0.995"})
        else:
            retained.append(col)
    compact = raw_compact[retained]
    compact_out = compact.copy()
    compact_out.insert(0, "execution_date", signal.execution_date.to_numpy())
    compact_out.to_csv(OUT / "compact_feature_block.csv", index_label="signal_date")
    bspec = transform_spec(base_train)
    fspec = transform_spec(compact.loc[training.to_numpy()])
    z_train = signal.loc[training, "z_t"]
    z_mean, z_scale = float(z_train.mean()), float(z_train.std(ddof=0))
    if z_scale <= 0:
        raise ValueError("regime probability has no training variation")
    transformed_train = apply_transform(compact.loc[training.to_numpy()], fspec)
    conditioning = float(np.linalg.cond(np.cov(transformed_train.to_numpy(), rowvar=False)))
    obs_dim = 32 + len(retained)
    actor_parameters = obs_dim * 128 + 128 + 128 * 128 + 128 + 2 * (128 * 13 + 13)
    critic_each_parameters = (obs_dim + 14) * 128 + 128 + 128 * 128 + 128 + 128 + 1
    feature_schema = {"schema": "final_bakeoff_feature_schema/v1", "observation_order": ["B", "compact", "z", "previous_policy"],
                      "base_columns": base_cols, "compact_columns": retained, "removed_compact_candidates": removed,
                      "base_transform": bspec, "compact_transform": fspec,
                      "z_transform": {"fit_end": "2013-12-31", "mean": z_mean, "scale": z_scale,
                                      "R0_value_after_scaling": 0.0, "R1_value": "(z_t-training_mean)/training_std"},
                      "blocks": {"B": [0, 17], "compact": [17, 17 + len(retained)],
                                 "z": [17 + len(retained), 18 + len(retained)],
                                 "previous_policy": [18 + len(retained), 32 + len(retained)]},
                      "total_dimension": obs_dim, "network_parameter_count_equal_across_all_configurations": True,
                      "parameter_counts": {"actor": actor_parameters, "critic_each": critic_each_parameters,
                                           "twin_critics": 2 * critic_each_parameters,
                                           "trainable_including_log_alpha": actor_parameters + 2 * critic_each_parameters + 1}}
    atomic_json(OUT / "feature_schema.json", feature_schema)
    feature_audit = {"schema": "compact_feature_audit/v1", "fit_period_end": "2013-12-31",
                     "candidate_count": int(raw_compact.shape[1]), "retained_count": len(retained), "removed": removed,
                     "raw_missing_fraction": {c: float(raw_compact[c].isna().mean()) for c in raw_compact},
                     "retained_training_condition_number": conditioning,
                     "maximum_retained_pairwise_abs_correlation": float(compact_train[retained].corr().abs().where(~np.eye(len(retained), dtype=bool)).max().max()),
                     "catalog": [x for x in catalog if x["name"] in retained]}
    atomic_json(OUT / "feature_audit.json", feature_audit)

    daily_ref, weekly_ref = reference_path(returns, rf, signal)
    if len(daily_ref) < 50:
        raise RuntimeError("insufficient training reference observations")
    losses = -(daily_ref.net_return - daily_ref.risk_free_return)
    eta = float(np.quantile(losses, .95))
    weekly_tail = []
    for _, row in weekly_ref.iterrows():
        nxt = weekly_ref.execution_date.shift(-1)
        mask = daily_ref.date >= row.execution_date
        if pd.notna(nxt.loc[row.name]): mask &= daily_ref.date < nxt.loc[row.name]
        weekly_tail.append(float(np.maximum(0, losses[mask].to_numpy() - eta).sum()))
    weekly_ref["tail_excess"] = weekly_tail
    A = float(weekly_ref.log_growth.abs().mean()); H = float(weekly_ref.tail_excess.mean())
    exceedances = int((losses > eta).sum())
    if exceedances < 50 or H <= 0 or not np.isfinite(H):
        raise RuntimeError("TAIL95 calibration invalid; implement predeclared LPM2 fallback before freezing")
    tail_lambda = float(.25 * A / H)
    med = float(weekly_ref.log_growth.abs().median())
    candidates = [(k, 10.0 ** k, abs(10.0 ** k * med - .1)) for k in range(-6, 7)]
    k, hp1_scale, _ = min(candidates, key=lambda x: (x[2], abs(x[0])))
    typical_scaled = hp1_scale * med
    entropy_bound = -math.lgamma(13)
    hp1_alpha = float(.10 * typical_scaled / abs(entropy_bound))
    calibration = {"schema": "reward_calibration/v1", "source": "causal rolling-252-daily C0_GMV_U1 on training only",
                   "fit_end": "2013-12-31", "daily_observations": len(daily_ref), "weekly_observations": len(weekly_ref),
                   "tail_method": "TAIL95 fixed-threshold expected-shortfall surrogate", "tail_threshold_eta95": eta,
                   "daily_exceedances": exceedances, "daily_trigger_frequency": float((losses > eta).mean()),
                   "A_mean_abs_weekly_log_growth": A, "H_mean_weekly_tail_excess": H, "tail_lambda": tail_lambda,
                   "hp1_power_k": k, "hp1_reward_scale": hp1_scale, "unscaled_median_abs_weekly_log_growth": med,
                   "scaled_median_abs_weekly_log_growth": typical_scaled, "permitted_scaled_interval": [.05, .5],
                   "hp1_initial_alpha_rule": "0.10 * typical_scaled_weekly_reward / abs(uniform_entropy_bound)",
                   "hp1_initial_alpha": hp1_alpha}
    atomic_json(OUT / "reward_calibration.json", calibration)
    current_reference = weekly_ref.log_growth - weekly_ref.quadratic_penalty
    atomic_json(OUT / "reward_audit.json", {"schema": "reward_audit/v1", "current_exact_formula": "sum_d[log1p(net)-risk_lambda/2*net^2]",
                "risk_lambda": 5.0, "pure_log_formula": "scale*sum_d log1p(net)",
                "tail_formula": "scale*(weekly_log_growth-tail_lambda*sum_d max(0,-excess-eta95))",
                "tail_is_exact_cvar": False, "net_return_already_includes_single_cost": True,
                "cost_timing": "10 bp L1 risky-target turnover subtracted once from first holding-day return",
                "symmetric_penalty_note": "log1p already has an approximate negative quadratic term; Q0 further penalizes positive and negative large returns",
                "training_reference_components": {"current_reward": summary(current_reference), "log_growth": summary(weekly_ref.log_growth),
                                                   "quadratic_penalty": summary(weekly_ref.quadratic_penalty),
                                                   "tail_excess": summary(weekly_ref.tail_excess),
                                                   "transaction_cost": summary(weekly_ref.transaction_cost)}})
    atomic_json(OUT / "entropy_audit.json", {"schema": "entropy_audit/v1", "action_support": "Delta^12 x [0,1]",
                "maximum_differential_entropy": entropy_bound, "uniform_log_density": -entropy_bound,
                "HP0_target_entropy": -20.0, "HP0_distance_below_maximum": entropy_bound - (-20.0),
                "HP1_target_entropy": -24.0, "HP1_feasible": -24.0 <= entropy_bound,
                "typical_actor_log_probability_proxy": -entropy_bound,
                "HP0_initial_entropy_term_proxy": .001 * (-entropy_bound),
                "HP1_initial_entropy_term_proxy": hp1_alpha * (-entropy_bound),
                "typical_unscaled_weekly_reward": med, "typical_HP1_scaled_weekly_reward": typical_scaled,
                "HP0_zero_Q_one_step_target_proxy": float(np.median(current_reference) - .001 * (-entropy_bound)),
                "HP1_zero_Q_one_step_target_proxy": float(hp1_scale * np.median(weekly_ref.log_growth) - hp1_alpha * (-entropy_bound)),
                "critic_target_audit": "gamma=1 continuing target is reward + soft next-state value; exact Q magnitude requires training and was not fabricated"})

    old_env = ROOT / "experiments/stage1_lock_rl_information_test/information_runtime.py"
    old_sac = ROOT / "src/rl/four_cell_v2_sac.py"
    atomic_json(OUT / "episode_semantics_audit.json", {"schema": "episode_semantics_audit/v1",
                "historical_environment_sha256": digest(old_env), "historical_sac_sha256": digest(old_sac),
                "finding": "historical week-52 boundary returned zero next observation with done=True and SAC masked all done rows",
                "correction": "week-52 is truncated=True, terminated=False, carries valid next observation, and terminal mask uses terminated only",
                "true_terminal_events": ["insolvency/nonpositive wealth", "actual partition data exhaustion"],
                "sampling_guard": "training start leaves 52 actions plus one valid next decision", "time_to_go_added": False})
    atomic_json(OUT / "initial_state_plan.json", {"schema": "initial_state_plan/v1", "training_only": True,
                "exposure_distribution": "Uniform(0,1)", "composition_distribution": "Dirichlet(1,...,1), dimension 13",
                "risky_weights": "exposure*composition", "cash_weight": "1-exposure",
                "reset_formation_cost": 0.0, "next_reallocation_cost": "normal 10 bp convention",
                "validation_initial_condition": "100% cash, identical for every strategy",
                "random_streams": {str(s): named_stream_seeds(s) for s in SEEDS},
                "pairing": "stream seeds depend on paired seed, not R0/R1 treatment"})
    atomic_json(OUT / "seed_pairing_plan.json", {"schema": "seed_pairing_plan/v1", "seeds": list(SEEDS),
                "named_streams": ["model_initialization", "exploration", "replay_sampling", "episode_dates", "starting_holdings"],
                "r0_jobs": [{"config_id": q, "treatment": "R0", "seed": s} for q in CONFIGS for s in SEEDS],
                "r1_jobs": "only exact counterparts of at most two locked finalists", "maximum_total_jobs": 21})
    selection_rule = {"schema": "finalist_selection_rule/v1", "reads_only": "outputs/final_rl_bakeoff/runs_r0",
                      "prohibited_inputs": ["runs_r1", "R1 metrics", "R1-R0 contrasts", "post-2018 outcomes"],
                      "growth": {"primary": "highest mean seed-level risk-free-excess Sharpe", "ties": ["higher median seed Sharpe", "lower seed Sharpe dispersion", "higher CAGR", "lower configuration ID"]},
                      "tail": {"primary": "best mean CVaR95 (larger/less negative)", "first_tie": "better maximum drawdown",
                               "constraints": {"sharpe_gap_from_growth_minimum": -0.15, "cagr_above_risk_free": True,
                                               "mean_risky_exposure_minimum": .25, "cash_above_90pct_week_fraction_maximum": .80,
                                               "require_no_violations": True}},
                      "distinct_rule": "if identical, best distinct passing tail candidate; otherwise only one finalist",
                      "preference": "Q4 advances only if it wins the frozen rule"}
    atomic_json(OUT / "selection_rule.json", selection_rule)
    prior_benchmark = json.loads((PRIOR / "benchmark_lock.json").read_text(encoding="utf-8"))
    prior_benchmark["schema"] = "final_bakeoff_benchmark_lock/v1"
    prior_benchmark["reconciled_60_40_id"] = "WEEKLY_REBALANCED_60_40"
    prior_benchmark["reconciled_60_40_definition"] = "60% equal-weight 12 industries plus 40% VUSTX; weekly rebalanced; 10 bp turnover cost"
    prior_benchmark["copied_from_sha256"] = digest(PRIOR / "benchmark_lock.json")
    atomic_json(OUT / "benchmark_lock.json", prior_benchmark)

    hp0 = {"hidden": [128, 128], "actor_lr": .0003, "critic_lr": .0003, "alpha_lr": .00003,
           "batch_size": 256, "tau": .005, "gamma": 1.0, "replay_capacity": 105000, "learning_starts": 5000,
           "updates_per_environment_step": 1, "max_gradient_steps": 100000, "checkpoint_steps": list(range(10000, 100001, 10000)),
           "ensemble_steps": [80000, 90000, 100000], "automatic_temperature": True, "initial_alpha": .001,
           "target_entropy": -20.0, "reward_scale": 1.0, "early_stopping": False}
    hp1 = dict(hp0); hp1.update({"initial_alpha": hp1_alpha, "target_entropy": -24.0, "reward_scale": hp1_scale})
    reward_common = {"risk_lambda": 5.0, "tail_threshold": eta, "tail_lambda": tail_lambda}
    configs = {
        "Q0_CORRECTED_CURRENT": {"reward": reward_common | {"kind": "current", "scale": 1.0}, "compact_features": False, "sac_package": "HP0"},
        "Q1_LOG": {"reward": reward_common | {"kind": "log", "scale": 1.0}, "compact_features": False, "sac_package": "HP0"},
        "Q2_LOG_CALIBRATED": {"reward": reward_common | {"kind": "log", "scale": hp1_scale}, "compact_features": False, "sac_package": "HP1"},
        "Q3_LOG_FEATURES": {"reward": reward_common | {"kind": "log", "scale": hp1_scale}, "compact_features": True, "sac_package": "HP1"},
        "Q4_TAIL_FEATURES": {"reward": reward_common | {"kind": "tail", "scale": hp1_scale}, "compact_features": True, "sac_package": "HP1"},
    }
    for q in configs:
        configs[q]["sac"] = hp0 if configs[q]["sac_package"] == "HP0" else hp1

    sources = [Path(__file__), Path(__file__).with_name("core.py"), Path(__file__).with_name("sac_runtime.py"),
               Path(__file__).with_name("rl_runtime.py"), Path(__file__).with_name("selection.py"),
               Path(__file__).with_name("final_analysis.py"), Path(__file__).with_name("pipeline.py"),
               Path(__file__).with_name("test_preparation.py")]
    missing = [str(p) for p in sources if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"implementation incomplete before freeze: {missing}")
    artifact_names = ["stage1_signal_weekly.csv", "base_feature_block_B.csv", "compact_feature_block.csv",
                      "feature_schema.json", "feature_audit.json", "reward_audit.json", "reward_calibration.json",
                      "entropy_audit.json", "episode_semantics_audit.json", "initial_state_plan.json",
                      "seed_pairing_plan.json", "selection_rule.json", "benchmark_lock.json"]
    registry = {"schema": "final_rl_bakeoff_registry/v1", "status": "FROZEN_PRE_EXECUTION",
                "created_utc": datetime.now(timezone.utc).isoformat(), "canonical_project_root": str(ROOT),
                "train_period": ["1991-01-01", "2013-12-31"], "validation_period": ["2014-01-01", "2018-12-31"],
                "hard_max_date": "2018-12-31", "universe": "U1", "stage1_signal": "S1_F_RVM_U1_h1",
                "seeds": list(SEEDS), "config_order": list(CONFIGS), "configurations": configs,
                "observation": {"dimension": feature_schema["total_dimension"], "blocks": feature_schema["blocks"],
                                "R0_z": "training mean, exactly zero after frozen standardization", "R1_z": "actual causal standardized z_t"},
                "action": {"support": "Delta^12 x [0,1]", "dimension": 14, "long_only": True, "unlevered": True},
                "transaction_cost_rate": .001, "transaction_cost_charged_once": True,
                "training": {"episode_decisions": 52, "boundary": "time-limit truncation with bootstrap", "fixed_steps": 100000,
                             "early_stopping": False, "validation_during_training": False, "checkpoint_ensemble": [80000, 90000, 100000]},
                "planned_jobs": {"R0_screen": 15, "R1_maximum": 6, "maximum_total": 21}, "completed_rl_jobs": 0,
                "source_hashes": {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in sources},
                "artifact_hashes": {name: digest(OUT / name) for name in artifact_names}}
    atomic_json(OUT / "config_registry.json", registry)
    atomic_json(OUT / "integrity_audit.json", {"schema": "final_rl_bakeoff_integrity/v1", "status": "pass",
                "maximum_loaded_date": str(returns.index.max().date()), "rl_training_executed": False,
                "rl_policy_evaluated": False, "torch_imported": False, "optimizer_update_performed": False,
                "training_only_transform_fit": True, "training_only_reward_calibration": True,
                "causal_signal_source_sha256": digest(PRIOR / "stage1_signal_weekly.csv"),
                "prior_post_2018_inspection_caveat": "Inherited disclosure remains documented in the Stage-1 preparation audit; this preparation loaded only predicate-bounded source rows."})
    print(json.dumps({"status": "prepared", "observation_dimension": feature_schema["total_dimension"],
                      "compact_features": len(retained), "hp1_scale": hp1_scale, "hp1_initial_alpha": hp1_alpha,
                      "tail_threshold": eta, "tail_lambda": tail_lambda}, indent=2))


if __name__ == "__main__":
    main()
