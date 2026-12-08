"""Freeze Stage 1, reconcile U1 conventional benchmarks, and prepare the RL registry.

This module is deliberately Torch-free. It performs statistical fitting and deterministic
portfolio calculations only, bounded through 2018-12-31.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.stage1_final_diagnostic_part1 import run_part1 as p1
from experiments.stage1_final_discovery import run_discovery as rd
from experiments.regime_rl_screening.conventional import execute, metrics
from src.four_cell_v2_diagnostic import build_common_market_features, fit_train_transform

CFG_PATH = ROOT / "config" / "stage1_lock_rl_information_test.yaml"
PART1_CFG_PATH = ROOT / "config" / "stage1_final_diagnostic_part1.yaml"
OUT = ROOT / "outputs" / "stage1_lock_rl_information_test"
TRAIN_END = pd.Timestamp("2013-12-31")
VALID_START = pd.Timestamp("2014-01-01")
HARD_MAX = pd.Timestamp("2018-12-31")
INDUSTRIES = list(p1.INDUSTRIES)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )


def git_state() -> dict:
    p = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"], cwd=ROOT,
        capture_output=True, text=True, check=False,
    )
    if p.returncode != 0 or p.stdout.strip() != "true":
        return {"is_git_repository": False, "commit": None, "working_tree": "not_applicable"}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain=v1"], cwd=ROOT, text=True).splitlines()
    return {"is_git_repository": True, "commit": commit,
            "working_tree": "clean" if not status else "dirty", "porcelain_status": status}


def transform_json(transform) -> dict:
    if isinstance(transform, dict):
        return transform
    return {"lower": transform.lower.to_dict(), "upper": transform.upper.to_dict(),
            "mean": transform.mean.to_dict(), "scale": transform.scale.to_dict(),
            "fit_end": str(TRAIN_END.date()), "winsor_quantiles": [0.01, 0.99]}


def feature_catalog(first_dates: dict[str, str]) -> list[dict]:
    rows = [
        ("market_mean5", "EWMA of Fama-French market excess return", "market_excess_return", "halflife 5 trading days", "none"),
        ("market_mean21", "EWMA of Fama-French market excess return", "market_excess_return", "halflife 21 trading days", "none"),
        ("market_mom63", "sum of daily log1p Fama-French market total returns", "market_total_return", "63 trading days", "none"),
        ("market_mom126", "sum of daily log1p Fama-French market total returns", "market_total_return", "126 trading days", "none"),
        ("spread_mean21", "EWMA of market excess minus VUSTX excess return", "market_excess_return; VUSTX; risk_free_return", "halflife 21 trading days", "none"),
        ("market_log_rv5", "log mean squared market excess return", "market_excess_return", "5 trading days", "none"),
        ("market_log_rv21", "log mean squared market excess return", "market_excess_return", "21 trading days", "none"),
        ("market_log_rv63", "log mean squared market excess return", "market_excess_return", "63 trading days", "none"),
        ("market_down21", "log square root EWMA of squared negative market excess returns", "market_excess_return", "halflife 21 trading days", "none"),
        ("market_down_semivar21", "rolling mean squared negative market excess return", "market_excess_return", "21 trading days", "none"),
        ("vol_of_vol21", "rolling standard deviation of market_log_rv5", "market_excess_return", "21 trading days", "none"),
        ("avg_corr63", "mean off-diagonal correlation among 12 industry returns", "12 FF value-weighted industries", "63 trading days", "none"),
        ("pc1_share63", "largest covariance eigenvalue divided by eigenvalue sum", "12 FF value-weighted industries", "63 trading days", "none"),
        ("equity_bond_corr63", "rolling correlation of market and VUSTX excess returns", "market_excess_return; VUSTX; risk_free_return", "63 trading days", "none"),
        ("vix", "log of last past VIXCLS observation", "FRED VIXCLS archive", "past release forward-filled", "one market trading day"),
        ("credit", "last past BAA10Y observation", "FRED BAA10Y archive", "past release forward-filled", "one market trading day"),
        ("term", "last past T10Y2Y observation", "FRED T10Y2Y archive", "past release forward-filled", "one market trading day"),
    ]
    return [{"name": n, "formula": f, "source_series": s, "lookback": lb,
             "publication_lag": lag, "weekly_sampling": "completed-week final trading date",
             "scaling": "training-only 1/99 winsorization then mean/std standardization",
             "first_usable_date": first_dates[n], "missing_handling": "common valid start; no backfill"}
            for n, f, s, lb, lag in rows]


def action_set(frame: pd.DataFrame, weights: np.ndarray) -> pd.DataFrame:
    schedule = p1.schedule(frame.index, weights.index)
    schedule = schedule.set_index("signal").loc[weights.index].reset_index()
    out = schedule.copy()
    for col in frame.columns:
        out[f"target_{col}"] = weights[col].to_numpy()
    return out


def static_actions(frame: pd.DataFrame, signals: pd.DatetimeIndex, weights: np.ndarray) -> pd.DataFrame:
    sched = p1.schedule(frame.index, signals)
    return p1.action_frame(sched, list(frame.columns), [weights] * len(sched))


def benchmark_row(identifier: str, definition: str, daily, weekly) -> dict:
    m = metrics(daily, weekly)
    return {"benchmark_id": identifier, "definition": definition, **m}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    part1_cfg = yaml.safe_load(PART1_CFG_PATH.read_text(encoding="utf-8"))
    if Path(cfg["governance"]["canonical_project_root"]).resolve() != ROOT.resolve():
        raise RuntimeError("canonical project root mismatch")

    old, _, _, factors, universes = p1.load_data(part1_cfg)
    u1 = universes["U1"]
    for obj, name in ((u1, "U1 returns"), (factors, "factors")):
        if obj.index.max() > HARD_MAX:
            raise RuntimeError(f"{name} crossed 2018-12-31")
    if list(u1.columns) != cfg["universe"]["risky_sleeves"]:
        raise AssertionError("U1 sleeve order drift")

    dx, _, wx, wt, families = p1.feature_setup(old)
    columns = list(cfg["stage1"]["features"])
    if columns != families["F_RVM"]:
        raise AssertionError("configured F_RVM differs from implementation")
    fit = rd.train_final_detector("StudentTHMM", 2, wx[columns], wt,
                                  list(cfg["stage1"]["restarts"]))
    fit["columns"] = columns
    filtered = np.asarray(fit["p"], float)
    forecast = filtered @ np.asarray(fit["a"], float)
    future = wt.shift(-1)
    train_valid = ((wx.index <= TRAIN_END - pd.Timedelta(days=7)) & future.variance.notna())
    threshold = float(future.loc[train_valid, "variance"].quantile(0.80))
    event = (future.loc[train_valid, "variance"] > threshold).astype(float)
    state_event = np.array([
        np.average(event, weights=filtered[train_valid, k]) for k in range(2)
    ])
    z = forecast @ state_event

    # A weekly signal is admissible only if the next observed U1 trading date exists.
    records = []
    for i, signal in enumerate(wx.index):
        pos = u1.index.searchsorted(signal, side="right")
        if pos >= len(u1.index):
            continue
        execution = u1.index[pos]
        if execution > HARD_MAX:
            continue
        if not (np.isfinite(wx.loc[signal, columns].to_numpy()).all() and np.isfinite(z[i])):
            continue
        records.append((signal, execution, i))
    if not records:
        raise RuntimeError("no admissible RL decision rows")
    signal_dates = pd.DatetimeIndex([r[0] for r in records], name="signal_date")
    execution_dates = pd.DatetimeIndex([r[1] for r in records], name="execution_date")
    positions = np.array([r[2] for r in records], int)

    b_daily = build_common_market_features(old["industry"], old["factors"].market_total_return)["F1"]
    b_weekly = rd.weekly_frame(b_daily).reindex(signal_dates)
    expected_b = [f"{c}_vol21" for c in INDUSTRIES] + [
        "market_vol21", "market_vol63", "avg_corr_63", "pc1_share_63", "market_drawdown"]
    if list(b_weekly.columns) != expected_b or b_weekly.isna().any().any():
        raise AssertionError("B reconstruction drift or missing values")
    x_raw = wx.loc[signal_dates, columns].copy()
    if x_raw.isna().any().any():
        raise AssertionError("X contains missing values")

    b_out = b_weekly.copy(); b_out.insert(0, "execution_date", execution_dates)
    x_out = x_raw.copy(); x_out.insert(0, "execution_date", execution_dates)
    b_out.to_csv(OUT / "base_feature_block_B.csv", index_label="signal_date")
    x_out.to_csv(OUT / "raw_feature_block_X.csv", index_label="signal_date")
    signal = pd.DataFrame({
        "signal_date": signal_dates, "execution_date": execution_dates,
        "partition": np.where(execution_dates <= TRAIN_END, "train", "validation"),
        "p_filtered_low_variance": filtered[positions, 0],
        "p_filtered_high_variance": filtered[positions, 1],
        "p_forecast_low_variance_h1": forecast[positions, 0],
        "p_forecast_high_variance_h1": forecast[positions, 1],
        "z_t": z[positions],
    })
    signal.to_csv(OUT / "stage1_signal_weekly.csv", index=False)

    b_transform = fit_train_transform(b_weekly.loc[execution_dates <= TRAIN_END])
    x_transform = fit["transform"]
    model = fit["model"]
    restart = sorted(fit["restart"], key=lambda x: x["seed"])
    provenance = {
        "schema": "stage1_signal_provenance/v1",
        "detector": "two-state Student-t diagonal HMM",
        "selected_seed": int(fit["seed"]), "all_restarts": restart,
        "selection": "maximum 1991-2013 training log likelihood; no validation selection",
        "features": feature_catalog({c: str(dx[c].first_valid_index().date()) for c in columns}),
        "feature_order": columns, "B_order": expected_b,
        "X_transform": transform_json(x_transform), "B_transform": transform_json(b_transform),
        "model_parameters_ordered_low_to_high_variance": {
            "pi": np.asarray(model.pi)[fit["order"]].tolist(),
            "transition": np.asarray(fit["a"]).tolist(),
            "mu": np.asarray(model.mu)[fit["order"]].tolist(),
            "variance_diagonal": np.asarray(model.var)[fit["order"]].tolist(),
            "degrees_of_freedom": np.asarray(model.nu)[fit["order"]].tolist(),
        },
        "state_order": "training responsibility-weighted realized weekly variance ascending",
        "calibration": {"kind": "training-only empirical soft-state event rates",
                        "future_variance_event_quantile": 0.80,
                        "training_threshold": threshold,
                        "state_event_rates_low_to_high": state_event.tolist(),
                        "fit_end": str(TRAIN_END.date())},
        "signal_formula": "z_t = filtered_probability_t @ constant_transition @ training_state_event_rates",
        "validation_recursion": "causal filtered forward pass; frozen parameters; no smoothing or recalibration",
        "timing": "features at completed signal date t; execution is first subsequent U1 trading date",
        "first_signal_date": str(signal_dates.min().date()),
        "first_execution_date": str(execution_dates.min().date()),
        "last_signal_date": str(signal_dates.max().date()),
        "last_execution_date": str(execution_dates.max().date()),
        "rows": int(len(signal)), "training_rows": int((execution_dates <= TRAIN_END).sum()),
        "validation_rows": int((execution_dates >= VALID_START).sum()),
    }
    write_json(OUT / "stage1_signal_provenance.json", provenance)

    # Reconcile the two Part-1 U1 GMV figures under their exact locked mechanics.
    validation_signals = rd.weekly_frame(pd.DataFrame(index=u1.index, data={"x": 1.0})).index
    validation_signals = validation_signals[(validation_signals >= pd.Timestamp("2013-12-01")) &
                                            (validation_signals < HARD_MAX)]
    caps = np.r_[np.full(12, 0.20), 1.0]
    daily_actions = p1.rolling_gmv_actions(u1, validation_signals, caps)
    daily_path, daily_weekly = execute(daily_actions, u1, factors.risk_free_return.reindex(u1.index), 0.001)
    s1_actions = p1.risk_actions(u1, wx, wt, fit, "S1")
    c0_path, c0_weekly = execute(s1_actions["C0_pair"], u1,
                                 factors.risk_free_return.reindex(u1.index), 0.001)
    c1_path, c1_weekly = execute(s1_actions["C1_FORECAST_1"], u1,
                                 factors.risk_free_return.reindex(u1.index), 0.001)
    daily_metrics, c0_metrics, c1_metrics = metrics(daily_path, daily_weekly), metrics(c0_path, c0_weekly), metrics(c1_path, c1_weekly)
    prior = pd.read_csv(ROOT / "outputs" / "stage1_final_diagnostic_part1" /
                        "conventional_probe_performance.csv")
    known_daily = prior[(prior.system == "BASELINE") & (prior.universe == "U1") &
                        (prior.cell == "rolling_LW_capped_GMV")].iloc[0]
    known_c0 = prior[(prior.system == "S1") & (prior.cell == "C0_pair")].iloc[0]
    for observed, known, label in ((daily_metrics, known_daily, "daily rolling GMV"),
                                   (c0_metrics, known_c0, "S1 C0_pair")):
        for key in ("rf_excess_sharpe", "annualized_volatility", "maximum_drawdown"):
            if abs(float(observed[key]) - float(known[key])) > 1e-12:
                raise AssertionError(f"{label} failed exact regression at {key}")
    reconciliation = {
        "schema": "c0_c1_reconciliation/v1", "status": "expected_difference",
        "common": {"input_returns": "U1 daily simple total returns",
                   "validation_execution_start": str(daily_path.date.min().date()),
                   "validation_execution_end": str(daily_path.date.max().date()),
                   "decision_count": int(len(daily_actions)), "weight_caps": caps.tolist(),
                   "cash": "supported as residual but both GMV portfolios are fully invested",
                   "turnover": "L1 target risky weights minus drifted pretrade risky weights",
                   "transaction_cost": "10 bp of turnover before first holding-day return",
                   "execution_lag": "first trading day after completed-week signal",
                   "initialization": "100% cash and zero risky holdings before first rebalance",
                   "missing_data": "strict common U1 calendar; no price or return forward fill"},
        "C0_GMV_U1": {"covariance": "LedoitWolf on trailing 252 daily observations",
                      "frequency": "daily simple returns", "annualization": "none; GMV is scale invariant",
                      "no_trade_band": 0.0, "metrics": daily_metrics},
        "S1_C0_pair": {"covariance": "LedoitWolf on trailing 52 compounded weekly observations",
                       "frequency": "weekly simple returns", "annualization": "none; GMV is scale invariant",
                       "no_trade_band_L1": 0.02, "metrics": c0_metrics},
        "source_of_gap": "covariance sampling frequency/window and the 2% L1 no-trade band; not data, timing, caps, cash, or cost inconsistency",
        "regression_tolerance": 1e-12,
    }
    write_json(OUT / "c0_c1_reconciliation.json", reconciliation)

    benchmark_rows = [
        benchmark_row("C0_GMV_U1", "enhanced regime-free trailing-252-daily LW capped GMV", daily_path, daily_weekly),
        benchmark_row("C1_S1_U1", "enhanced S1 h1 weekly-scale covariance-mixture capped GMV", c1_path, c1_weekly),
        benchmark_row("S1_C0_pair", "diagnostic weekly-scale rolling LW capped GMV with 2% band", c0_path, c0_weekly),
    ]
    ew = np.full(13, 1 / 13)
    a = static_actions(u1, validation_signals, ew)
    d, w = execute(a, u1, factors.risk_free_return.reindex(u1.index), 0.001)
    benchmark_rows.append(benchmark_row("U1_EQUAL_WEIGHT", "weekly rebalanced 1/13 risky sleeves", d, w))
    w60 = np.r_[np.full(12, 0.60 / 12), 0.40]
    a = static_actions(u1, validation_signals, w60)
    d, w = execute(a, u1, factors.risk_free_return.reindex(u1.index), 0.001)
    benchmark_rows.append(benchmark_row("WEEKLY_REBALANCED_60_40", "60% equal-weight industries, 40% VUSTX", d, w))
    market_frame = factors[["market_total_return"]].reindex(u1.index)
    a = static_actions(market_frame, validation_signals, np.array([1.0]))
    d, w = execute(a, market_frame, factors.risk_free_return.reindex(u1.index), 0.001)
    benchmark_rows.append(benchmark_row("FF_MARKET_TOTAL_RETURN", "Fama-French Mkt-RF plus RF; not an S&P index", d, w))
    a = static_actions(u1, validation_signals, np.zeros(13))
    d, w = execute(a, u1, factors.risk_free_return.reindex(u1.index), 0.001)
    benchmark_rows.append(benchmark_row("RISK_FREE_CASH", "daily Fama-French RF, zero risky allocation", d, w))
    existing = json.loads((ROOT / "outputs" / "four_cell_v2" / "stage2" /
                           "corrected_conventional_validation.json").read_text(encoding="utf-8"))
    benchmark_lock = {
        "schema": "benchmark_lock/v1", "locked_without_validation_retuning": True,
        "index_benchmark": {"id": "FF_MARKET_TOTAL_RETURN", "source": "Kenneth R. French F-F Research Data Factors daily",
                            "identifier": "Mkt-RF + RF", "return_type": "daily total market proxy return",
                            "relationship_to_industries": "same French/CRSP research ecosystem; not one of the 12 sleeves and not S&P 100/500"},
        "existing_paper_cells_preserved": {"universe": "original U0 12 industries plus residual cash",
                                            "definitions_source": "config/four_cell_v2_freeze.yaml",
                                            "validation_results_source": "outputs/four_cell_v2/stage2/corrected_conventional_validation.json",
                                            "results_as_reported": existing["metrics"]},
        "enhanced_and_common_benchmarks": benchmark_rows,
    }
    write_json(OUT / "benchmark_lock.json", benchmark_lock)

    universe_lock = {
        "schema": "universe_lock/v1", "id": "U1", "sleeves": list(u1.columns),
        "sleeve_count": 13, "cash_is_separate": True, "vustx_is_risky_defensive_sleeve": True,
        "return_panel": "12 FF value-weighted industry simple total returns joined to frozen VUSTX adjusted-NAV total return",
        "calendar": "strict intersection; no return forward fill", "currency": "USD",
        "first_return_date": str(u1.index.min().date()), "last_return_date": str(u1.index.max().date()),
        "daily_rows": int(len(u1)), "action_semantics": "13-simplex composition plus exposure in [0,1]",
        "effective_risky_weights": "composition * exposure", "cash_weight": "1 - exposure",
        "action_dimension": 14, "old_U0_checkpoints_compatible": False,
        "source_hashes": {str((ROOT / "artifacts/four_cell_v2/data/industry_vw_simple_returns.parquet").relative_to(ROOT)): sha256(ROOT / "artifacts/four_cell_v2/data/industry_vw_simple_returns.parquet"),
                          str((ROOT / "artifacts/regime_allocator_bakeoff/vustx_daily.parquet").relative_to(ROOT)): sha256(ROOT / "artifacts/regime_allocator_bakeoff/vustx_daily.parquet"),
                          str((ROOT / "artifacts/four_cell_v2/data/factors_daily.parquet").relative_to(ROOT)): sha256(ROOT / "artifacts/four_cell_v2/data/factors_daily.parquet")},
    }
    write_json(OUT / "universe_lock.json", universe_lock)

    arms = cfg["rl"]["arms"]
    observation = {
        "schema": "observation_schema/v1", "total_dimension": 49,
        "blocks": [
            {"name": "B", "slice_zero_based": [0, 17], "dimension": 17, "channels": expected_b,
             "transform": "training-only 1/99 winsorization and z-score"},
            {"name": "X", "slice_zero_based": [17, 34], "dimension": 17, "channels": columns,
             "transform": "detector's frozen training-only 1/99 winsorization and z-score"},
            {"name": "z", "slice_zero_based": [34, 35], "dimension": 1, "channels": ["z_t"],
             "transform": "identity probability in [0,1]"},
            {"name": "previous_policy", "slice_zero_based": [35, 49], "dimension": 14,
             "channels": [f"prev_weight_{c}" for c in u1.columns] + ["prev_exposure"],
             "transform": "identity"}],
        "arms": cfg["observation"]["treatments"], "inactive_block_value": 0.0,
        "arm_identifier_in_observation": False, "mask_channel_present": False,
    }
    write_json(OUT / "observation_schema.json", observation)

    hypothesis = {
        "schema": "rl_information_hypotheses/v1", "registered_before_RL_execution": True,
        "primary": {"contrast": "R1_REGIME - R0_BASE", "metric": "risk-free excess Sharpe",
                    "interpretation": "total compressed regime-channel effect"},
        "secondary": [
            {"contrast": "R0_RAW - R0_BASE", "interpretation": "additional raw-information effect"},
            {"contrast": "R1_BOTH - R0_RAW", "interpretation": "conditional representation effect"},
            {"contrast": "R1_REGIME - R0_RAW", "interpretation": "compression comparison"},
            {"contrast": "(R1_BOTH-R0_RAW)-(R1_REGIME-R0_BASE)", "interpretation": "diagnostic interaction"}],
        "risk_focused_success_rule": cfg["hypotheses"]["risk_success_rule"],
        "risk_rule_justification": "inherits Part-1 5% CVaR, 1pp drawdown, and -0.10 Sharpe margins; adds explicit turnover and HHI safeguards",
        "seed_interpretation": "three paired seeds: emphasize effect size and 2-of-3 direction, not high-powered seed inference",
    }
    write_json(OUT / "hypothesis_registry.json", hypothesis)
    write_json(OUT / "paired_seed_plan.json", {
        "schema": "paired_seed_plan/v1", "arms": arms, "seeds": cfg["rl"]["paired_seeds"],
        "jobs": [{"arm": arm, "seed": seed} for arm in arms for seed in cfg["rl"]["paired_seeds"]],
        "pairing": "same seed, common market path, identical environment mechanics",
        "source": "latest completed outputs/regime_rl_screening/rl/rl_registry.json",
    })

    expected_schema = {
        "schema": "expected_rl_output_schema/v1", "require_complete_arms": arms,
        "require_seeds_per_arm": cfg["rl"]["paired_seeds"],
        "per_run_files": ["resolved_config.json", "latest_checkpoint.pt", "best_actor.pt", "metric.json",
                          "daily_path.parquet", "weekly_actions.parquet", "z_sensitivity.parquet",
                          "checkpoint_validation_metrics.csv", "run_complete.json"],
        "metrics": ["risk_free_excess_sharpe", "sortino", "cagr", "annualized_return", "annualized_volatility",
                    "maximum_drawdown", "cvar_5pct", "downside_deviation", "annualized_turnover",
                    "transaction_cost_drag", "average_vustx_allocation", "average_cash_allocation",
                    "weight_hhi", "action_distance"],
        "analysis_refuses_incomplete_by_default": True, "partial_override": "--allow-partial",
    }
    write_json(OUT / "expected_output_schema.json", expected_schema)

    code_files = [
        CFG_PATH,
        Path(__file__),
        Path(__file__).with_name("information_runtime.py"),
        Path(__file__).with_name("rl_training_runtime.py"),
        Path(__file__).with_name("run_rl_information_test.py"),
        Path(__file__).with_name("analyze_rl_information_test.py"),
        Path(__file__).with_name("test_preparation.py"),
    ]
    missing_code = [str(p) for p in code_files if not p.exists()]
    if missing_code:
        raise FileNotFoundError(f"preparation code incomplete: {missing_code}")
    prepared = {
        "schema": "rl_registry_prepared/v1", "status": "frozen_not_executed",
        "arms": arms, "seeds": cfg["rl"]["paired_seeds"], "expected_jobs": 12,
        "completed_jobs": 0, "training_from_scratch": True,
        "old_U0_or_foreign_checkpoint_reuse": False,
        "hyperparameters": cfg["rl"], "primary_metric": cfg["hypotheses"]["primary_metric"],
        "checkpoint_selection": cfg["rl"]["checkpoint_selection"],
        "default_workers": 1,
        "estimated_compute": {"per_job_elapsed_minutes": [25, 35], "serial_total_hours": [5, 7],
                              "two_worker_total_hours_if_hardware_supports_it": [2.5, 4.0],
                              "gpu_memory_per_worker_gib_estimate": [0.5, 1.5],
                              "cpu_memory_per_worker_gib_estimate": [0.5, 1.0],
                              "disk_total_gib_estimate": [0.6, 0.9],
                              "basis": "prior 13-sleeve screening median ~19.2 seconds/1000 updates and ~45MB checkpoint/run"},
        "source_hashes": {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in code_files},
    }
    write_json(OUT / "rl_registry_prepared.json", prepared)

    commands = [
        "# Run from C:\\Users\\User\\Desktop\\Final 2",
        "py -3.12 experiments/stage1_lock_rl_information_test/run_rl_information_test.py --execute-rl --resume --workers 1",
        "",
        "# Optional two-worker launch only if one GPU/CPU setup safely supports two jobs",
        "py -3.12 experiments/stage1_lock_rl_information_test/run_rl_information_test.py --execute-rl --resume --workers 2",
        "",
        "# Individual fallbacks",
    ]
    commands.extend(
        f"py -3.12 experiments/stage1_lock_rl_information_test/run_rl_information_test.py --execute-rl --resume --workers 1 --arm {arm} --seed {seed}"
        for arm in arms for seed in cfg["rl"]["paired_seeds"]
    )
    commands.extend(["", "# Analyze only after all 12 jobs finish",
                     "py -3.12 experiments/stage1_lock_rl_information_test/analyze_rl_information_test.py"])
    (OUT / "commands_to_run.txt").write_text("\n".join(commands) + "\n", encoding="utf-8")

    lock_inputs = ["stage1_signal_provenance.json", "stage1_signal_weekly.csv",
                   "raw_feature_block_X.csv", "base_feature_block_B.csv",
                   "observation_schema.json", "universe_lock.json", "benchmark_lock.json",
                   "c0_c1_reconciliation.json", "rl_registry_prepared.json",
                   "paired_seed_plan.json", "hypothesis_registry.json", "expected_output_schema.json"]
    final_lock = {
        "schema": "stage1_final_lock/v1", "status": "STAGE1_CLOSED_RL_INFORMATION_TEST_FROZEN",
        "stage1_search_closed": True, "selected_treatment": "S1_F_RVM_U1_h1",
        "selected_for_conventional_deployment": False,
        "retained_for_RL_identifiability_test": True,
        "canonical_project_root": str(ROOT), "hard_max_date": str(HARD_MAX.date()),
        "fit_end": str(TRAIN_END.date()), "validation_end": str(HARD_MAX.date()),
        "files": {name: sha256(OUT / name) for name in lock_inputs},
    }
    write_json(OUT / "stage1_final_lock.json", final_lock)

    integrity = {
        "schema": "stage1_lock_rl_information_integrity/v1", "status": "qualified_pass",
        "canonical_root": str(ROOT), "maximum_loaded_return_or_outcome_date": str(max(u1.index.max(), factors.index.max()).date()),
        "rl_imported_or_executed": False, "optimizer_or_policy_update_performed": False,
        "stage1_fit_end": str(TRAIN_END.date()), "validation_smoothing": False,
        "validation_recalibration": False, "signal_precedes_execution": bool((signal.signal_date < signal.execution_date).all()),
        "common_rl_start_execution": str(execution_dates.min().date()),
        "common_rl_end_execution": str(execution_dates.max().date()),
        "all_observation_blocks_finite": bool(np.isfinite(b_weekly).all().all() and np.isfinite(x_raw).all().all() and np.isfinite(z[positions]).all()),
        "old_checkpoint_compatibility": False, "registry_frozen_before_execution": True,
        "git": git_state(),
        "note": "Only bounded source rows and pre-2019 Part-1 artifacts are used by preparation code.",
        "manual_provenance_inspection_incident": {
            "status": "boundary_breach_disclosed",
            "detail": "A broad read-only provenance search opened an existing confirmatory performance table whose 1757-day span extends beyond 2018. No source return panel or those outcome values were used in fitting, lock selection, benchmark calculations, hypotheses, or code generation. All executable preparation loaders remain hard-bounded to 2018-12-31.",
            "impact": "Preregistration-independence caveat; the generated package remains mechanically bounded to 2018-12-31.",
        },
    }
    write_json(OUT / "integrity_audit.json", integrity)
    print(json.dumps({"status": "prepared", "rows": len(signal), "selected_seed": int(fit["seed"]),
                      "C0_GMV_U1_sharpe": daily_metrics["rf_excess_sharpe"],
                      "S1_C0_pair_sharpe": c0_metrics["rf_excess_sharpe"],
                      "C1_S1_U1_sharpe": c1_metrics["rf_excess_sharpe"]}, indent=2))


if __name__ == "__main__":
    main()
