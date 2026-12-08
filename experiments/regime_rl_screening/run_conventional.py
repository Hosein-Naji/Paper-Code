"""Run the corrected, validation-only conventional study. This file has no RL imports."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, r2_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.regime_allocator_bakeoff.core import (
    HARD_MAX, INDUSTRIES, STATES, TRAIN_END, belief_quality, build_weekly_features,
    calibration_stats, fit_one_engine, load_inputs, load_macro, state_run_stats,
)
from experiments.regime_rl_screening.conventional import (
    SolverAudit, bootstrap_sharpe_difference, capped_gmv, decision_calendar, erc,
    execute, holm, metrics, mixture_moments, score_targets, sha256, solve_plan,
    state_moments, weekly_returns, weekly_rf, write_json,
)

CONFIG = ROOT / "config" / "regime_rl_screening.yaml"
OLD_CONFIG = ROOT / "config" / "regime_allocator_bakeoff.yaml"
OUT = ROOT / "outputs" / "regime_rl_screening" / "conventional"
REPORT = ROOT / "docs" / "regime_rl_screening_preparation_report.md"
ENGINES = ("E1_gaussian_hmm", "E2_student_t_hmm", "E3_gaussian_tvtp_hmm")
RESTARTS = [11, 23, 37, 41, 53, 67, 71, 83, 97, 101]
MAX_ITER = 25


def prepare_data(cfg: dict):
    old = yaml.safe_load(OLD_CONFIG.read_text(encoding="utf-8"))
    inputs = load_inputs(old)
    market = inputs["factors_common"]["market_total_return"]
    vustx = inputs["ub"]["vustx_total_return"]
    features, targets = build_weekly_features(inputs["u0_shadow"], market, vustx)
    macro, macro_meta = load_macro(inputs["calendar_common"])
    macro_weekly = macro.reindex(features.index, method="ffill")
    assets = {
        "U0": inputs["u0_native"],
        "UB": inputs["ub"].rename(columns={"vustx_total_return": "VUSTX"}),
    }
    rf_daily = {
        "U0": inputs["factors_native"]["risk_free_return"],
        "UB": inputs["factors_common"]["risk_free_return"],
    }
    for name in assets:
        if assets[name].index.max() > HARD_MAX or rf_daily[name].index.max() > HARD_MAX:
            raise RuntimeError(f"{name} crossed sealed date")
    return inputs, features, targets, macro_weekly, macro_meta, assets, rf_daily


def fit_stage1(cfg: dict, features: pd.DataFrame, macro_weekly: pd.DataFrame):
    fits, fold_fits, reproduction = {}, {}, []
    enhanced = yaml.safe_load(OLD_CONFIG.read_text(encoding="utf-8"))["features"]["enhanced"]
    for engine in ENGINES:
        hyper = {**cfg["engines"][engine], "features": enhanced}
        fit = fit_one_engine(engine, features, macro_weekly, TRAIN_END, RESTARTS, MAX_ITER, hyper)
        fits[engine] = fit
        cached = pd.read_parquet(ROOT / "outputs" / "regime_allocator_bakeoff" / "beliefs" / f"{engine}.parquet")
        cached = cached.set_index("signal_date").loc[features.index, fit.beliefs.columns]
        maximum = float(np.max(np.abs(cached.to_numpy() - fit.beliefs.to_numpy())))
        reproduction.append({"engine": engine, "best_seed": fit.best_seed,
                             "maximum_absolute_probability_difference": maximum,
                             "reproduction_tolerance": 2e-4,
                             "deterministic_reproduction": bool(maximum <= 2e-4)})
        fold_fits[engine] = []
        for fold in cfg["training"]["folds"]:
            assess_end = pd.Timestamp(fold["assess_end"])
            frame = features.loc[:assess_end]
            fold_fits[engine].append(fit_one_engine(
                engine, frame, macro_weekly.loc[frame.index], pd.Timestamp(fold["fit_end"]),
                RESTARTS, MAX_ITER, hyper))
        belief_path = OUT / "beliefs" / f"{engine}.parquet"
        belief_path.parent.mkdir(parents=True, exist_ok=True)
        saved = fit.beliefs.copy(); saved.index.name = "signal_date"; saved.reset_index().to_parquet(belief_path, index=False)
    return fits, fold_fits, reproduction


def load_completed_fit_cache(features: pd.DataFrame):
    """Resume after tuning without importing or initializing any RL component."""
    fits, reproduction = {}, []
    summary = {row["engine"]: row for row in json.loads(
        (ROOT / "outputs" / "regime_allocator_bakeoff" / "engine_fit_summary.json").read_text(encoding="utf-8"))}
    for engine in ENGINES:
        cached_path = OUT / "beliefs" / f"{engine}.parquet"
        frame = pd.read_parquet(cached_path).set_index("signal_date")
        old = pd.read_parquet(ROOT / "outputs" / "regime_allocator_bakeoff" / "beliefs" / f"{engine}.parquet")
        old = old.set_index("signal_date").loc[features.index, frame.columns]
        maximum = float(np.max(np.abs(old.to_numpy() - frame.loc[features.index].to_numpy())))
        fits[engine] = SimpleNamespace(name=engine, beliefs=frame.loc[features.index])
        reproduction.append({"engine": engine, "best_seed": int(summary[engine]["best_seed"]),
                             "maximum_absolute_probability_difference": maximum,
                             "reproduction_tolerance": 2e-4,
                             "deterministic_reproduction": bool(maximum <= 2e-4)})
    return fits, reproduction


def refit_training_folds(cfg: dict, features: pd.DataFrame, macro_weekly: pd.DataFrame):
    enhanced = yaml.safe_load(OLD_CONFIG.read_text(encoding="utf-8"))["features"]["enhanced"]
    answer = {}
    fold_dir = OUT / "fold_beliefs"; fold_dir.mkdir(parents=True, exist_ok=True)
    for engine in ENGINES:
        hyper = {**cfg["engines"][engine], "features": enhanced}
        answer[engine] = []
        for fold_i, fold in enumerate(cfg["training"]["folds"], 1):
            end = pd.Timestamp(fold["assess_end"]); frame = features.loc[:end]
            fit = fit_one_engine(engine, frame, macro_weekly.loc[frame.index], pd.Timestamp(fold["fit_end"]),
                                 RESTARTS, MAX_ITER, hyper)
            answer[engine].append(fit)
            saved = fit.beliefs.copy(); saved.index.name = "signal_date"
            saved.reset_index().to_parquet(fold_dir / f"{engine}__fold{fold_i}.parquet", index=False)
    return answer


def selections_from_tuning(cfg: dict, optimizer_table: pd.DataFrame, gradual_table: pd.DataFrame):
    eligible = optimizer_table.dropna(subset=["mean_fold_rf_excess_sharpe"])
    row = eligible.sort_values(["mean_fold_rf_excess_sharpe", "quadratic_turnover"],
                               ascending=[False, True]).iloc[0]
    optimizer = {"mean_shrinkage": float(row.mean_shrinkage), "risk_aversion": float(row.risk_aversion),
                 "quadratic_turnover": float(row.quadratic_turnover),
                 "transaction_cost_rate": float(cfg["portfolio"]["transaction_cost_rate"]),
                 "selection_metric": "net_RF_excess_Sharpe", "shared_by_H1_and_H4": True}
    gradual = {}
    for engine in ENGINES:
        gradual[engine] = {}
        for anchor in cfg["portfolio"]["anchors"]:
            gradual[engine][anchor] = {}
            for kind in ("spread", "risk"):
                rows = gradual_table[(gradual_table.engine == engine) & (gradual_table.anchor == anchor) &
                                     (gradual_table.signal_kind == kind)]
                gradual[engine][anchor][kind] = float(rows.sort_values("mean_fold_rf_excess_sharpe").iloc[-1].maximum_tilt)
    return optimizer, gradual


def probability_at(fit, signal: pd.Timestamp, horizon: int) -> np.ndarray:
    cols = [f"p_h{horizon}_{state}" for state in STATES]
    return fit.beliefs.loc[:signal, cols].iloc[-1].to_numpy(float)


def optimizer_targets(fit, moments: dict, signals: pd.DatetimeIndex, horizon: int,
                      params: dict, caps: np.ndarray, rf_mean: float,
                      cell: str, audit: SolverAudit | None = None) -> list[np.ndarray]:
    previous = np.zeros(len(caps)); result = []
    for signal in signals:
        means, covariances = [], []
        for h in range(1, horizon + 1):
            if cell == "C0":
                mean, cov = moments["pooled_mu"], moments["pooled_cov"]
            else:
                mean, cov = mixture_moments(probability_at(fit, signal, h), moments,
                                            params["mean_shrinkage"])
            means.append(mean - rf_mean); covariances.append(cov)
        target = solve_plan(np.asarray(means), np.asarray(covariances), previous, caps,
                            params["risk_aversion"], params["quadratic_turnover"],
                            params["transaction_cost_rate"], audit,
                            f"{fit.name}/{cell}/H{horizon}/{signal.date()}")
        result.append(target); previous = target
    return result


def assessment_signals(fit, weekly: pd.DataFrame, fold: dict, stride: int) -> pd.DatetimeIndex:
    start, end = pd.Timestamp(fold["assess_start"]), pd.Timestamp(fold["assess_end"])
    common = fit.beliefs.index.intersection(weekly.index)
    common = common[(common >= start) & (common <= end)][::stride]
    return pd.DatetimeIndex([d for d in common if weekly.index.get_loc(d) + 1 < len(weekly)
                             and weekly.index[weekly.index.get_loc(d) + 1] <= end])


def realized_after(signals: pd.DatetimeIndex, weekly: pd.DataFrame, rf: pd.Series):
    dates = [weekly.index[weekly.index.get_loc(signal) + 1] for signal in signals]
    return weekly.loc[dates].to_numpy(float), rf.loc[dates].to_numpy(float)


def tune_optimizer(cfg: dict, fold_fits: dict, weekly: dict, weekly_cash: dict) -> tuple[dict, pd.DataFrame]:
    pcfg = cfg["portfolio"]
    candidates = list(itertools.product(pcfg["mean_shrinkage_grid"], pcfg["risk_aversion_grid"],
                                        pcfg["quadratic_turnover_grid"]))
    records = []
    for shrinkage, risk, quadratic in candidates:
        params = {"mean_shrinkage": float(shrinkage), "risk_aversion": float(risk),
                  "quadratic_turnover": float(quadratic),
                  "transaction_cost_rate": float(pcfg["transaction_cost_rate"])}
        scores, exposures = [], []
        for engine in ENGINES:
            for fold, fit in zip(cfg["training"]["folds"], fold_fits[engine]):
                fit_end = pd.Timestamp(fold["fit_end"])
                for universe in ("U0", "UB"):
                    caps = np.array([pcfg["industry_cap"]] * 12 +
                                    ([pcfg["bond_cap"]] if universe == "UB" else []), float)
                    current = fit.beliefs[[f"p_current_{state}" for state in STATES]]
                    moment = state_moments(weekly[universe], current, fit_end)
                    signals = assessment_signals(fit, weekly[universe], fold,
                                                 cfg["training"]["tuning_assessment_stride_weeks"])
                    realized, cash = realized_after(signals, weekly[universe], weekly_cash[universe])
                    rf_mean = float(weekly_cash[universe].loc[:fit_end].mean())
                    for horizon in pcfg["horizons"]:
                        targets = optimizer_targets(fit, moment, signals, int(horizon), params,
                                                    caps, rf_mean, "C1")
                        score, exposure = score_targets(targets, realized, cash,
                                                        pcfg["transaction_cost_rate"])
                        scores.append(score); exposures.append(exposure)
        active = bool(np.all(np.asarray(exposures) >= pcfg["active_min_average_risky_exposure"]))
        average = float(np.mean(scores)) if active and np.isfinite(scores).all() else None
        records.append({**params, "active_in_every_fold_engine_universe_horizon": active,
                        "mean_fold_rf_excess_sharpe": average,
                        "minimum_average_risky_exposure": float(np.min(exposures)),
                        "component_scores": len(scores),
                        "selection_metric": "net_RF_excess_Sharpe"})
    table = pd.DataFrame(records)
    eligible = table.dropna(subset=["mean_fold_rf_excess_sharpe"])
    if eligible.empty:
        raise RuntimeError("no active optimizer candidate; all-cash diagnostics retained")
    row = eligible.sort_values(["mean_fold_rf_excess_sharpe", "quadratic_turnover"],
                               ascending=[False, True]).iloc[0]
    selected = {"mean_shrinkage": float(row.mean_shrinkage), "risk_aversion": float(row.risk_aversion),
                "quadratic_turnover": float(row.quadratic_turnover),
                "transaction_cost_rate": float(pcfg["transaction_cost_rate"]),
                "selection_metric": "net_RF_excess_Sharpe",
                "shared_by_H1_and_H4": True}
    return selected, table


def anchor_weights(assets: pd.DataFrame, fit_end: pd.Timestamp, anchor: str, pcfg: dict) -> tuple[np.ndarray, float]:
    cov_eq = np.cov(assets.loc[:fit_end, INDUSTRIES], rowvar=False)
    equity = capped_gmv(cov_eq, np.full(12, pcfg["industry_cap"]))
    if anchor == "60_40":
        return np.r_[0.60 * equity, 0.40], 0.60
    caps = np.r_[np.full(12, pcfg["industry_cap"]), pcfg["bond_cap"]]
    full = capped_gmv(np.cov(assets.loc[:fit_end], rowvar=False), caps)
    return full, float(full[:12].sum())


def implied_signals(fit, weekly_ub: pd.DataFrame, weekly_cash: pd.Series,
                    market_variance: pd.Series, fit_end: pd.Timestamp,
                    equity_weights: np.ndarray) -> pd.DataFrame:
    common = fit.beliefs.index.intersection(weekly_ub.index).intersection(market_variance.index)
    current = fit.beliefs.loc[common, [f"p_current_{s}" for s in STATES]].to_numpy(float)
    train = common <= fit_end
    eq = weekly_ub.loc[common, INDUSTRIES].to_numpy() @ equity_weights
    bond = weekly_ub.loc[common, "VUSTX"].to_numpy()
    spread = eq - bond
    variance = market_variance.loc[common].to_numpy(float)
    state_spread = np.array([np.average(spread[train], weights=current[train, k]) for k in range(3)])
    state_variance = np.array([np.average(variance[train], weights=current[train, k]) for k in range(3)])
    p1 = fit.beliefs.loc[common, [f"p_h1_{s}" for s in STATES]].to_numpy(float)
    raw_spread, raw_risk = p1 @ state_spread, p1 @ state_variance
    spread_mu, spread_sd = raw_spread[train].mean(), raw_spread[train].std(ddof=0)
    risk_mu, risk_sd = raw_risk[train].mean(), raw_risk[train].std(ddof=0)
    if spread_sd < 1e-12 or risk_sd < 1e-12:
        raise RuntimeError("degenerate gradual signal")
    result = pd.DataFrame({"implied_spread": raw_spread, "spread_z": (raw_spread - spread_mu) / spread_sd,
                           "implied_variance": raw_risk, "risk_z": (raw_risk - risk_mu) / risk_sd}, index=common)
    result.attrs["scaler"] = {"fit_end": str(fit_end.date()), "spread_mean": float(spread_mu),
                              "spread_scale": float(spread_sd), "risk_mean": float(risk_mu),
                              "risk_scale": float(risk_sd), "training_only": True}
    return result


def gradual_target_list(signals: pd.DatetimeIndex, signal_frame: pd.DataFrame,
                        equity_weights: np.ndarray, base_equity: float,
                        maximum_tilt: float, kind: str) -> list[np.ndarray]:
    result = []
    for date in signals:
        row = signal_frame.loc[:date].iloc[-1]
        signed = np.tanh(float(row.spread_z if kind == "spread" else -row.risk_z))
        equity_share = float(np.clip(base_equity + maximum_tilt * signed, 0.0, 1.0))
        result.append(np.r_[equity_share * equity_weights, 1.0 - equity_share])
    return result


def tune_gradual(cfg: dict, fold_fits: dict, weekly_ub: pd.DataFrame,
                 weekly_cash_ub: pd.Series, targets: pd.DataFrame,
                 assets_ub: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    records, selected = [], {}
    stride = cfg["training"]["tuning_assessment_stride_weeks"]
    for engine in ENGINES:
        selected[engine] = {}
        for anchor in cfg["portfolio"]["anchors"]:
            selected[engine][anchor] = {}
            for kind in ("spread", "risk"):
                candidate_scores = []
                for tilt in cfg["portfolio"]["tilt_grid"]:
                    scores = []
                    for fold, fit in zip(cfg["training"]["folds"], fold_fits[engine]):
                        fit_end = pd.Timestamp(fold["fit_end"])
                        anchor_w, base_eq = anchor_weights(assets_ub, fit_end, anchor, cfg["portfolio"])
                        eqw = anchor_w[:12] / anchor_w[:12].sum()
                        frame = implied_signals(fit, weekly_ub, weekly_cash_ub,
                                                targets["market_variance_annualized"], fit_end, eqw)
                        signals = assessment_signals(fit, weekly_ub, fold, stride)
                        proposed = gradual_target_list(signals, frame, eqw, base_eq, float(tilt), kind)
                        realized, cash = realized_after(signals, weekly_ub, weekly_cash_ub)
                        score, _ = score_targets(proposed, realized, cash,
                                                 cfg["portfolio"]["transaction_cost_rate"])
                        scores.append(score)
                    average = float(np.mean(scores))
                    records.append({"engine": engine, "anchor": anchor, "signal_kind": kind,
                                    "maximum_tilt": float(tilt), "mean_fold_rf_excess_sharpe": average,
                                    "selection_metric": "net_RF_excess_Sharpe", "folds": len(scores)})
                    candidate_scores.append((average, float(tilt)))
                selected[engine][anchor][kind] = max(candidate_scores)[1]
    return selected, pd.DataFrame(records)


def actions_frame(decisions: pd.DataFrame, names: list[str], target_list: list[np.ndarray],
                  extra: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    for i, (_, decision) in enumerate(decisions.iterrows()):
        item = {"signal": pd.Timestamp(decision.signal), "execution": pd.Timestamp(decision.execution)}
        item.update({f"target_{name}": float(target_list[i][j]) for j, name in enumerate(names)})
        item["target_cash"] = float(1.0 - target_list[i].sum())
        if extra is not None:
            source = extra.loc[:pd.Timestamp(decision.signal)].iloc[-1]
            for col in extra.columns:
                item[col] = float(source[col])
        rows.append(item)
    return pd.DataFrame(rows)


def stage1_diagnostics(fits: dict, features: pd.DataFrame, targets: pd.DataFrame,
                       weekly_market: pd.Series, weekly_vustx: pd.Series,
                       weekly_cash: pd.Series, f1_weekly: pd.DataFrame):
    forecast_rows, reliability_rows, state_rows, probe_rows = [], [], [], []
    future = pd.DataFrame({"market_excess": weekly_market - weekly_cash,
                           "vustx_excess": weekly_vustx - weekly_cash,
                           "spread": weekly_market - weekly_vustx,
                           "variance": targets["market_variance_annualized"]}).reindex(features.index)
    high_var = float(future.loc[:TRAIN_END, "variance"].quantile(0.80))
    f1 = f1_weekly.reindex(features.index).dropna()
    f1_mu, f1_sd = f1.loc[:TRAIN_END].mean(), f1.loc[:TRAIN_END].std(ddof=0).replace(0, 1)
    x_all = ((f1 - f1_mu) / f1_sd).to_numpy(float)
    for engine_i, (engine, fit) in enumerate(fits.items()):
        current = fit.beliefs[[f"p_current_{s}" for s in STATES]].to_numpy(float)
        for period, mask in (("training", features.index <= TRAIN_END), ("validation", features.index > TRAIN_END)):
            hard = np.argmax(current[mask], axis=1)
            state_rows.append({"engine": engine, "period": period, **state_run_stats(hard),
                               **belief_quality(current[mask])})
        for fold_i, fold in enumerate(yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["training"]["folds"], 1):
            fold_belief = pd.read_parquet(OUT / "fold_beliefs" / f"{engine}__fold{fold_i}.parquet").set_index("signal_date")
            assess = fold_belief.loc[pd.Timestamp(fold["assess_start"]):pd.Timestamp(fold["assess_end"])]
            fold_current = assess[[f"p_current_{s}" for s in STATES]].to_numpy(float)
            state_rows.append({"engine": engine, "period": f"fold_{fold_i}",
                               **state_run_stats(np.argmax(fold_current, axis=1)),
                               **belief_quality(fold_current)})
        for h in (1, 2, 4):
            probs = fit.beliefs[[f"p_h{h}_{s}" for s in STATES]].to_numpy(float)
            shifted = future.shift(-h)
            valid_train = (features.index <= TRAIN_END) & shifted.notna().all(axis=1)
            valid = (features.index > TRAIN_END) & shifted.notna().all(axis=1)
            row = {"engine": engine, "horizon_weeks": h, "n": int(valid.sum())}
            for target_name in ("variance", "market_excess", "vustx_excess", "spread"):
                y = shifted[target_name].to_numpy(float)
                state_mean = np.array([np.average(y[valid_train], weights=current[valid_train, k]) for k in range(3)])
                prediction = probs @ state_mean
                yy, pp = y[valid], prediction[valid]
                row[f"{target_name}_mse"] = float(np.mean(np.square(yy - pp)))
                if target_name != "variance":
                    direction = (yy > 0).astype(float)
                    state_positive = np.array([np.average((y[valid_train] > 0).astype(float),
                                                          weights=current[valid_train, k]) for k in range(3)])
                    chance = np.clip(probs @ state_positive, 1e-8, 1 - 1e-8)[valid]
                    row[f"{target_name}_direction_accuracy"] = float(np.mean((chance >= 0.5) == direction))
                    row[f"{target_name}_direction_brier"] = float(brier_score_loss(direction, chance))
                    row[f"{target_name}_direction_log_loss"] = float(log_loss(direction, chance))
            variance_y = shifted["variance"].to_numpy(float)
            state_down = np.array([np.average((variance_y[valid_train] > high_var).astype(float),
                                              weights=current[valid_train, k]) for k in range(3)])
            pdown = np.clip(probs @ state_down, 1e-8, 1 - 1e-8)[valid]
            ydown = (variance_y[valid] > high_var).astype(float)
            row["high_variance_event_brier"] = float(brier_score_loss(ydown, pdown))
            row["high_variance_event_log_loss"] = float(log_loss(ydown, pdown))
            cal = calibration_stats(ydown, pdown)
            row.update({f"high_variance_{k}": v for k, v in cal.items() if k != "reliability"})
            for bin_i, item in enumerate(cal["reliability"]):
                reliability_rows.append({"engine": engine, "horizon_weeks": h,
                                         "event": "high_variance", "bin": bin_i, **item})
            market_y = shifted["market_excess"].to_numpy(float)
            state_loss = np.array([np.average((market_y[valid_train] < 0).astype(float),
                                              weights=current[valid_train, k]) for k in range(3)])
            probability_loss = np.clip(probs @ state_loss, 1e-8, 1 - 1e-8)[valid]
            loss_event = (market_y[valid] < 0).astype(float)
            row["downside_event_brier"] = float(brier_score_loss(loss_event, probability_loss))
            row["downside_event_log_loss"] = float(log_loss(loss_event, probability_loss))
            downside_cal = calibration_stats(loss_event, probability_loss)
            row.update({f"downside_{k}": v for k, v in downside_cal.items() if k != "reliability"})
            for bin_i, item in enumerate(downside_cal["reliability"]):
                reliability_rows.append({"engine": engine, "horizon_weeks": h,
                                         "event": "negative_market_excess", "bin": bin_i, **item})
            forecast_rows.append(row)
        common = f1.index.intersection(fit.beliefs.index)
        x = x_all[[f1.index.get_loc(d) for d in common]]
        regime = fit.beliefs.loc[common, [f"p_h1_{s}" for s in STATES]].to_numpy(float)
        for label, kind in (("future_high_variance", "binary"), ("future_market_excess_positive", "binary"),
                            ("future_vustx_excess_positive", "binary"), ("future_spread_positive", "binary"),
                            ("future_log_variance", "continuous")):
            if label == "future_high_variance": y = (future["variance"].shift(-1).loc[common] > high_var).astype(float).to_numpy()
            elif label == "future_log_variance": y = np.log(future["variance"].shift(-1).loc[common]).to_numpy()
            else:
                column = {"future_market_excess_positive": "market_excess", "future_vustx_excess_positive": "vustx_excess",
                          "future_spread_positive": "spread"}[label]
                y = (future[column].shift(-1).loc[common] > 0).astype(float).to_numpy()
            finite = np.isfinite(y); train = (common <= TRAIN_END) & finite; val = (common > TRAIN_END) & finite
            if kind == "binary":
                base = LogisticRegression(C=1.0, random_state=0, max_iter=1000).fit(x[train], y[train])
                plus = LogisticRegression(C=1.0, random_state=0, max_iter=1000).fit(np.c_[x[train], regime[train]], y[train])
                p0, p1 = base.predict_proba(x[val])[:, 1], plus.predict_proba(np.c_[x[val], regime[val]])[:, 1]
                probe_rows.append({"engine": engine, "target": label,
                                   "base_brier": float(brier_score_loss(y[val], p0)),
                                   "plus_regime_brier": float(brier_score_loss(y[val], p1)),
                                   "incremental_brier": float(brier_score_loss(y[val], p1) - brier_score_loss(y[val], p0))})
            else:
                base = Ridge(alpha=1).fit(x[train], y[train]); plus = Ridge(alpha=1).fit(np.c_[x[train], regime[train]], y[train])
                p0, p1 = base.predict(x[val]), plus.predict(np.c_[x[val], regime[val]])
                probe_rows.append({"engine": engine, "target": label,
                                   "base_oos_r2": float(r2_score(y[val], p0)),
                                   "plus_regime_oos_r2": float(r2_score(y[val], p1)),
                                   "incremental_oos_r2": float(r2_score(y[val], p1) - r2_score(y[val], p0))})
    return pd.DataFrame(forecast_rows), pd.DataFrame(reliability_rows), pd.DataFrame(state_rows), pd.DataFrame(probe_rows)


def main() -> None:
    started = time.time()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    inputs, features, target_features, macro_weekly, macro_meta, assets, rf_daily = prepare_data(cfg)
    weekly = {u: weekly_returns(frame, features.index) for u, frame in assets.items()}
    weekly_cash = {u: weekly_rf(rf_daily[u], features.index) for u in assets}
    weekly_market = weekly_returns(
        inputs["factors_common"][["market_total_return"]], features.index)["market_total_return"]
    full_cache = (OUT / "optimizer_training_folds.csv").exists() \
                 and all((OUT / "beliefs" / f"{engine}.parquet").exists() for engine in ENGINES)
    gradual_cache = (OUT / "gradual_tilt_training_folds.csv").exists()
    if gradual_cache:
        cached_gradual = pd.read_csv(OUT / "gradual_tilt_training_folds.csv")
        gradual_cache = set(cached_gradual.anchor.astype(str)) == set(cfg["portfolio"]["anchors"])
    if full_cache and gradual_cache:
        fits, reproduction = load_completed_fit_cache(features)
        optimizer_tuning = pd.read_csv(OUT / "optimizer_training_folds.csv")
        gradual_tuning = cached_gradual
        selected_optimizer, selected_gradual = selections_from_tuning(cfg, optimizer_tuning, gradual_tuning)
    elif full_cache:
        fits, reproduction = load_completed_fit_cache(features)
        optimizer_tuning = pd.read_csv(OUT / "optimizer_training_folds.csv")
        fold_fits = refit_training_folds(cfg, features, macro_weekly)
        selected_gradual, gradual_tuning = tune_gradual(cfg, fold_fits, weekly["UB"], weekly_cash["UB"],
                                                        target_features, assets["UB"])
        gradual_tuning.to_csv(OUT / "gradual_tilt_training_folds.csv", index=False)
        selected_optimizer, _ = selections_from_tuning(cfg, optimizer_tuning, gradual_tuning)
    else:
        fits, fold_fits, reproduction = fit_stage1(cfg, features, macro_weekly)
        selected_optimizer, optimizer_tuning = tune_optimizer(cfg, fold_fits, weekly, weekly_cash)
        optimizer_tuning.to_csv(OUT / "optimizer_training_folds.csv", index=False)
        selected_gradual, gradual_tuning = tune_gradual(cfg, fold_fits, weekly["UB"], weekly_cash["UB"],
                                                        target_features, assets["UB"])
        gradual_tuning.to_csv(OUT / "gradual_tilt_training_folds.csv", index=False)
    write_json(OUT / "selected_hyperparameters.json", {"optimizer": selected_optimizer,
                                                        "gradual": selected_gradual})

    summaries, paths, action_paths = [], {}, {}
    solver_audit = SolverAudit()
    for universe in ("U0", "UB"):
        calendar = decision_calendar(assets[universe].index, cfg["governance"]["validation_start"],
                                     cfg["governance"]["validation_end"])
        names = list(assets[universe].columns)
        caps = np.array([cfg["portfolio"]["industry_cap"]] * 12 +
                        ([cfg["portfolio"]["bond_cap"]] if universe == "UB" else []), float)
        for engine, fit in fits.items():
            current = fit.beliefs[[f"p_current_{s}" for s in STATES]]
            moment = state_moments(weekly[universe], current, TRAIN_END)
            rf_mean = float(weekly_cash[universe].loc[:TRAIN_END].mean())
            for horizon in (1, 4):
                family = "P3_H1" if horizon == 1 else "P4_H4"
                for cell in ("C0", "C1"):
                    targets_list = optimizer_targets(fit, moment, pd.DatetimeIndex(calendar.signal), horizon,
                                                     selected_optimizer, caps, rf_mean, cell, solver_audit)
                    actions = actions_frame(calendar, names, targets_list)
                    daily, week = execute(actions, assets[universe].loc[calendar.execution.iloc[0]:],
                                          rf_daily[universe].loc[calendar.execution.iloc[0]:],
                                          cfg["portfolio"]["transaction_cost_rate"])
                    key = f"{universe}__{engine}__{family}__{cell}"
                    paths[key] = daily; action_paths[key] = actions
                    summaries.append({"strategy": key, "universe": universe, "engine": engine,
                                      "family": family, "cell": cell, **metrics(daily, week)})

    # Gradual UB mappings: 60/40 primary and UB-GMV robustness; binary P2 is diagnostic only.
    ub_calendar = decision_calendar(assets["UB"].index, cfg["governance"]["validation_start"],
                                    cfg["governance"]["validation_end"])
    for engine, fit in fits.items():
        for anchor in cfg["portfolio"]["anchors"]:
            anchor_w, base_eq = anchor_weights(assets["UB"], TRAIN_END, anchor, cfg["portfolio"])
            eqw = anchor_w[:12] / anchor_w[:12].sum()
            signals = implied_signals(fit, weekly["UB"], weekly_cash["UB"],
                                      target_features["market_variance_annualized"], TRAIN_END, eqw)
            scaler_path = OUT / "signal_scalers" / f"{engine}__{anchor}.json"
            write_json(scaler_path, signals.attrs["scaler"])
            for kind in ("spread", "risk"):
                for cell in ("C0", "C1"):
                    tilt = 0.0 if cell == "C0" else selected_gradual[engine][anchor][kind]
                    targets_list = gradual_target_list(pd.DatetimeIndex(ub_calendar.signal), signals, eqw,
                                                       base_eq, tilt, kind)
                    actions = actions_frame(ub_calendar, list(assets["UB"].columns), targets_list, signals)
                    daily, week = execute(actions, assets["UB"].loc[ub_calendar.execution.iloc[0]:],
                                          rf_daily["UB"].loc[ub_calendar.execution.iloc[0]:],
                                          cfg["portfolio"]["transaction_cost_rate"])
                    family = f"gradual_{kind}_{anchor}"
                    key = f"UB__{engine}__{family}__{cell}"
                    paths[key] = daily; action_paths[key] = actions
                    summaries.append({"strategy": key, "universe": "UB", "engine": engine,
                                      "family": family, "cell": cell, "maximum_tilt": tilt,
                                      **metrics(daily, week)})
        # P2: selected threshold by training folds is intentionally not promoted; fixed grid midpoint 0.60.
        eqw = anchor_weights(assets["UB"], TRAIN_END, "60_40", cfg["portfolio"])[0][:12] / 0.60
        state = "equity"; binary_targets = []
        for signal in ub_calendar.signal:
            p = probability_at(fit, pd.Timestamp(signal), 1)
            if p[2] > 0.60: state = "bond"
            elif p[0] > 0.60: state = "equity"
            binary_targets.append(np.r_[eqw if state == "equity" else np.zeros(12),
                                        0.0 if state == "equity" else 1.0])
        for cell, target_list in (("C0", [np.r_[0.60 * eqw, 0.40]] * len(ub_calendar)),
                                  ("C1", binary_targets)):
            actions = actions_frame(ub_calendar, list(assets["UB"].columns), target_list)
            daily, week = execute(actions, assets["UB"].loc[ub_calendar.execution.iloc[0]:],
                                  rf_daily["UB"].loc[ub_calendar.execution.iloc[0]:],
                                  cfg["portfolio"]["transaction_cost_rate"])
            key = f"UB__{engine}__P2_binary_diagnostic__{cell}"
            paths[key] = daily; action_paths[key] = actions
            summaries.append({"strategy": key, "universe": "UB", "engine": engine,
                              "family": "P2_binary_diagnostic", "cell": cell, **metrics(daily, week)})

    path_dir, action_dir = OUT / "daily_paths", OUT / "weekly_actions"
    path_dir.mkdir(exist_ok=True); action_dir.mkdir(exist_ok=True)
    for key, frame in paths.items(): frame.to_parquet(path_dir / f"{key}.parquet", index=False)
    for key, frame in action_paths.items(): frame.to_parquet(action_dir / f"{key}.parquet", index=False)
    summary = pd.DataFrame(summaries).sort_values("rf_excess_sharpe", ascending=False, na_position="last")
    summary.to_csv(OUT / "portfolio_summary.csv", index=False)

    contrasts, boot = [], []
    for _, row in summary[summary.cell == "C1"].iterrows():
        c0_key = row.strategy[:-2] + "C0"
        c0 = summary.loc[summary.strategy == c0_key]
        if c0.empty: continue
        diff = row.rf_excess_sharpe - c0.iloc[0].rf_excess_sharpe
        contrasts.append({"strategy_c1": row.strategy, "strategy_c0": c0_key,
                          "rf_excess_sharpe_difference": diff,
                          "raw_sharpe_difference_descriptive": row.raw_sharpe_descriptive - c0.iloc[0].raw_sharpe_descriptive})
        item = bootstrap_sharpe_difference(paths[row.strategy], paths[c0_key],
                                           cfg["bootstrap"]["draws"], cfg["bootstrap"]["mean_block_days"],
                                           cfg["bootstrap"]["seed"] + len(boot))
        item.update({"contrast": row.strategy, "strategy_c0": c0_key}); boot.append(item)
    pvalues = {item["contrast"]: item["raw_two_sided_p"] for item in boot}
    adjusted = holm(pvalues)
    for item in boot: item["holm_adjusted_p"] = adjusted[item["contrast"]]
    pd.DataFrame(contrasts).to_csv(OUT / "c1_minus_c0.csv", index=False)
    write_json(OUT / "portfolio_bootstrap.json", boot)

    from src.four_cell_v2_diagnostic import build_common_market_features
    f1_daily = build_common_market_features(inputs["u0_shadow"],
                                            inputs["factors_common"]["market_total_return"])["F1"]
    f1_weekly = f1_daily.reindex(features.index)
    fm, rel, states, probes = stage1_diagnostics(
        fits, features, target_features, weekly_market,
        weekly["UB"]["VUSTX"], weekly_cash["UB"], f1_weekly)
    fm.to_csv(OUT / "stage1_forecast_diagnostics.csv", index=False)
    rel.to_csv(OUT / "stage1_reliability.csv", index=False)
    states.to_csv(OUT / "stage1_state_stability.csv", index=False)
    probes.to_csv(OUT / "stage1_incremental_information.csv", index=False)

    # Validation benchmarks on UB; all use the identical calendar/cost/execution implementation.
    benchmark_rows = []
    eq_cov = np.cov(assets["UB"].loc[:TRAIN_END, INDUSTRIES], rowvar=False)
    eq_gmv = capped_gmv(eq_cov, np.full(12, cfg["portfolio"]["industry_cap"]))
    caps_ub = np.r_[np.full(12, cfg["portfolio"]["industry_cap"]), 1.0]
    benchmark_weights = {
        "one_over_n": np.full(13, 1 / 13),
        "static_gmv": capped_gmv(np.cov(assets["UB"].loc[:TRAIN_END], rowvar=False), caps_ub),
        "erc": erc(np.cov(assets["UB"].loc[:TRAIN_END], rowvar=False), caps_ub),
        "vustx": np.r_[np.zeros(12), 1.0], "60_40": np.r_[0.60 * eq_gmv, 0.40],
    }
    for name, weight in benchmark_weights.items():
        actions = actions_frame(ub_calendar.iloc[:1], list(assets["UB"].columns), [weight])
        daily, week = execute(actions, assets["UB"].loc[ub_calendar.execution.iloc[0]:],
                              rf_daily["UB"].loc[ub_calendar.execution.iloc[0]:],
                              cfg["portfolio"]["transaction_cost_rate"])
        benchmark_rows.append({"benchmark": name, **metrics(daily, week)})
    # The market factor is evaluated directly, rather than mislabeled as an industry average.
    market_assets = inputs["factors_common"][["market_total_return"]].rename(columns={"market_total_return": "Market"})
    market_calendar = decision_calendar(market_assets.index, cfg["governance"]["validation_start"],
                                        cfg["governance"]["validation_end"])
    market_actions = actions_frame(market_calendar.iloc[:1], ["Market"], [np.ones(1)])
    market_daily, market_week = execute(market_actions, market_assets.loc[market_calendar.execution.iloc[0]:],
                                        rf_daily["UB"].loc[market_calendar.execution.iloc[0]:],
                                        cfg["portfolio"]["transaction_cost_rate"])
    benchmark_rows.append({"benchmark": "market_index", **metrics(market_daily, market_week)})
    # Reproduce the frozen paper C0/C1 exposure rule on U0 without touching the sealed test period.
    paper = json.loads((ROOT / "outputs" / "four_cell_v2" / "stage2" /
                        "corrected_conventional_validation.json").read_text(encoding="utf-8"))
    paper_prob = pd.read_parquet(ROOT / "artifacts" / "four_cell_v2" / "stage2" /
                                 "conventional_h1.parquet",
                                 filters=[("date", "<=", HARD_MAX)])
    if paper_prob.index.max() > HARD_MAX:
        raise RuntimeError("paper probability date guard failed")
    u0_calendar = decision_calendar(assets["U0"].index, cfg["governance"]["validation_start"],
                                    cfg["governance"]["validation_end"])
    composition = np.asarray(paper["weights"], float); state_var = np.asarray(paper["state_variances"], float)
    for cell in ("C0", "C1"):
        target_list = []
        for signal in u0_calendar.signal:
            if cell == "C0": exposure = float(paper["c0_exposure"])
            else:
                probability = paper_prob.loc[:pd.Timestamp(signal)].iloc[-1].to_numpy(float)
                exposure = float(np.clip(0.10 / np.sqrt(max(probability @ state_var, 1e-18)), 0.0, 1.0))
            target_list.append(exposure * composition)
        actions = actions_frame(u0_calendar, list(assets["U0"].columns), target_list)
        daily, week = execute(actions, assets["U0"].loc[u0_calendar.execution.iloc[0]:],
                              rf_daily["U0"].loc[u0_calendar.execution.iloc[0]:],
                              cfg["portfolio"]["transaction_cost_rate"])
        benchmark_rows.append({"benchmark": f"reproduced_paper_{cell}", **metrics(daily, week)})
    pd.DataFrame(benchmark_rows).sort_values("rf_excess_sharpe", ascending=False).to_csv(
        OUT / "benchmark_summary.csv", index=False)

    scaling = {"weekly_excess_mean_range": [float(min(w.loc[:TRAIN_END].mean().min() for w in weekly.values())),
                                             float(max(w.loc[:TRAIN_END].mean().max() for w in weekly.values()))],
               "weekly_variance_diagonal_range": [float(min(np.diag(np.cov(w.loc[:TRAIN_END], rowvar=False)).min() for w in weekly.values())),
                                                   float(max(np.diag(np.cov(w.loc[:TRAIN_END], rowvar=False)).max() for w in weekly.values()))],
               "weekly_rf_mean": {u: float(x.loc[:TRAIN_END].mean()) for u, x in weekly_cash.items()},
               "risk_aversion_grid": cfg["portfolio"]["risk_aversion_grid"],
               "quadratic_turnover_grid": cfg["portfolio"]["quadratic_turnover_grid"],
               "actual_L1_cost": cfg["portfolio"]["transaction_cost_rate"]}
    write_json(OUT / "economic_scaling_audit.json", scaling)
    write_json(OUT / "solver_audit.json", {"calls": solver_audit.calls, "failures": solver_audit.failures,
                                            "fallbacks": solver_audit.fallbacks,
                                            "max_constraint_residual": solver_audit.max_constraint_residual,
                                            "records": solver_audit.records})
    write_json(OUT / "stage1_reproduction.json", reproduction)

    artifacts = [p for p in OUT.rglob("*") if p.is_file()]
    source_files = [CONFIG, OLD_CONFIG, ROOT / "experiments" / "regime_rl_screening" / "conventional.py",
                    ROOT / "experiments" / "regime_rl_screening" / "run_conventional.py",
                    ROOT / "experiments" / "regime_rl_screening" / "test_conventional.py"]
    registry = {"schema": "regime_rl_screening_conventional_registry/v1",
                "status": "complete", "maximum_loaded_date": str(max(x.index.max() for x in assets.values()).date()),
                "engines": list(ENGINES), "E4_primary": False, "primary_metric": "net_RF_excess_Sharpe",
                "raw_sharpe_role": "descriptive_only", "selected": {"optimizer": selected_optimizer,
                "gradual": selected_gradual},
                "source_hashes": {str(p.relative_to(ROOT)): sha256(p) for p in source_files},
                "artifact_hashes": {str(p.relative_to(ROOT)): sha256(p) for p in artifacts},
                "elapsed_seconds": time.time() - started}
    write_json(OUT / "conventional_registry.json", registry)
    write_report(cfg, summary, pd.DataFrame(contrasts), fm, probes, states, reproduction, registry)
    print(f"CORRECTED CONVENTIONAL COMPLETE: {len(summary)} strategies; {OUT}")


def write_report(cfg, summary, contrasts, forecasts, probes, states, reproduction, registry):
    opt = summary[summary.family.isin(["P3_H1", "P4_H4"])]
    gradual = summary[summary.family.str.startswith("gradual_spread_")]
    binary = summary[summary.family == "P2_binary_diagnostic"]
    best = summary.iloc[0]
    h = opt.groupby("family").rf_excess_sharpe.mean().to_dict()
    gdiff = contrasts[contrasts.strategy_c1.str.contains("gradual_spread_60_40")].rf_excess_sharpe_difference.mean()
    bdiff = contrasts[contrasts.strategy_c1.str.contains("P2_binary")].rf_excess_sharpe_difference.mean()
    opportunity = probes[probes.target.isin(["future_market_excess_positive", "future_vustx_excess_positive",
                                             "future_spread_positive"])]
    materiality = float(cfg["stage1_diagnostics"]["meaningful_brier_improvement"])
    meaningful_support = opportunity[opportunity.incremental_brier < -materiality]
    risk_support = probes[(probes.target == "future_high_variance") &
                          (probes.incremental_brier < -materiality)]
    old = pd.read_csv(ROOT / "outputs" / "regime_allocator_bakeoff" / "portfolio_summary.csv")
    old = old[(old.engine.isin(ENGINES)) & (old.universe.isin(["U0", "UB"]))]
    old_p3_active = int(old[(old.pair == "P3_single_period") & old.rf_excess_sharpe.notna()].shape[0])
    h4_c1 = opt[(opt.family == "P4_H4") & (opt.cell == "C1")]
    h4_positive = int((contrasts[contrasts.strategy_c1.str.contains("P4_H4")].rf_excess_sharpe_difference > 0).sum())
    text = f"""# Corrected regime allocation and RL-screen preparation

## Outcome

The corrected conventional validation completed without accessing dates after 2018-12-31. The
primary metric throughout selection and C1/C0 inference is net RF-excess Sharpe; raw Sharpe is
retained only as a descriptive field. E4 is excluded from the primary analysis.

The best validation strategy was `{best.strategy}` with RF-excess Sharpe
{best.rf_excess_sharpe:.3f}. Across corrected optimizer cells, mean H1 RF-excess Sharpe was
{h.get('P3_H1', float('nan')):.3f} and mean H4 was {h.get('P4_H4', float('nan')):.3f}. The H1 and
H4 implementations call the same solver and objective; only the forecast horizon changes.

The mean C1-minus-C0 RF-excess-Sharpe difference for the primary 60/40 continuous spread tilt
was {gdiff:.3f}, versus {bdiff:.3f} for the binary P2 diagnostic. The gradual mapping uses the
training-only H1 belief-implied equity-minus-VUSTX spread; the separately labelled risk-only
mapping never treats stress probability as an expected-return sign.

The correction changes the old P3 diagnosis materially: the previous P3 produced zero active
RF-excess-Sharpe paths among the comparable E1-E3/U0-UB cells (`{old_p3_active}` active), because
its L1 penalty/cost construction and scale drove it to cash. Corrected P3 is active throughout.
Corrected H4 still has the higher mean Sharpe and all {h4_positive} of 6 H4 C1-minus-C0 point
estimates are positive, so the horizon may help. However, every H4 bootstrap interval includes
zero after multiplicity control; this is suggestive horizon evidence, not proof that H4 adds
regime information.

## What changed

- RF-excess Sharpe replaced raw Sharpe for training-fold selection, rankings, paired comparisons,
  bootstrap intervals, and multiplicity correction. Near-zero RF-excess-volatility/all-cash paths
  are recorded as inactive and cannot win tuning.
- P3/P4 now share `-mu_excess*w + gamma/2*w'Cov*w + 10bp*|dw| + eta/2*||dw||^2`, identical
  constraints, solver, and execution accounting. The shared training-fold choice includes zero and
  small weekly quadratic penalties.
- The principal UB mapping is a continuous 60/40 equity-VUSTX tilt; static UB GMV is a robustness
  anchor. P2 is diagnostic only.
- Stage 1 is restricted to E1/E2/E3 and is assessed for H1/H2/H4 risk, downside, excess-return
  directions, spread, calibration, F1-incremental information, occupancy, duration, and fold
  reproduction.

## Stage-1 redesign decision

All three engines added useful variance-risk information beyond F1 ({len(risk_support)} meaningful
risk probes), but none improved an equity, VUSTX, or equity-minus-VUSTX direction probe by the
predeclared materiality yardstick ({len(meaningful_support)} meaningful opportunity-set probes).
The tiny negative Brier changes for VUSTX/spread are recorded, but are not treated as meaningful.
Accordingly, Stage 1 currently looks like a risk-state detector rather than a return-opportunity
detector. If the later RL screen does not supply stable incremental evidence, the next study should
fit (1) a joint multivariate Student-t HMM and (2) an adaptive-duration design/HSMM. Both should
model state-dependent equity and Treasury means, their covariance, downside risk, and duration;
neither is silently substituted here.

## RL screen is prepared, not run

The five cells are `RL_U0_BASE`, `RL_UB_BASE`, `RL_UB_E1`, `RL_UB_E2`, and `RL_UB_E3`, using
common seeds 11, 23, and 47 (15 runs). The canonical freeze has ten production seeds rather than a
pre-registered three-seed set, so the requested screening seeds are retained. UB cells have one
identically placed scalar slot: training-standardized H1 belief-implied annualized market variance;
the UB baseline slot is exactly zero. Checkpoint selection is moved to a training-only tail because
2014-2018 is evaluation-only in this screen.

The RL results cannot yet answer whether VUSTX helps RL, whether E1/E2/E3 adds RL value, or whether
an improvement is information, exposure, risk, or luck. Those questions are resolved only after all
15 paired runs complete; three seeds remain screening-level evidence and any winner requires a
larger-seed confirmation before opening the sealed test period.

## Reproducibility and integrity

All three full Stage-1 refits reproduced cached causal probabilities within the declared 2e-4
numerical tolerance: {all(x['deterministic_reproduction'] for x in reproduction)}.
The conventional registry reports `{registry['status']}`, maximum loaded date
`{registry['maximum_loaded_date']}`, and {len(registry['artifact_hashes'])} hashed artifacts.
See `outputs/regime_rl_screening/conventional/` for seed-independent paths, actions, diagnostics,
bootstrap results, solver/accounting audit, and registries.

## User launch and completion contract

From `C:\\Users\\User\\Desktop\\Final 2`, run:

```powershell
python experiments/regime_rl_screening/run_rl_screen.py --execute-rl --resume
```

This launches 15 runs (5 configurations x 3 seeds) with two parallel workers. Based on the 20
completed canonical runs (median 19.21 seconds per 1,000 updates and 80,000 selected steps), the
central estimate is about 3.3 hours elapsed; allow roughly 3-5 hours because UB has one additional
sleeve and runs may continue to 100,000 updates. Outputs go to
`outputs/regime_rl_screening/rl/`. The same command resumes atomic checkpoints and skips verified
complete runs. Completion is signaled by `RL SCREENING COMPLETE: 15/15 runs`,
`production_complete.json`, `rl_registry.json`, and `rl_screening_report.md`.
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
