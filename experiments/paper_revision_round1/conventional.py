"""Registered bounded conventional comparisons in the isolated round-one namespace.

Run: python -m experiments.paper_revision_round1.conventional
The retained historical solver and its settings are imported read-only. All
training covariance objects, paths, costs and inference are rebuilt here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from experiments.final_methodology_run.common import SLEEVES, TRAIN_END
from experiments.final_methodology_run.conventional import capped_gmv, weekly_returns, apply_band
from experiments.final_methodology_run.panel_env import build_panel, action_to_effective, effective_to_action
from .core import ROOT, HIST, OUT, digest, write_json
from .statistics import (portfolio_metrics, paired_inference, annual_metrics,
                         annual_and_loyo_contrasts, weekly_excess, sharpe)

DEST = OUT / "conventional"
PRINCIPAL = ("C0", "C1-z", "Cmean-z")
CONFIGS = {
    "C0": (0., "none"), "C1-z": (.25, "S1"), "Cmean-z": (.25, "mean_S1"),
    "C1-prob": (.25, "S4"), "Cmean-prob": (.25, "mean_S4"),
    "C1-z-lambda0.10": (.10, "S1"), "Cmean-z-lambda0.10": (.10, "mean_S1"),
    "C1-z-lambda0.50": (.50, "S1"), "Cmean-z-lambda0.50": (.50, "mean_S1"),
}
CONTRASTS = {
    "C1-z-C0": ("C1-z", "C0"), "C1-z-Cmean-z": ("C1-z", "Cmean-z"),
    "C1-prob-Cmean-prob": ("C1-prob", "Cmean-prob"),
    "C1-z-lambda0.10-Cmean-z-lambda0.10": ("C1-z-lambda0.10", "Cmean-z-lambda0.10"),
    "C1-z-lambda0.50-Cmean-z-lambda0.50": ("C1-z-lambda0.50", "Cmean-z-lambda0.50"),
}


def checked_gmv(cov):
    if cov.shape != (13, 13) or not np.isfinite(cov).all():
        raise ValueError("invalid covariance")
    w = capped_gmv(cov)
    if not np.isfinite(w).all() or abs(w.sum() - 1) > 1e-10 or np.min(w) < -1e-12:
        raise RuntimeError("conventional feasibility failure")
    if np.max(w[:12]) > .2 + 1e-10 or w[12] > 1 + 1e-10 or abs(w[-1]) > 1e-12:
        raise RuntimeError("conventional caps or full-investment failure")
    return w


def covariance_objects(stage, data):
    weekly = weekly_returns(data["u1"])
    prob = pd.DataFrame(stage["p"], index=pd.DatetimeIndex(stage["signals"].signal_date))
    common = weekly.index[weekly.index <= TRAIN_END].intersection(prob.index[prob.index <= TRAIN_END])
    arr = weekly.loc[common].to_numpy(float)
    pooled = LedoitWolf().fit(arr).covariance_
    states = []
    for state in (0, 1):
        weights = prob.loc[common, state].to_numpy(float).copy()
        weights /= weights.sum()
        mu = weights @ arr
        cov = ((arr - mu) * weights[:, None]).T @ (arr - mu)
        states.append(.75 * cov + .25 * pooled)
    train = np.asarray(pd.DatetimeIndex(stage["signals"].signal_date) <= pd.Timestamp(TRAIN_END))
    means = {"S1": float(np.mean(stage["z"][train])), "S4": float(np.mean(stage["s4"][train]))}
    artifact = {"schema": "round1_conventional_covariances/v1", "fit_end": TRAIN_END,
                "training_weekly_rows": len(common), "training_first": str(common.min().date()),
                "training_last": str(common.max().date()), "training_dates": [str(d.date()) for d in common],
                "assets": list(SLEEVES), "pooled_ledoit_wolf": pooled.tolist(),
                "state_covariances_shrunk_75_25": np.asarray(states).tolist(),
                "state_weight_sums": [float(prob.loc[common, s].sum()) for s in (0, 1)],
                "constant_training_means": means,
                "mean_rows": int(train.sum()), "inner_shrinkage": .25,
                "belief_path": "corrected fitted numerical coordinate order, retained numerical HMM",
                "rolling_window": 52, "industry_cap": .2, "VUSTX_cap": 1.,
                "solver": "retained capped_gmv scipy SLSQP ftol1e-12 maxiter1500; variance diagonal scaling",
                "test_or_validation_fit_inputs": False}
    return weekly, np.asarray(states), means, artifact


def build_targets(panel, stage, data, partitions=("validation", "test")):
    """Return raw optimizer candidates; target bands and true no-trade run separately."""
    weekly, states, means, artifact = covariance_objects(stage, data)
    signal_dates = pd.DatetimeIndex(stage["signals"].signal_date)
    s1 = pd.Series(stage["z"], index=signal_dates)
    s4 = pd.Series(stage["s4"], index=signal_dates)
    targets = {}
    for partition in partitions:
        rows = panel["partitions"][partition]
        targets[partition] = {name: [] for name in CONFIGS}
        for row in rows:
            signal = panel["signals"][row]
            history = weekly.loc[:signal].tail(52)
            if len(history) != 52 or history.index.max() > signal:
                raise RuntimeError("rolling covariance lookback contract")
            base = LedoitWolf().fit(history.to_numpy(float)).covariance_
            for name, (lam, mapping) in CONFIGS.items():
                if lam == 0:
                    cov = base
                else:
                    u = {"S1": s1.loc[signal], "S4": s4.loc[signal],
                         "mean_S1": means["S1"], "mean_S4": means["S4"]}[mapping]
                    if not 0 <= u <= 1:
                        raise RuntimeError("raw covariance mixture mapping outside [0,1]")
                    cov = (1 - lam) * base + lam * ((1 - u) * states[0] + u * states[1])
                targets[partition][name].append(checked_gmv(cov))
        targets[partition] = {name: np.asarray(x) for name, x in targets[partition].items()}
        print(f"optimizer candidates complete {partition}: {len(rows)} decisions x {len(CONFIGS)}", flush=True)
    return targets, artifact


def _normalized_target(target):
    # Same action/effective conversions as original evaluate_actions/PortfolioEnv.
    action = effective_to_action(target)
    action = effective_to_action(action_to_effective(action))
    return action_to_effective(action)


def evaluate_targets(panel, partition, name, targets, cost_bp=10, clock="T0", rule="target_update"):
    if clock not in ("T0", "T1") or rule not in ("target_update", "no_trade"):
        raise ValueError("unknown execution clock/trading rule")
    ids = panel["partitions"][partition]
    if np.asarray(targets).shape != (len(ids), 14):
        raise ValueError("candidate target dimensions differ from partition")
    to_execute = apply_band(targets) if rule == "target_update" else np.asarray(targets)
    holdings = np.r_[np.zeros(13), 1.]
    daily, intervals = [], []
    wealth = 1.
    for decision, (row, candidate) in enumerate(zip(ids, to_execute)):
        start, end = int(panel["starts"][row]), int(panel["ends"][row])
        if end <= start:
            raise RuntimeError("empty holding interval")
        target = _normalized_target(candidate)
        pretrade = holdings.copy()
        if clock == "T0":
            distance = float(np.abs(target[:13] - pretrade[:13]).sum())
            trade = rule != "no_trade" or distance >= .02
            turnover = distance if trade else 0.
            cost = cost_bp / 10000 * turnover
            current = target.copy() if trade else holdings.copy()
            executed_target = current.copy()
            interval_wealth = 1 - cost
        else:
            current = holdings.copy()
            interval_wealth = 1.
        gross, net = [], []
        for i in range(start, end):
            weights = current.copy()
            g = float(current[:13] @ panel["returns"][i] + current[-1] * panel["rf"][i])
            before = interval_wealth
            interval_wealth *= 1 + g
            if 1 + g <= 0:
                raise RuntimeError("insolvent portfolio")
            current = np.r_[current[:13] * (1 + panel["returns"][i]) / (1 + g),
                            current[-1] * (1 + panel["rf"][i]) / (1 + g)]
            if i == start and clock == "T1":
                pretrade = current.copy()
                distance = float(np.abs(target[:13] - pretrade[:13]).sum())
                trade = rule != "no_trade" or distance >= .02
                turnover = distance if trade else 0.
                cost = cost_bp / 10000 * turnover
                interval_wealth *= 1 - cost
                if trade:
                    current = target.copy()
                executed_target = current.copy()
            nr = interval_wealth - 1 if i == start else interval_wealth / before - 1
            gross.append(g)
            net.append(nr)
            wealth *= 1 + nr
            daily.append({"strategy": name, "partition": partition, "date": panel["dates"][i],
                          "decision": decision, "gross_return": g, "net_return": nr,
                          "risk_free_return": panel["rf"][i], "transaction_cost": cost if i == start else 0.,
                          "wealth": wealth, "risky_exposure": float(weights[:13].sum()),
                          "cash_weight": weights[-1], "clock": clock, "cost_bp": cost_bp, "trading_rule": rule,
                          **{f"weight_{s}": weights[k] for k, s in enumerate(SLEEVES)}})
        holdings = current
        intervals.append({"strategy": name, "partition": partition,
                          "signal_date": panel["signals"][row], "execution_date": panel["executions"][row],
                          "holding_end_date": panel["dates"][end - 1], "gross_return": float(np.prod(1 + np.asarray(gross)) - 1),
                          "net_return": float(np.prod(1 + np.asarray(net)) - 1),
                          "risk_free_return": float(np.prod(1 + panel["rf"][start:end]) - 1),
                          "ending_wealth": wealth, "turnover": turnover, "cost_fraction": cost,
                          "candidate_to_holdings_risky_l1": distance, "trade_executed": trade,
                          "clock": clock, "cost_bp": cost_bp, "trading_rule": rule,
                          "cost_date": panel["dates"][start],
                          "cost_time": "before full date return" if clock == "T0" else "after full date return, at close",
                          "z_t": panel["z_raw"][row],
                          **{f"pretrade_{s}": pretrade[k] for k, s in enumerate(SLEEVES)}, "pretrade_cash": pretrade[-1],
                          **{f"target_{s}": executed_target[k] for k, s in enumerate(SLEEVES)}, "target_cash": executed_target[-1],
                          **{f"candidate_{s}": target[k] for k, s in enumerate(SLEEVES)}})
    d, w = pd.DataFrame(daily), pd.DataFrame(intervals)
    if not np.isfinite(d.select_dtypes("number")).all().all() or not np.isfinite(w.select_dtypes("number")).all().all():
        raise RuntimeError("nonfinite portfolio path")
    if abs(d.transaction_cost.sum() - w.cost_fraction.sum()) > 1e-12:
        raise RuntimeError("cost crossfoot failure")
    if abs(d.wealth.iloc[-1] - np.prod(1 + d.net_return)) > 1e-10:
        raise RuntimeError("wealth crossfoot failure")
    if np.max(np.abs(d[[f"weight_{s}" for s in SLEEVES]].sum(axis=1) + d.cash_weight - 1)) > 1e-10:
        raise RuntimeError("drift normalization failure")
    # Caps apply to chosen targets. Drift and skipped trades can exceed caps.
    if np.max(w[[f"candidate_{s}" for s in SLEEVES[:12]]].to_numpy()) > .2 + 1e-10:
        raise RuntimeError("candidate industry cap failure")
    return d, w


def technical_tests():
    """Analytic first/interior/final clocks, multiplicative cost and actual no-trade."""
    dates = pd.bdate_range("2020-01-06", periods=5)
    returns = np.zeros((5, 13)); returns[:, 12] = [.1, .2, -.1, .05, .1]
    panel = {"dates": dates, "returns": returns, "rf": np.zeros(5),
             "signals": pd.DatetimeIndex(["2020-01-03", "2020-01-07", "2020-01-09"]),
             "executions": dates[[0, 2, 4]], "starts": np.array([0, 2, 4]), "ends": np.array([2, 4, 5]),
             "partitions": {"test": np.arange(3)}, "z_raw": np.zeros(3)}
    t = np.tile(np.r_[np.zeros(12), 1., 0.], (3, 1))
    d0, w0 = evaluate_targets(panel, "test", "analytic", t, clock="T0")
    d1, w1 = evaluate_targets(panel, "test", "analytic", t, clock="T1")
    np.testing.assert_allclose(d0.wealth.iloc[-1], .999 * 1.1 * 1.2 * .9 * 1.05 * 1.1, rtol=0, atol=1e-13)
    np.testing.assert_allclose(d1.wealth.iloc[-1], .999 * 1.2 * .9 * 1.05 * 1.1, rtol=0, atol=1e-13)
    np.testing.assert_allclose(d1.net_return.iloc[0], -.001, rtol=0, atol=1e-14)
    np.testing.assert_allclose(w1.cost_fraction.iloc[0], .001, rtol=0, atol=1e-14)
    np.testing.assert_allclose(d1.net_return.iloc[2], -.1, rtol=0, atol=1e-14)
    assert d1.cash_weight.iloc[0] == 1 and d1.weight_VUSTX.iloc[1] == 1
    # Close on the final one-day interval still processes old holdings and cost.
    tf = t.copy(); tf[-1] = np.r_[np.full(12, 1 / 12), 0., 0.]
    df, wf = evaluate_targets(panel, "test", "final", tf, clock="T1")
    np.testing.assert_allclose(df.net_return.iloc[-1], 1.1 * .998 - 1, atol=1e-14)
    assert wf.turnover.iloc[-1] == 2 and df.weight_VUSTX.iloc[-1] == 1
    # A fixed mixed portfolio has drift. Retained target-update rebalances it;
    # true no-trade skips when candidate-to-drift distance is below strict .02.
    p = dict(panel); p["returns"] = returns * .01
    mix = np.tile(np.r_[np.full(12, .05), .4, 0.], (3, 1))
    da, wa = evaluate_targets(p, "test", "band", mix)
    dn, wn = evaluate_targets(p, "test", "no_trade", mix, rule="no_trade")
    assert wa.turnover.iloc[1] > 0 and wn.turnover.iloc[1] == 0 and wn.cost_fraction.iloc[1] == 0
    assert not wn.trade_executed.iloc[1]
    assert dn.weight_VUSTX.iloc[2] != da.weight_VUSTX.iloc[2]
    # Strict threshold: exactly .02 is a trade, lower distances skip.
    candidate = np.r_[np.full(12, .05), .4, 0.]
    banded = apply_band(np.stack([candidate, candidate + np.r_[.004, np.zeros(11), -.004, 0.]]))
    np.testing.assert_array_equal(banded[0], banded[1])
    return {"analytic_first_interior_final_T0_T1": "passed", "multiplicative_cost": "passed",
            "cash_start": "passed", "target_update_vs_true_no_trade": "passed",
            "finite_normalized_capped_targets": "checked on every solver result and evaluated path"}


def _save_path(name, partition, clock, rule, bp, d, w):
    base = f"{name}__{partition}__{clock}__{rule}__cost{bp:02d}bp"
    d.to_parquet(DEST / "paths" / f"{base}__daily.parquet", index=False)
    w.to_parquet(DEST / "paths" / f"{base}__weekly.parquet", index=False)


def run_all():
    started = time.monotonic()
    registry_path = OUT / "candidate_registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if set(CONFIGS) != {c["id"] for c in registry["candidates"] if c["family"] == "conventional_T0"}:
        raise RuntimeError("candidate set differs from pre-evaluation registry")
    identity = {"schema": "round1_conventional/v1", "registry_sha256": digest(registry_path),
                "configs": CONFIGS, "cost_bp": [0, 5, 10, 25, 50], "bootstrap_seed": 20261002}
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "paths").mkdir(exist_ok=True)
    old_identity = DEST / "run_identity.json"
    if old_identity.exists() and json.loads(old_identity.read_text()) != json.loads(json.dumps(identity)):
        raise RuntimeError("existing conventional output identity mismatch")
    write_json(old_identity, identity)
    tests = technical_tests()
    write_json(DEST / "technical_tests.json", tests)
    from .signal import build_corrected
    data, stage = build_corrected(write=False)
    panel = build_panel(data, stage, write_timing=False)
    input_digest = hashlib.sha256()
    for values in (panel["returns"], panel["rf"], stage["p"], stage["z"], stage["s4"],
                   panel["signals"].asi8, panel["starts"], panel["ends"]):
        input_digest.update(np.ascontiguousarray(values).tobytes())
    inputs = {"numerical_inputs_sha256": input_digest.hexdigest(),
              "historical_model_sha256": digest(HIST / "stage1/stage1_model.npz"),
              "historical_transforms_sha256": digest(HIST / "stage1/stage1_transforms.json"),
              "corrected_contract_sha256": digest(OUT / "signal/signal_contract.json")}
    inputs_path = DEST / "optimizer_inputs.json"
    if inputs_path.exists() and json.loads(inputs_path.read_text()) != inputs:
        raise RuntimeError("cached optimizer target input identity mismatch")
    write_json(inputs_path, inputs)
    target_file = DEST / "optimizer_targets.npz"
    if target_file.exists():
        with np.load(target_file) as z:
            targets = {part: {name: z[f"{part}|{name}"] for name in CONFIGS} for part in ("validation", "test")}
        artifact = json.loads((DEST / "training_covariances.json").read_text())
    else:
        targets, artifact = build_targets(panel, stage, data)
        np.savez_compressed(target_file, **{f"{part}|{name}": x for part, values in targets.items() for name, x in values.items()})
        write_json(DEST / "training_covariances.json", artifact)
    metrics_rows, inference_rows, annual_rows, loyo_rows, target_rows = [], [], [], [], []
    reuse_rows, benchmark_rows, rule_rows, examples, shared_clock_rows = [], [], [], [], []
    for partition in ("validation", "test"):
        paths, main_paths = {}, {}
        for name, cand in targets[partition].items():
            for clock, rule, bp in [("T0", "target_update", 10)] + (
                [("T0", "target_update", bp) for bp in (0, 5, 25, 50)] +
                [("T0", "no_trade", 10), ("T1", "target_update", 10)] if name in PRINCIPAL else []):
                d, w = evaluate_targets(panel, partition, name, cand, bp, clock, rule)
                if name == "C0" and bp == 10 and rule == "target_update":
                    from .environment import evaluate_policy
                    banded = apply_band(cand)
                    shared_d, _, _ = evaluate_policy(panel, partition, "R0", name,
                        lambda obs, i, t=banded: effective_to_action(t[i]), cost_bp=bp, clock=clock)
                    err = float(np.max(np.abs(shared_d.net_return.to_numpy() - d.net_return.to_numpy())))
                    if err > 1e-12:
                        raise RuntimeError(f"shared RL/conventional clock differs: {clock}/{partition}/{err}")
                    shared_clock_rows.append({"partition": partition, "clock": clock, "max_net_return_error": err})
                _save_path(name, partition, clock, rule, bp, d, w)
                rowspec = {"strategy": name, "partition": partition, "clock": clock, "trading_rule": rule, "cost_bp": bp}
                paths[(name, clock, rule, bp)] = d
                metrics_rows.append({**rowspec, **portfolio_metrics(d, w)})
                if bp == 10 and clock == "T0" and rule == "target_update":
                    main_paths[name] = {0: d}
                    annual_rows.extend([{**rowspec, **row} for row in annual_metrics(d, w).to_dict("records")])
                    ww = w.copy(); ww["raw_candidate_hash"] = digest(target_file)
                    target_rows.extend(ww.to_dict("records"))
                if name in PRINCIPAL and bp == 10:
                    for idx, label in ((0, "first"), (len(w) // 2, "interior"), (len(w) - 1, "final")):
                        examples.append({"example": label, **rowspec, **w.iloc[idx].to_dict()})
                if rule == "no_trade":
                    rule_rows.append({**rowspec, "trade_count": int(w.trade_executed.sum()), "skipped_trade_count": int((~w.trade_executed).sum()),
                                      "target_update_trade_count": len(w), "rebalance_rule": "candidate risky L1 distance to current drifted holdings strictly below .02 skips trade and cost"})
        inf = paired_inference(main_paths, CONTRASTS)
        inference_rows.extend([{ "partition": partition, "clock": "T0", "trading_rule": "target_update", "cost_bp": 10, **r} for r in inf.to_dict("records")])
        loyo_rows.extend([{ "partition": partition, "clock": "T0", "trading_rule": "target_update", "cost_bp": 10, **r}
                          for r in annual_and_loyo_contrasts(main_paths, CONTRASTS).to_dict("records")])
        for clock, rule, bp in [("T0", "target_update", bp) for bp in (0, 5, 25, 50)] + [("T0", "no_trade", 10), ("T1", "target_update", 10)]:
            matched = {name: {0: paths[(name, clock, rule, bp)]} for name in PRINCIPAL}
            con = {k: v for k, v in CONTRASTS.items() if all(name in PRINCIPAL for name in v)}
            if bp == 10:
                inf = paired_inference(matched, con)
                inference_rows.extend([{ "partition": partition, "clock": clock, "trading_rule": rule, "cost_bp": bp, **r} for r in inf.to_dict("records")])
                loyo_rows.extend([{ "partition": partition, "clock": clock, "trading_rule": rule, "cost_bp": bp, **r}
                                  for r in annual_and_loyo_contrasts(matched, con).to_dict("records")])
            else:
                for comparison, (a, b) in con.items():
                    point = float(sharpe(weekly_excess(matched[a][0])) - sharpe(weekly_excess(matched[b][0])))
                    inference_rows.append({"partition": partition, "clock": clock, "trading_rule": rule, "cost_bp": bp,
                                           "comparison": comparison, "estimate": point, "uncertainty": "frozen_evaluation_cost_point_sensitivity"})
        # Historical C0 is unaffected by repaired states: numerical equivalence.
        hist_d = pd.read_parquet(HIST / "paths" / f"C0_S1_pair__{partition}__daily.parquet")
        new_d = main_paths["C0"][0]
        if not pd.DatetimeIndex(hist_d.date).equals(pd.DatetimeIndex(new_d.date)):
            raise RuntimeError("C0 historical calendar differs")
        error = float(np.max(np.abs(hist_d.net_return.to_numpy() - new_d.net_return.to_numpy())))
        if error > 1e-12:
            raise RuntimeError(f"C0 historical reproduction failure {partition}: {error}")
        reuse_rows.append({"partition": partition, "strategy": "C0", "net_return_max_abs_error": error,
                           "historical_daily_sha256": digest(HIST / "paths" / f"C0_S1_pair__{partition}__daily.parquet"), "equivalent": True})
        for benchmark in ("C0_GMV_U1", "U1_equal_weight", "weekly_60_40", "FF_total_market", "risk_free_cash", "C0_S1_pair", "C1_S1_U1"):
            dp, wp = [HIST / "paths" / f"{benchmark}__{partition}__{kind}.parquet" for kind in ("daily", "weekly")]
            bd, bw = pd.read_parquet(dp), pd.read_parquet(wp)
            benchmark_rows.append({"strategy": benchmark, "partition": partition, "provenance": str(dp.relative_to(ROOT)), "daily_sha256": digest(dp),
                                   "cost_convention": "frictionless published reference; zero turnover and costs" if benchmark in ("FF_total_market", "risk_free_cash") else "10bp per risky L1 turnover, weekly traded from cash; original T0 accounting",
                                   "scope": "preserved historical comparator" if benchmark == "C1_S1_U1" else "retained equivalent benchmark",
                                   **portfolio_metrics(bd, bw)})
        print(f"all conventional paths and inference complete {partition}", flush=True)
    tables = {"portfolio_metrics.csv": metrics_rows, "bootstrap_inference.csv": inference_rows,
              "annual_portfolio_metrics.csv": annual_rows, "annual_and_loyo_contrasts.csv": loyo_rows,
              "decision_targets.csv": target_rows, "retained_benchmark_metrics.csv": benchmark_rows,
              "no_trade_execution_counts.csv": rule_rows, "timing_examples.csv": examples,
              "historical_C0_reproduction.csv": reuse_rows,
              "shared_environment_clock_equivalence.csv": shared_clock_rows}
    for filename, rows in tables.items():
        pd.DataFrame(rows).to_csv(DEST / filename, index=False)
    write_json(DEST / "results.json", {"metrics": metrics_rows, "inference": inference_rows,
               "C0_reproduction": reuse_rows, "no_trade_counts": rule_rows, "covariance_training": artifact,
               "interpretation": "nominal historical-sample comparisons; fully invested capped conventional action space differs from cash-capable uncapped RL"})
    write_report()
    write_json(DEST / "complete.json", {"schema": "round1_conventional_complete/v1", "status": "COMPLETE",
               "optimizer_configs": len(CONFIGS), "path_pairs": len(metrics_rows), "elapsed_seconds": time.monotonic() - started,
               "tests": tests, "registry_sha256": digest(registry_path), "targets_sha256": digest(target_file),
               "shared_environment_clock_equivalence": shared_clock_rows,
               "source_sha256": digest(Path(__file__)), "tables": {n: digest(DEST / n) for n in tables},
               "optimizer_inputs": inputs,
               "retained_source_dependencies": {name: digest(ROOT / name) for name in (
                   "experiments/final_methodology_run/conventional.py", "experiments/final_methodology_run/panel_env.py",
                   "experiments/final_methodology_run/common.py")},
               "source_manifest": {str(Path(__file__).relative_to(ROOT)): digest(Path(__file__)),
                                   "experiments/paper_revision_round1/statistics.py": digest(ROOT / "experiments/paper_revision_round1/statistics.py")}})
    return pd.DataFrame(metrics_rows)


def _fmt(x, digits=4):
    return "NA" if x is None or pd.isna(x) else f"{x:.{digits}f}"


def write_report():
    m = pd.read_csv(DEST / "portfolio_metrics.csv")
    inf = pd.read_csv(DEST / "bootstrap_inference.csv")
    covariance = json.loads((DEST / "training_covariances.json").read_text())
    counts = pd.read_csv(DEST / "no_trade_execution_counts.csv")
    hist = pd.read_csv(DEST / "retained_benchmark_metrics.csv")
    lines = ["# Round-one conventional results", "",
             "All nine registered covariance configurations, three genuine no-trade sensitivities, the principal frozen cost grid, and principal delayed-closing execution sensitivity are completed for validation 2014–2018 and retrospective evaluation 2019–2025. No candidate was selected or expanded using evaluation performance. Historical files remain unchanged.", "",
             "The corrected live signal adds no established conventional Sharpe benefit in this registered matrix. At the main 25% outer weight, evaluation C1-z–Cmean-z is −0.004582 (95% four-week conditional bootstrap interval [−0.024445, 0.014859], nominal p=0.6363). C1-z–C0 is −0.013005 [−0.095919, 0.058061]. Every registered live-minus-mean point estimate is negative in both samples; the main four-week intervals contain zero. This is evidence about the score within this specified allocator, not equivalence or absence of all possible predictive value.", "",
             "The historical SLSQP capped GMV optimizer, 52-week rolling Ledoit–Wolf covariance, 20% industry caps, 100% VUSTX cap, 25% inner training-state shrinkage and strict 2% target-update band are retained. C1-z mixes covariances using raw corrected S1=(pA)q; the name z does not mean the standardized actor coordinate. Outer weights are 0.10, 0.25 and 0.50. Cmean fixes the same mapping to its training mean. These portfolios are fully invested in risky sleeves and have no cash exposure rule.", "",
             f"Corrected state covariance objects use {covariance['training_weekly_rows']} training weeks, {covariance['training_first']} to {covariance['training_last']}. Constant S1={covariance['constant_training_means']['S1']:.10f}, S4={covariance['constant_training_means']['S4']:.10f}; {covariance['mean_rows']} training signal rows determine the means. All fitting ends by 2013-12-31.", "",
             "## Registered main levels", "",
             "Weekly Sharpe separately compounds net and RF returns within ISO weeks, subtracts the gross factors and annualizes by √52 with sample SD. Boundary partial weeks are retained. CAGR and daily volatility use 252 daily observations per year. Summed cost fractions are contemporaneous fractions, not a terminal wealth loss.", "",
             "| Sample | Strategy | Weekly excess Sharpe | Daily excess Sharpe | CAGR | Terminal wealth | Max drawdown | Turnover/year | Sum costs | Treasury mean |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    main = m[(m.clock == "T0") & (m.trading_rule == "target_update") & (m.cost_bp == 10)]
    for row in main.itertuples():
        lines.append(f"| {row.partition} | {row.strategy} | {_fmt(row.weekly_excess_sharpe)} | {_fmt(row.daily_excess_sharpe)} | {_fmt(row.cagr)} | {_fmt(row.terminal_wealth)} | {_fmt(row.maximum_drawdown)} | {_fmt(row.annualized_turnover)} | {_fmt(row.summed_contemporaneous_cost_fractions)} | {_fmt(row.mean_vustx)} |")
    lines.extend(["", "## Matched comparisons and uncertainty", "",
                  "The main conditional time comparison uses 10,000 synchronized stationary-bootstrap draws, expected block length four weeks, RNG seed 20261002. Identical time indices are used across every strategy in a draw. Percentile intervals and centered-null two-sided p-values are nominal exploratory historical inference; no multiplicity adjustment was registered. These are deterministic conventional portfolios, so seed resampling is inapplicable. Block lengths 2, 4, 8 and 13 are all exported.", "",
                  "| Sample | Contrast | Weekly Sharpe difference | 95% interval | Nominal p |", "|---|---|---:|---|---:|"])
    main_inf = inf[(inf.clock == "T0") & (inf.trading_rule == "target_update") & (inf.cost_bp == 10) & (inf.expected_block_weeks == 4)]
    for row in main_inf.itertuples():
        lines.append(f"| {row.partition} | {row.comparison} | {_fmt(row.estimate)} | [{_fmt(row.ci95_low)}, {_fmt(row.ci95_high)}] | {_fmt(row.nominal_centered_null_p)} |")
    lines.extend(["", "C1-z–C0 combines training-state covariance construction and live variation. C1-z–Cmean-z holds that construction fixed and isolates live variation within this allocator. C1-prob and each overlay weight have their own matched mean controls. These contrasts do not imply equal feasible actions or exposure parity with RL.", "",
                  "## Trading-rule, cost and timing sensitivities", "",
                  "Target-update measures candidate distance from the previous target; a retained target is still rebalanced to current holdings and incurs turnover. Genuine no-trade measures candidate distance from current drifted holdings and, strictly below 0.02, skips the rebalance and cost while holdings continue drifting. Raw optimizer candidates are held fixed in this isolated sensitivity. The comparison point and execution behavior therefore both change.", "",
                  "Industry caps constrain optimizer targets. Drift between trades and skipped trades can move actual holdings above a cap; the same historical constraint interpretation is retained.", "",
                  "| Sample | Strategy | No-trade skipped decisions | Total decisions |", "|---|---|---:|---:|"])
    for row in counts.itertuples():
        lines.append(f"| {row.partition} | {row.strategy} | {row.skipped_trade_count} | {row.target_update_trade_count} |")
    lines.extend(["", "The cost grid reexecutes the fixed, cost-independent target sequences at 0, 5, 10, 25 and 50 bp per risky L1 turnover, recomputing drift, multiplicative costs, daily returns and wealth. It is evaluation-cost sensitivity, without retraining. The conventional inputs do not depend on wealth, costs or previous actor observations; target sequence reuse is therefore exact. Full path outputs are retained for each cost.", "",
                  "T0 applies each target and cost before the next market date’s full return and is idealized. T1 lets old holdings earn that full daily return, drifts those holdings, and then applies the new target/cost at that date’s close. New holdings first earn the following observed market date. Each sample starts from cash. A final one-day interval still earns its old-holdings return and pays the closing trade cost. First/interior/final examples and analytic tests are exported. T1 is a closing-time proxy using daily total returns; synchronized executable prices or NAVs are not established.", "",
                  "The independent conventional evaluator and the shared RL RevisionEnv reproduce exactly the same C0 daily net return array under both T0 and T1 in both samples (maximum absolute difference zero); `shared_environment_clock_equivalence.csv` records this consistency check.", "",
                  "| Sample | Clock / rule | Cost bp | Strategy | Weekly Sharpe | CAGR | Terminal wealth | Sum costs |", "|---|---|---:|---|---:|---:|---:|---:|"])
    for row in m[m.strategy.isin(PRINCIPAL)].itertuples():
        lines.append(f"| {row.partition} | {row.clock} / {row.trading_rule} | {row.cost_bp} | {row.strategy} | {_fmt(row.weekly_excess_sharpe)} | {_fmt(row.cagr)} | {_fmt(row.terminal_wealth)} | {_fmt(row.summed_contemporaneous_cost_fractions)} |")
    lines.extend(["", "| Sample | Clock / rule | Cost bp | Contrast | Weekly Sharpe difference | Four-week 95% interval | Nominal p |",
                  "|---|---|---:|---|---:|---|---:|"])
    sensitivity = inf[inf.comparison.isin(("C1-z-C0", "C1-z-Cmean-z")) &
                      ((inf.expected_block_weeks == 4) | inf.expected_block_weeks.isna())]
    for row in sensitivity.itertuples():
        interval = "point sensitivity" if pd.isna(row.expected_block_weeks) else f"[{_fmt(row.ci95_low)}, {_fmt(row.ci95_high)}]"
        lines.append(f"| {row.partition} | {row.clock} / {row.trading_rule} | {row.cost_bp} | {row.comparison} | {_fmt(row.estimate)} | {interval} | {_fmt(row.nominal_centered_null_p)} |")
    lines.extend(["", "Evaluation live-minus-mean remains negative across every registered cost, genuine no-trade and T1. C1-z–C0 becomes approximately zero at 50bp while both excess Sharpes are negative; its relative change reflects the differing turnover/covariance paths and does not establish value from live score variation. T1 raises the evaluation C0 weekly Sharpe from 0.1124 to 0.1384 and C1-z from 0.0994 to 0.1154, but C1-z–Cmean-z remains −0.0059 with an interval spanning zero. The clock changes absolute outcomes and the allocator contrast; neither clock was selected using these outcomes.", ""])
    lines.extend(["", "Annual portfolio levels and annual/leave-one-calendar-year-out Sharpe contrasts are exported, including all seven evaluation years. Calendar dates are selected first, then ISO returns regrouped, retaining boundary partial weeks. Leave-one-year-out results are Sharpe-only; nonadjacent years are never joined to construct wealth/drawdown. The registered live-minus-mean and C1-z–C0 comparisons have annual/year-exclusion outputs under the main rule, genuine no-trade and T1.", "",
                  "## Retained benchmarks and preservation", "",
                  "C0 reproduces the historical C0 daily net returns to the 1e-12 tolerance; exact errors and historical path hashes are exported. GMV uses the original 252-daily Ledoit–Wolf lookback and weekly traded targets without the 2% band. Equal-weight and 60/40 are weekly rebalanced. All three include 10bp risky L1 costs and an initial cash-to-risky allocation under T0. Market and RF are frictionless published reference series with zero reported turnover/cost. RF excess Sharpe is undefined because its excess return is identically zero. Historical C1 remains disclosed separately with its historical misordered signal/state construction.", "",
                  "Historical evaluation C1–C0 is −0.018162710866; the corrected comparison is −0.013005. The less negative corrected contrast does not by itself identify a gain from live information: corrected state covariance construction changes too, and corrected Cmean-z outperforms corrected live C1-z in the point estimate.", "",
                  "| Sample | Retained strategy | Weekly Sharpe | CAGR | Wealth | Cost convention |", "|---|---|---:|---:|---:|---|"])
    for row in hist.itertuples():
        lines.append(f"| {row.partition} | {row.strategy} | {_fmt(row.weekly_excess_sharpe)} | {_fmt(row.cagr)} | {_fmt(row.terminal_wealth)} | {row.cost_convention} |")
    lines.extend(["", "## Reproduction and artifacts", "",
                  "```powershell", "$env:OMP_NUM_THREADS='1'", "$env:OPENBLAS_NUM_THREADS='1'", "$env:MKL_NUM_THREADS='1'", "python -m experiments.paper_revision_round1.conventional", "```", "",
                  "Source: `experiments/paper_revision_round1/conventional.py`, `statistics.py`. Outputs: `outputs/paper_revision_round1_20261002/conventional/`. `run_identity.json` prevents mismatched resumption; `optimizer_inputs.json` checks numerical inputs/model/transforms/contract before cached optimizer targets are reused. `complete.json` records source/target/table hashes, retained solver dependencies, technical checks and elapsed time. `portfolio_metrics.csv` contains every cost/rule/clock level and full metric set; `bootstrap_inference.csv`, `annual_and_loyo_contrasts.csv`, `annual_portfolio_metrics.csv`, `retained_benchmark_metrics.csv`, `timing_examples.csv`, `no_trade_execution_counts.csv`, `training_covariances.json`, and the daily/weekly parquet paths support review. `results.json` is the principal machine-readable bundle.", ""])
    text = "\n".join(lines)
    (DEST / "CONVENTIONAL_RESULTS.md").write_text(text, encoding="utf-8")
    (OUT / "CONVENTIONAL_RESULTS.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    if args.test_only:
        print(json.dumps(technical_tests(), indent=2))
    else:
        run_all()


if __name__ == "__main__":
    main()
