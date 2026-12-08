"""R0-only automatic finalist selection. This module never imports learning code."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.final_rl_bakeoff.core import CONFIGS, OUT, atomic_json, digest, validate_registry


def select_finalists() -> list[str]:
    registry = validate_registry()
    source_root = OUT / "runs_r0"
    rows = []
    for config_id in CONFIGS:
        for seed in registry["seeds"]:
            run = source_root / f"{config_id}__seed{seed}"
            complete_path = run / "run_complete.json"
            if not complete_path.is_file():
                raise RuntimeError(f"R0 screen incomplete: {config_id} seed {seed}")
            complete = json.loads(complete_path.read_text(encoding="utf-8"))
            metric_path = run / "ensemble_metric.json"
            if complete.get("treatment") != "R0" or complete["files"].get("ensemble_metric.json") != digest(metric_path):
                raise ValueError(f"R0 integrity failure: {run.name}")
            metric = json.loads(metric_path.read_text(encoding="utf-8"))
            if metric.get("treatment") != "R0" or metric.get("config_id") != config_id:
                raise ValueError("selection input treatment/config mismatch")
            rows.append(metric)
    frame = pd.DataFrame(rows)
    aggregate = frame.groupby("config_id").agg(
        mean_sharpe=("risk_free_excess_sharpe", "mean"), median_sharpe=("risk_free_excess_sharpe", "median"),
        sharpe_dispersion=("risk_free_excess_sharpe", "std"), mean_cagr=("cagr", "mean"),
        mean_cvar95=("cvar95", "mean"), mean_maximum_drawdown=("maximum_drawdown", "mean"),
        mean_risky_exposure=("mean_risky_exposure", "mean"), cash_collapse=("cash_above_90pct_week_fraction", "mean"),
        constraint_violations=("constraint_violations", "sum"), numerical_violations=("numerical_violations", "sum"),
        accounting_violations=("accounting_violations", "sum")).reset_index()
    growth = aggregate.sort_values(["mean_sharpe", "median_sharpe", "sharpe_dispersion", "mean_cagr", "config_id"],
                                   ascending=[False, False, True, False, True]).iloc[0]
    benchmark = json.loads((OUT / "benchmark_lock.json").read_text(encoding="utf-8"))
    cash = next(x for x in benchmark["enhanced_and_common_benchmarks"] if x["benchmark_id"] == "RISK_FREE_CASH")
    eligible = aggregate[(aggregate.mean_sharpe >= float(growth.mean_sharpe) - .15) &
                         (aggregate.mean_cagr > float(cash["cagr"])) &
                         (aggregate.mean_risky_exposure > .25) & (aggregate.cash_collapse <= .80) &
                         (aggregate[["constraint_violations","numerical_violations","accounting_violations"]].sum(axis=1) == 0)]
    eligible = eligible[eligible.config_id != growth.config_id]
    tail = None if eligible.empty else eligible.sort_values(["mean_cvar95", "mean_maximum_drawdown", "config_id"],
                                                             ascending=[False, False, True]).iloc[0]
    finalists = [str(growth.config_id)] + ([] if tail is None else [str(tail.config_id)])
    aggregate.to_csv(OUT / "r0_selection_summary.csv", index=False)
    lock = {"schema":"final_rl_bakeoff_finalists_lock/v1","status":"LOCKED_FROM_R0_ONLY",
            "selection_input_root":"outputs/final_rl_bakeoff/runs_r0","selected_ids":finalists,
            "growth_finalist":str(growth.config_id),"tail_finalist":None if tail is None else str(tail.config_id),
            "distinct_tail_unavailable":tail is None,"r0_selection_summary_sha256":digest(OUT/"r0_selection_summary.csv"),
            "selection_rule_sha256":digest(OUT/"selection_rule.json"),"config_registry_sha256":digest(OUT/"config_registry.json"),
            "selection_never_reads_regime_treatment_outputs":True}
    atomic_json(OUT / "finalists_lock.json", lock)
    print(json.dumps({"status":"finalists_locked","selected_ids":finalists},indent=2))
    return finalists


if __name__ == "__main__":
    select_finalists()
