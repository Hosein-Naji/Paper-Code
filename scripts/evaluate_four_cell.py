#!/usr/bin/env python
"""Evaluate C0/C1/R0/R1; validation is default and confirmatory 2026-H1 is explicitly gated."""
import argparse
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)

from src.stats import perf_metrics
from src.rl.agent import SACAgent
from src.rl.four_cell_config import FREEZE, architecture
from src.rl.four_cell_env import FourCellPortfolioEnv
from src.rl.four_cell_panel import build_four_cell_panel
from src.rl.four_cell_rules import evaluate_conventional_cells


def evaluate_rl(panel, cell, seed, sweep_root, period):
    path = os.path.join(sweep_root, f"{cell}_seed{seed}", "best.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    actor_hidden, critic_hidden = architecture()
    agent = SACAgent(
        31, 7, torch.device("cpu"), buffer_size=1_000, learning_starts=10 ** 9,
        action_mode="sleeve", alpha_mode=str(FREEZE["rl"]["alpha_mode"]),
        fixed_alpha=float(FREEZE["rl"]["fixed_alpha"]),
        log_std_max_score=float(FREEZE["rl"]["log_std_max_score"]),
        log_std_max_lev=float(FREEZE["rl"]["log_std_max_leverage"]),
        score_temperature=float(FREEZE["rl"]["score_temperature"]),
        actor_hidden_dims=actor_hidden, critic_hidden_dims=critic_hidden,
    )
    agent.load(path, restore_training_state=False)
    env = FourCellPortfolioEnv(panel, period, cell, seed=seed)
    obs = env.reset(); done = False; returns = []; dates = []; leverage = []
    while not done:
        action = agent.select_action(obs, deterministic=True, b_t=env.current_bt)
        obs, _, done, info = env.step(action)
        returns.extend(info["daily_returns"]); dates.extend(info["daily_dates"])
        leverage.extend(info["daily_leverage"])
    return {"returns": np.asarray(returns), "dates": dates, "leverage": np.asarray(leverage)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", choices=["validation", "exploratory", "confirmatory"], default="validation")
    ap.add_argument("--confirm-holdout", action="store_true",
                    help="required acknowledgement for the single confirmatory 2026-H1 evaluation")
    ap.add_argument("--sweep-root", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    args = ap.parse_args()
    period_map = {"validation": "val", "exploratory": "exploratory", "confirmatory": "confirmatory"}
    period = period_map[args.period]
    if args.period == "confirmatory" and not args.confirm_holdout:
        raise SystemExit("confirmatory holdout is gated; rerun with --confirm-holdout only after review/freeze")
    seeds = args.seeds or list(map(int, FREEZE["rl"]["seeds"]))
    if args.period == "confirmatory" and seeds != list(range(1, 11)):
        raise SystemExit("confirmatory evaluation requires the complete paired seed set 1..10")
    sweep = args.sweep_root or os.path.join(FREEZE["artifacts"]["output_root"], "sweep")
    out = args.out_dir or os.path.join(FREEZE["artifacts"]["output_root"], "evaluation", args.period)
    os.makedirs(out, exist_ok=True)
    panel = build_four_cell_panel(FREEZE["artifacts"]["regime_engine"])
    conventional = evaluate_conventional_cells(panel, period)
    rows = {}
    for cell, result in conventional.items():
        rows[cell] = {**perf_metrics(result["returns"]), "MeanExposure": float(np.mean(result["leverage"])),
                      "n_seeds": 0}
    per_seed = {}
    for cell in ("R0", "R1"):
        runs = [evaluate_rl(panel, cell, seed, sweep, period) for seed in seeds]
        per_seed[cell] = runs
        metrics = [perf_metrics(r["returns"]) for r in runs]
        rows[cell] = {k: float(np.mean([m[k] for m in metrics])) for k in metrics[0]}
        rows[cell]["MeanExposure"] = float(np.mean([r["leverage"].mean() for r in runs]))
        rows[cell]["n_seeds"] = len(runs)
    paired = []
    for i, seed in enumerate(seeds):
        m0, m1 = perf_metrics(per_seed["R0"][i]["returns"]), perf_metrics(per_seed["R1"][i]["returns"])
        paired.append({"seed": seed, "R0_Sharpe": m0["Sharpe"], "R1_Sharpe": m1["Sharpe"],
                       "R1_minus_R0_Sharpe": m1["Sharpe"] - m0["Sharpe"]})
    pd.DataFrame(rows).T.to_csv(os.path.join(out, "four_cell_performance.csv"))
    pd.DataFrame(paired).to_csv(os.path.join(out, "paired_R1_R0.csv"), index=False)
    with open(os.path.join(out, "evaluation_metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"period": args.period, "primary": args.period == "confirmatory", "seeds": seeds,
                   "C0": "VolTarget", "C1": "SoftRegimeVolTarget (scalar volatility only)",
                   "R1_treatment": "three-column one-step posterior only"}, f, indent=2)
    print("Saved four-cell evaluation to", out)


if __name__ == "__main__":
    main()
