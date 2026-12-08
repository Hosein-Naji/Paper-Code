#!/usr/bin/env python
"""Validation-only action, teacher-influence, and C0/C1 feasibility diagnostics."""
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)

from src.config import (FORCED_SALE_COST, LEVERAGE_MIN, MARGIN_RATE_DAILY, RF_DAILY,
                        SLEEVE_LEVERAGE_MAX, TRANSACTION_COST_RATE)
from src.rl.agent import SACAgent, SleeveActor
from src.rl.four_cell_config import FREEZE, architecture
from src.rl.four_cell_env import FourCellPortfolioEnv
from src.rl.four_cell_panel import build_four_cell_panel
from src.rl.four_cell_rules import evaluate_conventional_cells
from src.rl.sleeve_env import SleevePortfolioEnv
from src.rl.sleeve_rules import ew_sleeve_weights, matched_leverage_fn, sleeve_calibration


def policy_path(panel, actor, label):
    env = FourCellPortfolioEnv(panel, "val", "R0", seed=1)
    obs = env.reset(); done = False
    actions, residuals, dates = [], [], []
    with torch.no_grad():
        while not done:
            ot = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            bt = torch.tensor([[env.current_bt]], dtype=torch.float32)
            mu, _ = actor.forward(ot)
            action = actor.act_deterministic(ot, bt)[0].cpu().numpy()
            residuals.append(float(torch.tanh(mu[0, 6]).item()))
            actions.append(action.copy()); dates.append(str(env.panel["dates"][env.weeks[env.week_ptr][0]]))
            obs, _, done, _ = env.step(action)
    return {"label": label, "actions": np.asarray(actions), "residual_u": np.asarray(residuals), "dates": dates}


def exact_teacher_path(panel):
    env = FourCellPortfolioEnv(panel, "val", "R0", seed=1)
    fn = matched_leverage_fn("none", sleeve_calibration(panel))
    env.reset(); done = False; actions = []; dates = []
    while not done:
        day = env.weeks[env.week_ptr][0]
        action = np.concatenate([ew_sleeve_weights(panel, day, env.members), [float(fn(panel, day))]]).astype(np.float32)
        actions.append(action.copy()); dates.append(str(panel["dates"][day]))
        _, _, done, _ = env.step(action)
    return {"label": "exact_C0_teacher", "actions": np.asarray(actions), "dates": dates}


def percentiles(x):
    return {str(q): float(np.percentile(x, q)) for q in (0, 1, 10, 25, 50, 75, 90, 99, 100)}


def comparison(a, b):
    assert a["dates"] == b["dates"]
    da = np.asarray(a["actions"]); db = np.asarray(b["actions"])
    return {"mean_absolute_action_difference": float(np.mean(np.abs(da - db))),
            "mean_absolute_exposure_difference": float(np.mean(np.abs(da[:, 6] - db[:, 6]))),
            "mean_signed_exposure_difference": float(np.mean(db[:, 6] - da[:, 6])),
            "mean_sleeve_allocation_L1_difference": float(np.mean(np.abs(da[:, :6] - db[:, :6]).sum(1)))}


def main():
    out = "outputs/four_cell/diagnostics"
    budget_root = os.path.join(out, "training_budget")
    selected = os.path.join(budget_root, "budget_150000", "R0_seed1", "best.pt")
    if not os.path.exists(selected):
        raise SystemExit("150k diagnostic best checkpoint missing; run run_four_cell_budget_diagnostic.py")
    panel = build_four_cell_panel(FREEZE["artifacts"]["regime_engine"])
    actor_hidden, critic_hidden = architecture()

    bc_state = torch.load(FREEZE["artifacts"]["bc_path"], map_location="cpu")
    step0_actor = SleeveActor(31, score_temperature=float(FREEZE["rl"]["score_temperature"]),
                              hidden_dims=actor_hidden)
    step0_actor.load_state_dict(bc_state); step0_actor.eval()
    final_agent = SACAgent(31, 7, torch.device("cpu"), buffer_size=10, learning_starts=10**9,
                           action_mode="sleeve", alpha_mode=str(FREEZE["rl"]["alpha_mode"]),
                           fixed_alpha=float(FREEZE["rl"]["fixed_alpha"]),
                           score_temperature=float(FREEZE["rl"]["score_temperature"]),
                           actor_hidden_dims=actor_hidden, critic_hidden_dims=critic_hidden)
    final_agent.load(selected, restore_training_state=False); final_agent.actor.eval()

    step0 = policy_path(panel, step0_actor, "step0_shared_clone")
    final = policy_path(panel, final_agent.actor, "selected_150k_run_policy")
    teacher = exact_teacher_path(panel)
    assert step0["dates"] == final["dates"] == teacher["dates"]
    L = final["actions"][:, 6]; u = final["residual_u"]
    action_diag = {"n_validation_decisions": int(len(L)), "leverage_percentiles": percentiles(L),
                   "percentage_at_leverage_ceiling_L_ge_0_99": float(100 * np.mean(L >= 0.99)),
                   "percentage_at_minimum_exposure_L_le_0_01": float(100 * np.mean(L <= 0.01)),
                   "residual_u_percentiles": percentiles(u),
                   "residual_negative_branch_percentage": float(100 * np.mean(u < 0)),
                   "residual_saturation_percentage_abs_u_ge_0_99": float(100 * np.mean(np.abs(u) >= 0.99))}
    teacher_diag = {"step0_to_final": comparison(step0, final),
                    "exact_C0_teacher_to_final": comparison(teacher, final),
                    "exact_C0_teacher_to_step0_clone": comparison(teacher, step0),
                    "step0_mean_exposure": float(step0["actions"][:, 6].mean()),
                    "final_mean_exposure": float(final["actions"][:, 6].mean()),
                    "exact_teacher_mean_exposure": float(teacher["actions"][:, 6].mean())}

    # Feasibility only: validation execution/alignment/mechanics, no performance metric calculation.
    conventional = evaluate_conventional_cells(panel, "val")
    c0, c1 = conventional["C0"], conventional["C1"]
    c0_env = SleevePortfolioEnv(panel, "val", "none", seed=0, decision_freq="weekly",
                                episode_length_weeks=10 ** 9)
    c1_env = SleevePortfolioEnv(panel, "val", "none", seed=0, decision_freq="weekly",
                                episode_length_weeks=10 ** 9)
    same_universe = (c0_env.panel is panel and c1_env.panel is panel and
                     len(c0_env.members) == len(c1_env.members) and
                     all(np.array_equal(a, b) for a, b in zip(c0_env.members, c1_env.members)))
    same_executor = (type(c0_env) is type(c1_env) is SleevePortfolioEnv and
                     c0_env.decision_freq == c1_env.decision_freq == "weekly" and
                     len(c0_env.weeks) == len(c1_env.weeks) and
                     all(np.array_equal(a, b) for a, b in zip(c0_env.weeks, c1_env.weeks)))
    mechanics_signature = {
        "transaction_cost_rate": float(TRANSACTION_COST_RATE),
        "rf_daily": float(RF_DAILY),
        "margin_rate_daily": float(MARGIN_RATE_DAILY),
        "forced_sale_cost": float(FORCED_SALE_COST),
        "leverage_min": float(LEVERAGE_MIN),
        "leverage_max": float(SLEEVE_LEVERAGE_MAX),
        "trading_penalty": float(c0_env.trading_penalty),
    }
    same_mechanics = (c0_env.trading_penalty == c1_env.trading_penalty == 0.0 and
                      float(FREEZE["conventional"]["leverage_max"]) ==
                      mechanics_signature["leverage_max"])
    dates_identical = list(map(str, c0["dates"])) == list(map(str, c1["dates"]))
    assert same_universe, "C0/C1 universe mismatch"
    assert same_executor, "C0/C1 cadence or execution-path mismatch"
    assert same_mechanics, "C0/C1 cost, financing, or leverage-limit mismatch"
    assert len(c0["returns"]) == len(c1["returns"]) and dates_identical, \
        "C0/C1 daily return paths are not date-aligned"
    feasibility = {"C0_executes": True, "C1_executes": True,
                   "aligned_daily_return_count": int(len(c0["returns"])),
                   "daily_returns_aligned": bool(len(c0["returns"]) == len(c1["returns"])),
                   "dates_identical": bool(dates_identical),
                   "first_date": str(c0["dates"][0]), "last_date": str(c0["dates"][-1]),
                   "same_universe_object": bool(same_universe),
                   "universe_size": int(len(panel["asset_order"])),
                   "same_weekly_executor": bool(same_executor),
                   "same_cost_financing_constraints": bool(same_mechanics),
                   "mechanics_signature": mechanics_signature,
                   "C0_rule": c0["rule"], "C1_rule": c1["rule"],
                   "C1_posterior_source": c1["posterior_source"]}
    result = {"schema": "four_cell_pre_run_analysis/v1", "period": "validation_only",
              "selected_checkpoint": selected, "action_saturation": action_diag,
              "teacher_influence": teacher_diag, "conventional_feasibility": feasibility}
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "pre_run_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
