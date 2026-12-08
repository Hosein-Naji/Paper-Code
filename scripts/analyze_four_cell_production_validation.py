#!/usr/bin/env python
"""Validation-only all-seed performance and policy diagnostics for the frozen four-cell sweep."""
import json
import math
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from scripts.audit_four_cell_production import audit
from src.inference import boot_pvalue, hier_seed_block_ci
from src.stats import perf_metrics
from src.rl.agent import SACAgent, SleeveActor
from src.rl.four_cell_config import FREEZE, architecture
from src.rl.four_cell_env import FourCellPortfolioEnv
from src.rl.four_cell_panel import build_four_cell_panel
from src.rl.four_cell_rules import evaluate_conventional_cells
from src.rl.sleeve_rules import ew_sleeve_weights, matched_leverage_fn, sleeve_calibration


SWEEP_ROOT = os.path.join("outputs", "four_cell", "sweep")
EVAL_ROOT = os.path.join("outputs", "four_cell", "evaluation", "validation")
METRIC_NAMES = ("CAGR", "Vol", "Sharpe", "Sortino", "MaxDD", "CVaR",
                "FinalWealth", "Calmar", "DDduration")


def load_actor(cell, seed, device):
    actor_hidden, critic_hidden = architecture()
    agent = SACAgent(
        31, 7, device, buffer_size=10, learning_starts=10 ** 9,
        action_mode="sleeve", alpha_mode=str(FREEZE["rl"]["alpha_mode"]),
        fixed_alpha=float(FREEZE["rl"]["fixed_alpha"]),
        log_std_max_score=float(FREEZE["rl"]["log_std_max_score"]),
        log_std_max_lev=float(FREEZE["rl"]["log_std_max_leverage"]),
        score_temperature=float(FREEZE["rl"]["score_temperature"]),
        actor_hidden_dims=actor_hidden, critic_hidden_dims=critic_hidden,
    )
    agent.load(os.path.join(SWEEP_ROOT, f"{cell}_seed{seed}", "best.pt"),
               restore_training_state=False)
    agent.actor.eval()
    return agent.actor


def policy_path(panel, cell, seed, actor):
    env = FourCellPortfolioEnv(panel, "val", cell, seed=seed)
    obs = env.reset()
    done = False
    actions, residuals, decision_dates = [], [], []
    returns, daily_dates, daily_leverage = [], [], []
    with torch.no_grad():
        while not done:
            ot = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            bt = torch.tensor([[env.current_bt]], dtype=torch.float32)
            mu, _ = actor.forward(ot)
            action = actor.act_deterministic(ot, bt)[0].cpu().numpy()
            residuals.append(float(torch.tanh(mu[0, 6]).item()))
            actions.append(action.copy())
            decision_dates.append(str(panel["dates"][env.weeks[env.week_ptr][0]]))
            obs, _, done, info = env.step(action)
            returns.extend(info["daily_returns"])
            daily_dates.extend(map(str, info["daily_dates"]))
            daily_leverage.extend(info["daily_leverage"])
    return {
        "actions": np.asarray(actions), "residual_u": np.asarray(residuals),
        "decision_dates": decision_dates, "returns": np.asarray(returns),
        "daily_dates": daily_dates, "daily_leverage": np.asarray(daily_leverage),
    }


def exact_teacher_path(panel):
    env = FourCellPortfolioEnv(panel, "val", "R0", seed=0)
    leverage_fn = matched_leverage_fn("none", sleeve_calibration(panel))
    env.reset()
    done = False
    actions, dates = [], []
    while not done:
        day = env.weeks[env.week_ptr][0]
        action = np.concatenate([
            ew_sleeve_weights(panel, day, env.members), [float(leverage_fn(panel, day))]
        ]).astype(np.float32)
        actions.append(action.copy())
        dates.append(str(panel["dates"][day]))
        _, _, done, _ = env.step(action)
    return {"actions": np.asarray(actions), "decision_dates": dates}


def action_comparison(a, b):
    da, db = np.asarray(a), np.asarray(b)
    assert da.shape == db.shape
    return {
        "mean_absolute_action_difference": float(np.mean(np.abs(db - da))),
        "mean_absolute_leverage_difference": float(np.mean(np.abs(db[:, 6] - da[:, 6]))),
        "mean_signed_leverage_difference": float(np.mean(db[:, 6] - da[:, 6])),
        "mean_sleeve_L1_difference": float(np.mean(np.abs(db[:, :6] - da[:, :6]).sum(axis=1))),
        "mean_absolute_sleeve_component_difference": float(np.mean(np.abs(db[:, :6] - da[:, :6]))),
    }


def distribution(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)),
            "p01": float(np.percentile(x, 1)), "p10": float(np.percentile(x, 10)),
            "p25": float(np.percentile(x, 25)), "p50": float(np.percentile(x, 50)),
            "p75": float(np.percentile(x, 75)), "p90": float(np.percentile(x, 90)),
            "p99": float(np.percentile(x, 99)), "min": float(x.min()), "max": float(x.max())}


def descriptive_t_ci(values, alpha=0.05):
    values = np.asarray(values, float)
    point = float(values.mean())
    se = float(values.std(ddof=1) / math.sqrt(len(values)))
    q = float(scipy_stats.t.ppf(1 - alpha / 2, len(values) - 1))
    return {"point": point, "lo": point - q * se, "hi": point + q * se,
            "se": se, "n_seeds": int(len(values)),
            "interpretation": "descriptive 95% t interval across optimizer seeds"}


def main():
    integrity = audit(SWEEP_ROOT, require_complete=True)
    if integrity["gate"] != "GO":
        raise SystemExit("production integrity gate is HOLD; validation diagnostics refused")
    metadata_path = os.path.join(EVAL_ROOT, "evaluation_metadata.json")
    performance_path = os.path.join(EVAL_ROOT, "four_cell_performance.csv")
    paired_path = os.path.join(EVAL_ROOT, "paired_R1_R0.csv")
    if not all(os.path.exists(p) for p in (metadata_path, performance_path, paired_path)):
        raise SystemExit("frozen validation evaluation artifacts are missing; run evaluate_four_cell.py first")
    metadata = json.load(open(metadata_path, encoding="utf-8"))
    if metadata.get("period") != "validation" or metadata.get("primary") is not False:
        raise SystemExit("refusing non-validation evaluation artifacts")
    if metadata.get("seeds") != list(range(1, 11)):
        raise SystemExit("validation evaluation seed set is incomplete")

    panel = build_four_cell_panel(FREEZE["artifacts"]["regime_engine"])
    conventional = evaluate_conventional_cells(panel, "val")
    cpaths = {cell: {"returns": np.asarray(path["returns"]),
                     "daily_dates": list(map(str, path["dates"])),
                     "daily_leverage": np.asarray(path["day_leverage"])}
              for cell, path in conventional.items()}

    actor_hidden, _ = architecture()
    bc_state = torch.load(FREEZE["artifacts"]["bc_path"], map_location="cpu", weights_only=False)
    step0_actor = SleeveActor(31, score_temperature=float(FREEZE["rl"]["score_temperature"]),
                              hidden_dims=actor_hidden)
    step0_actor.load_state_dict(bc_state)
    step0_actor.eval()
    step0 = policy_path(panel, "R0", 1, step0_actor)
    teacher = exact_teacher_path(panel)
    assert step0["decision_dates"] == teacher["decision_dates"]

    paths, per_seed_metrics, training_metrics = {"R0": {}, "R1": {}}, [], []
    action_rows, paired_action_rows = [], []
    for cell in ("R0", "R1"):
        for seed in range(1, 11):
            actor = load_actor(cell, seed, torch.device("cpu"))
            path = policy_path(panel, cell, seed, actor)
            paths[cell][seed] = path
            assert path["decision_dates"] == step0["decision_dates"]
            assert path["daily_dates"] == cpaths["C0"]["daily_dates"] == cpaths["C1"]["daily_dates"]
            metrics = perf_metrics(path["returns"])
            per_seed_metrics.append({"cell": cell, "seed": seed, **metrics,
                                     "MeanExposure": float(path["daily_leverage"].mean())})
            metric = json.load(open(os.path.join(SWEEP_ROOT, f"{cell}_seed{seed}", "metric.json"),
                                    encoding="utf-8"))
            training_metrics.append(metric)
            s0 = action_comparison(step0["actions"], path["actions"])
            tc = action_comparison(teacher["actions"], path["actions"])
            action_rows.append({"cell": cell, "seed": seed,
                                **{f"step0_to_final_{k}": v for k, v in s0.items()},
                                **{f"teacher_to_final_{k}": v for k, v in tc.items()},
                                "fraction_decisions_L_ge_0_99": float(np.mean(path["actions"][:, 6] >= 0.99)),
                                "fraction_decisions_L_le_0_01": float(np.mean(path["actions"][:, 6] <= 0.01))})

    for seed in range(1, 11):
        p0, p1 = paths["R0"][seed], paths["R1"][seed]
        assert p0["decision_dates"] == p1["decision_dates"]
        paired_action_rows.append({"seed": seed, **action_comparison(p0["actions"], p1["actions"])})

    perf_df = pd.DataFrame(per_seed_metrics)
    action_df = pd.DataFrame(action_rows)
    paired_action_df = pd.DataFrame(paired_action_rows)
    benchmark_metrics = {cell: {**perf_metrics(path["returns"]),
                                "MeanExposure": float(path["daily_leverage"].mean())}
                         for cell, path in cpaths.items()}

    contrasts = {
        "H1_R0_minus_C0": ("R0", "C0"),
        "H2_R1_minus_R0": ("R1", "R0"),
        "H3_R1_minus_C1": ("R1", "C1"),
    }
    contrast_rows, ci = [], {}
    daily_differences = {}
    for label, (a, b) in contrasts.items():
        metric_diffs = {name: [] for name in METRIC_NAMES}
        daily = []
        for seed in range(1, 11):
            ma = (perf_metrics(paths[a][seed]["returns"]) if a in paths else benchmark_metrics[a])
            mb = (perf_metrics(paths[b][seed]["returns"]) if b in paths else benchmark_metrics[b])
            row = {"contrast": label, "seed": seed}
            for name in METRIC_NAMES:
                diff = float(ma[name] - mb[name])
                row[name] = diff
                metric_diffs[name].append(diff)
            contrast_rows.append(row)
            ra = paths[a][seed]["returns"] if a in paths else cpaths[a]["returns"]
            rb = paths[b][seed]["returns"] if b in paths else cpaths[b]["returns"]
            daily.append(np.asarray(ra) - np.asarray(rb))
        D = np.asarray(daily)
        daily_differences[label] = D
        lo, hi, _ = hier_seed_block_ci(D, B=2000, mean_block=21, alpha=0.05, seed=100)
        mean_daily = float(D.mean())
        ci[label] = {
            "metric_seed_t_intervals": {name: descriptive_t_ci(values)
                                         for name, values in metric_diffs.items()},
            "mean_daily_return_hierarchical_seed_block": {
                "point": mean_daily, "lo": lo, "hi": hi,
                "annualized_point": mean_daily * 252,
                "annualized_lo": lo * 252, "annualized_hi": hi * 252,
                "two_sided_unadjusted_bootstrap_pvalue": boot_pvalue(
                    D, B=2000, mean_block=21, seed=100, null=0.0),
                "B": 2000, "mean_block_trading_days": 21,
                "warning": "development-only; no four-cell multiplicity decision is prespecified",
            },
        }

    stacked_actions = {cell: np.concatenate([paths[cell][s]["actions"] for s in range(1, 11)], axis=0)
                       for cell in ("R0", "R1")}
    stacked_residuals = {cell: np.concatenate([paths[cell][s]["residual_u"] for s in range(1, 11)])
                         for cell in ("R0", "R1")}
    policy_summary = {}
    for cell in ("R0", "R1"):
        actions = stacked_actions[cell]
        policy_summary[cell] = {
            "n_decisions": int(len(actions)),
            "leverage_distribution": distribution(actions[:, 6]),
            "fraction_decisions_L_ge_0_99": float(np.mean(actions[:, 6] >= 0.99)),
            "fraction_decisions_L_le_0_01": float(np.mean(actions[:, 6] <= 0.01)),
            "residual_u_distribution": distribution(stacked_residuals[cell]),
            "sleeve_weight_distributions": {
                f"sleeve_{k + 1}": distribution(actions[:, k]) for k in range(6)
            },
            "step0_to_final": {
                key: distribution(action_df.loc[action_df.cell == cell, f"step0_to_final_{key}"])
                for key in action_comparison(step0["actions"], step0["actions"])
            },
            "teacher_to_final": {
                key: distribution(action_df.loc[action_df.cell == cell, f"teacher_to_final_{key}"])
                for key in action_comparison(step0["actions"], step0["actions"])
            },
        }

    result = {
        "schema": "four_cell_production_validation_diagnostics/v1",
        "period": "validation",
        "development_evidence": True,
        "checkpoint_selection_influenced": True,
        "seeds": list(range(1, 11)),
        "benchmark_metrics": benchmark_metrics,
        "policy_summary": policy_summary,
        "R1_minus_R0_action_summary": {
            key: distribution(paired_action_df[key])
            for key in action_comparison(step0["actions"], step0["actions"])
        },
        "contrast_confidence_intervals": ci,
        "inference_warning": (
            "Intervals and unadjusted p-values are development-only. They do not establish confirmatory "
            "superiority, equivalence, or non-inferiority and are not used for checkpoint selection."
        ),
    }
    os.makedirs(EVAL_ROOT, exist_ok=True)
    perf_df.to_csv(os.path.join(EVAL_ROOT, "rl_per_seed_performance.csv"), index=False)
    pd.DataFrame(contrast_rows).to_csv(os.path.join(EVAL_ROOT, "hypothesis_contrasts_per_seed.csv"),
                                      index=False)
    action_df.to_csv(os.path.join(EVAL_ROOT, "action_teacher_distances_per_seed.csv"), index=False)
    paired_action_df.to_csv(os.path.join(EVAL_ROOT, "paired_R1_R0_action_distances.csv"), index=False)
    with open(os.path.join(EVAL_ROOT, "production_validation_diagnostics.json.tmp"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    os.replace(os.path.join(EVAL_ROOT, "production_validation_diagnostics.json.tmp"),
               os.path.join(EVAL_ROOT, "production_validation_diagnostics.json"))
    print("Saved production validation diagnostics to", EVAL_ROOT)


if __name__ == "__main__":
    main()
