#!/usr/bin/env python
"""Gated four-cell evaluator using the shared-market-time v2 confirmatory inference protocol."""
import argparse
import hashlib
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from scripts.audit_four_cell_production import audit as audit_production
from src.baselines import regime_voltarget_soft, vol_target_leverage
from src.four_cell_confirmatory_inference_v2 import (
    HYPOTHESES, PROTOCOL, assert_identical_ordered_dates, construct_contrasts,
    infer_contrasts, make_shared_resample_plan, net_log_returns,
)
from src.stats import perf_metrics
from src.rl.agent import SACAgent
from src.rl.four_cell_config import FREEZE, architecture
from src.rl.four_cell_env import BASE_DIM, FourCellPortfolioEnv
from src.rl.four_cell_panel import build_four_cell_panel, four_cell_panel_signature
from src.rl.four_cell_rules import evaluate_conventional_cells
from src.rl.sleeve_env import SleevePortfolioEnv
from src.rl.sleeve_rules import ew_sleeve_weights, sleeve_calibration


SWEEP_ROOT = os.path.join("outputs", "four_cell", "sweep")
MANIFEST_PATH = os.path.join("artifacts", "four_cell", "confirmatory_protocol_manifest.json")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_evaluation_request(period, confirm_holdout):
    if period not in ("validation", "confirmatory"):
        raise SystemExit("v2 protocol permits validation or confirmatory evaluation only")
    if period == "confirmatory" and not confirm_holdout:
        raise SystemExit("confirmatory holdout remains gated; explicit acknowledgement is required")
    if period == "validation" and confirm_holdout:
        raise SystemExit("holdout acknowledgement is invalid for a validation-only run")
    return "val" if period == "validation" else "confirmatory"


def verify_protocol_manifest(path=MANIFEST_PATH):
    if not os.path.exists(path):
        raise SystemExit("confirmatory protocol manifest is missing")
    manifest = json.load(open(path, encoding="utf-8"))
    if manifest.get("schema") != "four_cell_confirmatory_protocol_manifest/v1":
        raise SystemExit("confirmatory protocol manifest schema mismatch")
    mismatches = []
    for rel, record in manifest.get("files", {}).items():
        if not os.path.exists(rel):
            mismatches.append(f"missing {rel}")
        elif sha256_file(rel) != record["sha256"]:
            mismatches.append(f"hash mismatch {rel}")
    if mismatches:
        raise SystemExit("confirmatory protocol manifest verification failed: " + "; ".join(mismatches))
    return manifest


def load_actor(cell, seed):
    path = PROTOCOL["selected_checkpoints"][cell][seed]
    if path != os.path.join(SWEEP_ROOT, f"{cell}_seed{seed}", "best.pt").replace("\\", "/"):
        # YAML paths are normalized with forward slashes; compare normalized strings fail-closed.
        if os.path.normpath(path) != os.path.normpath(os.path.join(SWEEP_ROOT, f"{cell}_seed{seed}", "best.pt")):
            raise AssertionError(f"selected checkpoint drift for {cell} seed {seed}")
    actor_hidden, critic_hidden = architecture()
    agent = SACAgent(
        31, 7, torch.device("cpu"), buffer_size=10, learning_starts=10 ** 9,
        action_mode="sleeve", alpha_mode=str(FREEZE["rl"]["alpha_mode"]),
        fixed_alpha=float(FREEZE["rl"]["fixed_alpha"]),
        log_std_max_score=float(FREEZE["rl"]["log_std_max_score"]),
        log_std_max_lev=float(FREEZE["rl"]["log_std_max_leverage"]),
        score_temperature=float(FREEZE["rl"]["score_temperature"]),
        actor_hidden_dims=actor_hidden, critic_hidden_dims=critic_hidden,
    )
    agent.load(path, restore_training_state=False)
    agent.actor.eval()
    return agent.actor


def path_summary(path):
    out = {**perf_metrics(path["returns"])}
    out.update({
        "MeanExposure": float(np.mean(path["daily_leverage"])),
        "MeanWeeklyTurnover": float(np.mean(path["weekly_turnover"])),
        "TotalTransactionCost": float(np.sum(path["transaction_cost"])),
        "TotalFinancingCost": float(np.sum(path["financing_cost"])),
        "TotalForcedSaleCost": float(np.sum(path["forced_sale_cost"])),
        "n_days": int(len(path["returns"])),
        "n_decisions": int(len(path["actions"])),
    })
    if not all(np.isfinite(v) for v in out.values()):
        raise FloatingPointError("non-finite secondary path metric")
    return out


def _append_info(store, info):
    store["returns"].extend(info["daily_returns"])
    store["daily_dates"].extend(map(str, info["daily_dates"]))
    store["daily_leverage"].extend(info["daily_leverage"])
    store["weekly_turnover"].append(float(info["turnover"]))
    store["transaction_cost"].append(float(info["cost_tc"]))
    store["financing_cost"].append(float(info["cost_financing"]))
    store["forced_sale_cost"].append(float(info["cost_forced_sale"]))


def _empty_path():
    return {"returns": [], "daily_dates": [], "daily_leverage": [], "weekly_turnover": [],
            "transaction_cost": [], "financing_cost": [], "forced_sale_cost": [],
            "actions": [], "decision_dates": []}


def evaluate_rl_path(panel, period, cell, seed, collect_sensitivity=False):
    actor = load_actor(cell, seed)
    env = FourCellPortfolioEnv(panel, period, cell, seed=seed)
    obs = env.reset()
    done = False
    path = _empty_path()
    sensitivity = []
    with torch.no_grad():
        while not done:
            day = env.weeks[env.week_ptr][0]
            decision_date = str(panel["dates"][day])
            obs_actual = np.asarray(obs, dtype=np.float32).copy()
            ot = torch.as_tensor(obs_actual, dtype=torch.float32).unsqueeze(0)
            bt = torch.tensor([[float(env.current_bt)]], dtype=torch.float32)
            actual = actor.act_deterministic(ot, bt)[0].cpu().numpy()
            if collect_sensitivity:
                obs_zero = obs_actual.copy()
                obs_zero[BASE_DIM:] = 0.0
                assert np.array_equal(obs_zero[:BASE_DIM], obs_actual[:BASE_DIM])
                assert np.count_nonzero(obs_zero[BASE_DIM:]) == 0
                zero = actor.act_deterministic(
                    torch.as_tensor(obs_zero, dtype=torch.float32).unsqueeze(0), bt
                )[0].cpu().numpy()
                posterior = obs_actual[BASE_DIM:].copy()
                assert posterior.shape == (3,) and np.isclose(posterior.sum(), 1.0, atol=1e-4)
                record = {
                    "seed": seed, "date": decision_date,
                    "forecast_argmax_state": int(np.argmax(posterior)),
                    "posterior_0": float(posterior[0]), "posterior_1": float(posterior[1]),
                    "posterior_2": float(posterior[2]),
                    "actual_leverage": float(actual[6]), "zero_posterior_leverage": float(zero[6]),
                    "actual_minus_zero_leverage": float(actual[6] - zero[6]),
                    "absolute_leverage_difference": float(abs(actual[6] - zero[6])),
                    "sleeve_L1_difference": float(np.abs(actual[:6] - zero[:6]).sum()),
                    "mean_absolute_action_difference": float(np.abs(actual - zero).mean()),
                }
                for k in range(6):
                    record[f"actual_sleeve_{k + 1}"] = float(actual[k])
                    record[f"zero_posterior_sleeve_{k + 1}"] = float(zero[k])
                    record[f"actual_minus_zero_sleeve_{k + 1}"] = float(actual[k] - zero[k])
                sensitivity.append(record)
            path["actions"].append(actual.copy())
            path["decision_dates"].append(decision_date)
            obs, _, done, info = env.step(actual)
            _append_info(path, info)
    for key in ("returns", "daily_leverage", "weekly_turnover", "transaction_cost",
                "financing_cost", "forced_sale_cost", "actions"):
        path[key] = np.asarray(path[key])
    return path, sensitivity


def evaluate_conventional_path(panel, period, cell):
    calibration = sleeve_calibration(panel)
    hi = float(FREEZE["conventional"]["leverage_max"])
    if cell == "C0":
        leverage_fn = lambda p, i: vol_target_leverage(float(p["book_vol21"][i]),
                                                        calibration["sigma_star"], hi=hi)
    elif cell == "C1":
        leverage_fn = lambda p, i: regime_voltarget_soft(
            p["slv1_soft_fc"][i], calibration["vol_table"], calibration["sigma_star"], hi=hi)
    else:
        raise ValueError(cell)
    env = SleevePortfolioEnv(panel, period, "none", seed=0, decision_freq="weekly",
                             episode_length_weeks=10 ** 9)
    env.reset()
    done = False
    path = _empty_path()
    while not done:
        day = env.weeks[env.week_ptr][0]
        action = np.concatenate([
            ew_sleeve_weights(panel, day, env.members), [float(leverage_fn(panel, day))]
        ]).astype(np.float32)
        path["actions"].append(action.copy())
        path["decision_dates"].append(str(panel["dates"][day]))
        _, _, done, info = env.step(action)
        _append_info(path, info)
    for key in ("returns", "daily_leverage", "weekly_turnover", "transaction_cost",
                "financing_cost", "forced_sale_cost", "actions"):
        path[key] = np.asarray(path[key])
    # The detailed path must be exactly the existing named conventional wrapper, not new mathematics.
    named = evaluate_conventional_cells(panel, period)[cell]
    assert np.array_equal(path["returns"], np.asarray(named["returns"]))
    assert path["daily_dates"] == list(map(str, named["dates"]))
    return path


def _distribution(values):
    x = np.asarray(values, dtype=np.float64)
    return {"n": int(len(x)), "mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "p10": float(np.percentile(x, 10)), "p50": float(np.percentile(x, 50)),
            "p90": float(np.percentile(x, 90)), "min": float(x.min()), "max": float(x.max())}


def summarize_sensitivity(frame):
    metrics = ("absolute_leverage_difference", "actual_minus_zero_leverage",
               "sleeve_L1_difference", "mean_absolute_action_difference")
    overall = {m: _distribution(frame[m]) for m in metrics}
    by_seed = {str(seed): {m: _distribution(group[m]) for m in metrics}
               for seed, group in frame.groupby("seed", sort=True)}
    by_regime = {str(state): {m: _distribution(group[m]) for m in metrics}
                 for state, group in frame.groupby("forecast_argmax_state", sort=True)}
    return {"overall": overall, "by_seed": by_seed, "by_forecast_argmax_state": by_regime}


def action_difference(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return {"mean_absolute_action_difference": float(np.abs(b - a).mean()),
            "mean_absolute_leverage_difference": float(np.abs(b[:, 6] - a[:, 6]).mean()),
            "mean_signed_leverage_difference": float((b[:, 6] - a[:, 6]).mean()),
            "mean_sleeve_L1_difference": float(np.abs(b[:, :6] - a[:, :6]).sum(axis=1).mean())}


def mechanism_summary(paths, sensitivity_frame):
    trained_rows = []
    for seed in PROTOCOL["matched_seeds"]:
        p0, p1 = paths["R0"][seed], paths["R1"][seed]
        assert p0["decision_dates"] == p1["decision_dates"]
        trained_rows.append({"seed": seed, **action_difference(p0["actions"], p1["actions"])})
    trained = {key: _distribution([row[key] for row in trained_rows])
               for key in trained_rows[0] if key != "seed"}
    optimizer = {}
    saturation = {}
    for cell in ("R0", "R1"):
        actions = np.stack([paths[cell][seed]["actions"] for seed in PROTOCOL["matched_seeds"]])
        optimizer[cell] = {
            "mean_datewise_leverage_sd_across_seeds": float(actions[:, :, 6].std(axis=0, ddof=1).mean()),
            "mean_datewise_sleeve_component_sd_across_seeds": float(
                actions[:, :, :6].std(axis=0, ddof=1).mean()),
            "mean_datewise_total_sleeve_sd_across_seeds": float(
                actions[:, :, :6].std(axis=0, ddof=1).sum(axis=1).mean()),
        }
        leverage = actions[:, :, 6].reshape(-1)
        saturation[cell] = {
            "leverage_distribution": _distribution(leverage),
            "fraction_decisions_at_operational_ceiling_L_ge_0_99": float(np.mean(leverage >= 0.99)),
            "fraction_decisions_at_minimum_L_le_0_01": float(np.mean(leverage <= 0.01)),
        }
    return {"R1_own_posterior_local_sensitivity": summarize_sensitivity(sensitivity_frame),
            "R1_minus_R0_trained_policy_difference": trained,
            "optimizer_seed_variation": optimizer,
            "action_saturation": saturation}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", choices=["validation", "confirmatory"], default="validation")
    ap.add_argument("--confirm-holdout", action="store_true")
    args = ap.parse_args()
    period = validate_evaluation_request(args.period, args.confirm_holdout)
    if args.period == "confirmatory":
        verify_protocol_manifest()

    integrity = audit_production(SWEEP_ROOT, require_complete=True)
    if integrity["gate"] != "GO":
        raise SystemExit("production integrity gate is HOLD")
    if integrity["panel_signature"] != four_cell_panel_signature(
            build_four_cell_panel(FREEZE["artifacts"]["regime_engine"])):
        raise SystemExit("panel signature changed")
    panel = build_four_cell_panel(FREEZE["artifacts"]["regime_engine"])
    paths = {"C0": evaluate_conventional_path(panel, period, "C0"),
             "C1": evaluate_conventional_path(panel, period, "C1"), "R0": {}, "R1": {}}
    sensitivity_rows = []
    for cell in ("R0", "R1"):
        for seed in PROTOCOL["matched_seeds"]:
            path, rows = evaluate_rl_path(panel, period, cell, seed, collect_sensitivity=(cell == "R1"))
            paths[cell][seed] = path
            sensitivity_rows.extend(rows)

    date_paths = {"C0": paths["C0"]["daily_dates"], "C1": paths["C1"]["daily_dates"]}
    for cell in ("R0", "R1"):
        for seed in PROTOCOL["matched_seeds"]:
            date_paths[f"{cell}_seed{seed}"] = paths[cell][seed]["daily_dates"]
    date_audit = assert_identical_ordered_dates(date_paths)
    dates = pd.DatetimeIndex(paths["C0"]["daily_dates"])
    bounds = PROTOCOL["dates"][args.period]
    assert dates.min() >= pd.Timestamp(bounds["start"]) and dates.max() <= pd.Timestamp(bounds["end"])

    log_returns = {
        "C0": net_log_returns(paths["C0"]["returns"]),
        "C1": net_log_returns(paths["C1"]["returns"]),
        "R0": np.stack([net_log_returns(paths["R0"][s]["returns"])
                         for s in PROTOCOL["matched_seeds"]]),
        "R1": np.stack([net_log_returns(paths["R1"][s]["returns"])
                         for s in PROTOCOL["matched_seeds"]]),
    }
    contrasts = construct_contrasts(log_returns)
    boot_cfg = PROTOCOL["bootstrap"]
    plan = make_shared_resample_plan(
        len(PROTOCOL["matched_seeds"]), date_audit["n_days"], int(boot_cfg["draws"]),
        int(boot_cfg["expected_block_length_trading_days"]), int(boot_cfg["rng_seed"]),
    )
    inference, resampling_audit = infer_contrasts(contrasts, plan)
    annualization = int(PROTOCOL["primary_endpoint"]["annualization"])
    primary_per_seed = {
        h: [{"seed": int(seed),
             "estimate_annualized_net_log_return_difference": float(
                 annualization * contrasts[h][row].mean())}
            for row, seed in enumerate(PROTOCOL["matched_seeds"])]
        for h in HYPOTHESES
    }

    cell_performance = {"C0": path_summary(paths["C0"]), "C1": path_summary(paths["C1"])}
    per_seed_performance = []
    for cell in ("R0", "R1"):
        values = []
        for seed in PROTOCOL["matched_seeds"]:
            summary = path_summary(paths[cell][seed])
            values.append(summary)
            per_seed_performance.append({"cell": cell, "seed": seed, **summary})
        cell_performance[cell] = {key: float(np.mean([v[key] for v in values]))
                                  for key in values[0]}

    sensitivity_frame = pd.DataFrame(sensitivity_rows)
    if len(sensitivity_frame) != len(PROTOCOL["matched_seeds"]) * len(paths["R1"][1]["actions"]):
        raise AssertionError("posterior-sensitivity row count mismatch")
    mechanisms = mechanism_summary(paths, sensitivity_frame)
    result = {
        "schema": "four_cell_confirmatory_inference/v2",
        "protocol_id": PROTOCOL["protocol_id"],
        "period": args.period,
        "confirmatory": args.period == "confirmatory",
        "checkpoint_selection_influenced": args.period == "validation",
        "primary_endpoint": PROTOCOL["primary_endpoint"],
        "multiplicity": PROTOCOL["multiplicity"],
        "bootstrap": {**boot_cfg, "resampling_audit": resampling_audit},
        "date_audit": date_audit,
        "seeds": PROTOCOL["matched_seeds"],
        "hypotheses": inference,
        "primary_endpoint_per_seed": primary_per_seed,
        "secondary_cell_performance": cell_performance,
        "secondary_rl_per_seed_performance": per_seed_performance,
        "mechanism_diagnostics": mechanisms,
        "production_integrity_gate": integrity["gate"],
        "inference_warning": (
            "Validation estimates are checkpoint-selection-influenced development evidence. "
            "No equivalence or non-inferiority conclusion is available."
        ),
    }

    if args.period == "validation":
        out_dir = os.path.join("outputs", "four_cell", "evaluation", "validation")
        json_path = os.path.join(out_dir, "confirmatory_inference_validation_v2.json")
        csv_path = os.path.join(out_dir, "confirmatory_contrasts_validation_v2.csv")
        sensitivity_path = os.path.join(out_dir, "posterior_policy_sensitivity_validation.csv")
    else:
        out_dir = os.path.join("outputs", "four_cell", "evaluation", "confirmatory")
        json_path = os.path.join(out_dir, "confirmatory_inference_v2.json")
        csv_path = os.path.join(out_dir, "confirmatory_contrasts_v2.csv")
        sensitivity_path = os.path.join(out_dir, "posterior_policy_sensitivity.csv")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for h in HYPOTHESES:
        row = {"hypothesis": h, **inference[h]}
        row["unadjusted_95_lo"], row["unadjusted_95_hi"] = row.pop("unadjusted_95")
        row["simultaneous_98_75_lo"], row["simultaneous_98_75_hi"] = \
            row.pop("bonferroni_simultaneous_98_75")
        rows.append(row)
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    sensitivity_frame.to_csv(sensitivity_path, index=False)
    with open(json_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    os.replace(json_path + ".tmp", json_path)
    print(json.dumps({"period": args.period, "output": json_path,
                      "date_audit": date_audit, "hypotheses": inference}, indent=2))


if __name__ == "__main__":
    main()
