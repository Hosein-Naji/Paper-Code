#!/usr/bin/env python
"""Validation-only R0 training-budget diagnostic (seed 1; 50k/100k/150k)."""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)

from src.config import SAC_PARAMS
from src.rl.four_cell_config import FREEZE, architecture
from src.rl.four_cell_panel import build_four_cell_panel, four_cell_panel_signature
from src.rl.train import train_single_seed


def validate_production_bc(panel, path):
    metric_path = os.path.splitext(path)[0] + "_metric.json"
    if not os.path.exists(path) or not os.path.exists(metric_path):
        raise SystemExit("production shared BC is missing; run `python scripts/run_four_cell_bc.py`")
    metric = json.load(open(metric_path))
    assert metric.get("smoke") is False, "budget diagnostic refuses a smoke BC clone"
    assert metric.get("panel_signature") == four_cell_panel_signature(panel)
    assert metric.get("step0_action_parity") is True
    return metric


def memory_snapshot():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        host = float(getattr(mi, "peak_wset", mi.rss)) / (1024 ** 2)
    except Exception:
        host = float("nan")
    gpu = float(torch.cuda.max_memory_allocated()) / (1024 ** 2) if torch.cuda.is_available() else 0.0
    return host, gpu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", nargs="+", type=int, default=[50_000, 100_000, 150_000])
    ap.add_argument("--out-root", default="outputs/four_cell/diagnostics/training_budget")
    args = ap.parse_args()
    assert args.budgets == [50_000, 100_000, 150_000], "diagnostic budgets are frozen"
    assert FREEZE["rl"]["seeds"] == list(range(1, 11))
    assert int(SAC_PARAMS["batch_size"]) == int(FREEZE["training"]["batch_size"])
    assert int(SAC_PARAMS["train_freq"]) == int(FREEZE["training"]["train_frequency"])
    assert int(SAC_PARAMS["gradient_steps"]) == int(FREEZE["training"]["gradient_steps"])

    panel = build_four_cell_panel(FREEZE["artifacts"]["regime_engine"])
    bc_path = FREEZE["artifacts"]["bc_path"]
    bc_metric = validate_production_bc(panel, bc_path)
    actor_hidden, critic_hidden = architecture()
    es = dict(FREEZE["training"]["early_stopping"])
    os.makedirs(args.out_root, exist_ok=True)
    result = {"schema": "four_cell_training_budget/v1", "cell": "R0", "seed": 1,
              "budgets": args.budgets, "bc_metric": bc_metric, "runs": {}}

    for budget in args.budgets:
        if torch.cuda.is_available():
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        root = os.path.join(args.out_root, f"budget_{budget:06d}")
        t0 = time.perf_counter()
        metric = train_single_seed(
            panel, "R0", 1, out_root=root, arm="four_cell", algo="sac",
            total_timesteps=budget, learning_starts=int(FREEZE["training"]["learning_starts"]),
            checkpoint_interval=int(FREEZE["training"]["checkpoint_interval"]),
            log_interval=int(FREEZE["training"]["log_interval"]),
            val_interval=int(FREEZE["training"]["validation_interval"]),
            alpha_mode=str(FREEZE["rl"]["alpha_mode"]), fixed_alpha=float(FREEZE["rl"]["fixed_alpha"]),
            log_std_max_score=float(FREEZE["rl"]["log_std_max_score"]),
            log_std_max_lev=float(FREEZE["rl"]["log_std_max_leverage"]),
            reward_baseline=str(FREEZE["economics"]["reward_baseline"]),
            score_temperature=float(FREEZE["rl"]["score_temperature"]), bc_init=bc_path,
            r1_oversample=1.0, actor_hidden_dims=actor_hidden, critic_hidden_dims=critic_hidden,
            early_stopping=es,
        )
        runtime = time.perf_counter() - t0
        host_mb, gpu_mb = memory_snapshot()
        hist = np.load(os.path.join(root, "R0_seed1", "history.npy"), allow_pickle=True).item()
        curve = [{"step": int(s), "validation_log_wealth": float(lw), "validation_sharpe": float(sh)}
                 for s, lw, sh in zip(hist.get("val_step", []), hist.get("val_logwealth", []),
                                      hist.get("val_sharpe", []))]
        entry = {"requested_max_steps": budget, "completed_steps": int(metric["completed_steps"]),
                 "runtime_seconds": float(runtime), "process_peak_memory_mb": host_mb,
                 "gpu_peak_allocated_mb": gpu_mb, "best_checkpoint_step": int(metric["best_step"]),
                 "best_validation_log_wealth": float(metric["best_logwealth"]),
                 "best_validation_sharpe": float(metric["best_sharpe"]),
                 "early_stopping": metric["early_stopping"], "validation_curve": curve,
                 "run_root": root}
        result["runs"][str(budget)] = entry
        print("BUDGET_RESULT", json.dumps(entry, default=float), flush=True)
        with open(os.path.join(args.out_root, "training_budget_results.json.tmp"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, default=float)
        os.replace(os.path.join(args.out_root, "training_budget_results.json.tmp"),
                   os.path.join(args.out_root, "training_budget_results.json"))
    print("Saved", os.path.join(args.out_root, "training_budget_results.json"))


if __name__ == "__main__":
    main()

