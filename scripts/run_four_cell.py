#!/usr/bin/env python
"""Train only the isolated R0/R1 SAC cells under config/four_cell_freeze.yaml."""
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

from src.rl.four_cell_bc import assert_shared_actor_initialization, collect_shared_c0_trajectory
from src.rl.four_cell_config import FREEZE, architecture
from src.rl.four_cell_panel import build_four_cell_panel, four_cell_panel_signature
from src.rl.train import train_single_seed
from src.config import SAC_PARAMS


def _load_and_validate_bc(panel, path, allow_smoke):
    if not os.path.exists(path):
        raise SystemExit(f"shared BC missing: {path}; run scripts/run_four_cell_bc.py first")
    metric_path = os.path.splitext(path)[0] + "_metric.json"
    if not os.path.exists(metric_path):
        raise SystemExit(f"shared BC metric missing: {metric_path}")
    metric = json.load(open(metric_path))
    if metric.get("smoke") and not allow_smoke:
        raise SystemExit("refusing full experiment with a smoke BC clone; fit the non-smoke shared clone")
    if metric.get("panel_signature") != four_cell_panel_signature(panel):
        raise SystemExit("shared BC panel/preprocessing signature differs from the training panel")
    state = torch.load(path, map_location="cpu")
    O, _, B = collect_shared_c0_trajectory(panel)
    assert_shared_actor_initialization(state, O[:64], B[:64])
    return metric


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="one/few seeds, at most 5,000 steps")
    ap.add_argument("--cells", nargs="+", choices=["R0", "R1"], default=["R0", "R1"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--total-timesteps", type=int, default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--bc", default=None)
    args = ap.parse_args()

    frozen_seeds = list(map(int, FREEZE["rl"]["seeds"]))
    if args.smoke:
        seeds = args.seeds or [1]
        steps = min(args.total_timesteps or 5_000, 5_000)
        out_root = args.out_root or os.path.join(FREEZE["artifacts"]["output_root"], "smoke", "sweep")
        learning_starts, val_interval, ck_interval, log_interval = 200, 2_500, 2_500, 1_000
    else:
        seeds = args.seeds or frozen_seeds
        assert args.cells == ["R0", "R1"], "full freeze requires both R0 and R1"
        assert seeds == frozen_seeds, "full freeze requires matched seeds 1..10"
        steps = int(FREEZE["training"]["maximum_steps"])
        if args.total_timesteps is not None and args.total_timesteps != steps:
            raise SystemExit("full freeze maximum_steps cannot be overridden")
        out_root = args.out_root or os.path.join(FREEZE["artifacts"]["output_root"], "sweep")
        learning_starts = int(FREEZE["training"]["learning_starts"])
        val_interval = int(FREEZE["training"]["validation_interval"])
        ck_interval = int(FREEZE["training"]["checkpoint_interval"])
        log_interval = int(FREEZE["training"]["log_interval"])

    assert set(args.cells).issubset({"R0", "R1"})
    assert float(FREEZE["training"]["replay"]["stress_oversample_weight"]) == 1.0
    assert int(SAC_PARAMS["batch_size"]) == int(FREEZE["training"]["batch_size"])
    assert int(SAC_PARAMS["train_freq"]) == int(FREEZE["training"]["train_frequency"])
    assert int(SAC_PARAMS["gradient_steps"]) == int(FREEZE["training"]["gradient_steps"])
    panel = build_four_cell_panel(FREEZE["artifacts"]["regime_engine"])
    bc_path = args.bc or FREEZE["artifacts"]["bc_path"]
    bc_metric = _load_and_validate_bc(panel, bc_path, allow_smoke=args.smoke)
    actor_hidden, critic_hidden = architecture()
    es = dict(FREEZE["training"]["early_stopping"])

    os.makedirs(out_root, exist_ok=True)
    summary = {"schema": "four_cell_sweep/v1", "smoke": args.smoke, "cells": args.cells,
               "seeds": seeds, "steps": steps, "bc_metric": bc_metric, "runs": {}}
    for cell in args.cells:
        for seed in seeds:
            t0 = time.perf_counter()
            metric = train_single_seed(
                panel, cell, seed, out_root=out_root, arm="four_cell", algo="sac",
                total_timesteps=steps, learning_starts=learning_starts,
                checkpoint_interval=ck_interval, log_interval=log_interval, val_interval=val_interval,
                alpha_mode=str(FREEZE["rl"]["alpha_mode"]), fixed_alpha=float(FREEZE["rl"]["fixed_alpha"]),
                log_std_max_score=float(FREEZE["rl"]["log_std_max_score"]),
                log_std_max_lev=float(FREEZE["rl"]["log_std_max_leverage"]),
                reward_baseline=str(FREEZE["economics"]["reward_baseline"]),
                score_temperature=float(FREEZE["rl"]["score_temperature"]), bc_init=bc_path,
                r1_oversample=1.0, actor_hidden_dims=actor_hidden, critic_hidden_dims=critic_hidden,
                early_stopping=es,
            )
            runtime = time.perf_counter() - t0
            try:
                import psutil
                mi = psutil.Process().memory_info()
                peak_mb = float(getattr(mi, "peak_wset", mi.rss)) / (1024 ** 2)
            except Exception:
                peak_mb = float("nan")
            metric["wall_runtime_seconds"] = float(runtime)
            metric["process_peak_memory_mb"] = peak_mb
            summary["runs"][f"{cell}_seed{seed}"] = metric
            print(f"FOUR_CELL_RUNTIME {cell} seed={seed} seconds={runtime:.3f} peak_memory_mb={peak_mb:.3f}")
    with open(os.path.join(out_root, "four_cell_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    print("Saved", os.path.join(out_root, "four_cell_summary.json"))


if __name__ == "__main__":
    main()
