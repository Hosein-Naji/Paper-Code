#!/usr/bin/env python
"""Run the full Phase-5 evaluation (E1-E6) on a completed sweep.

Builds the master panel, evaluates each (variant, seed) best checkpoint on the TEST period, and
writes outputs/eval/ (E1 performance table, E2/E3 Sharpe-difference tests + CIs, E4 transition DiD,
E5 paired Wilcoxon, E6 forecast calibration). Requires a completed (or partial) sweep under --sweep-root.

    python scripts/evaluate.py                          # outputs/sweep
    python scripts/evaluate.py --sweep-root outputs/smoke --seeds 1
    python scripts/evaluate.py --regime-engine daily --period holdout   # v5/EXPLORATORY (4.4):
                                                                         # daily engine, evaluated
                                                                         # CONFIRMATORILY on the
                                                                         # 3.1 holdout extension only
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import argparse
import sys

import torch  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.rl.panel import build_master_panel    # noqa: E402
from src.eval import run_full_evaluation        # noqa: E402
from src.config import (SEEDS, ARM, REGIME_ENGINE, SWEEP_OUT_ROOT, SWEEP_OUT_ROOT_SIZER,   # noqa: E402
                        SWEEP_OUT_ROOT_SIZER_DAILY, SWEEP_OUT_ROOT_FP)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=["sizer", "full", "full_portfolio"], default=ARM,
                    help="FP-1 full_portfolio arm (default from config), v4/v5 sizer, or v3 full arm")
    ap.add_argument("--algo", choices=["sac", "ppo", "td3", "all"], default="all",
                    help="FP-1: which optimizer's sweep to evaluate; 'all' evaluates every algo "
                         "with a completed sweep under outputs/sweep_fp1/")
    ap.add_argument("--regime-engine", choices=["weekly", "daily"], default=REGIME_ENGINE,
                    help="'weekly' (pre-registered primary) or 'daily' (v5/EXPLORATORY, 4.4)")
    ap.add_argument("--period", choices=["test", "holdout"], default="test",
                    help="'test' (2020-2025-12-31, already looked at -- see the 3.2 contamination "
                         "log) or 'holdout' (2026H1 data extension, 3.1 -- confirmatory-only, use "
                         "this for the v5/daily-engine arm)")
    ap.add_argument("--sweep-root", default=None,
                    help="default: outputs/sweep_v5 for sizer+daily, outputs/sweep_v4 for sizer, "
                         "outputs/sweep for full")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--tau-s", type=float, default=None,
                    help="Iteration-4: score temperature tau_s the checkpoints were TRAINED at "
                         "(required to match training when metric.json predates the field; e.g. 2)")
    ap.add_argument("--out-dir", default=None,
                    help="default: outputs/eval_v5 for sizer+daily, outputs/eval_v4 for sizer, "
                         "outputs/eval for full")
    ap.add_argument("--canon", default=None,
                    help="regime canonical file for the regime-conditional/E4/E6 readouts; "
                         "default: outputs/regime_primary_daily_joint.csv for --regime-engine daily, "
                         "else outputs/regime_primary_weekly_joint.csv")
    args = ap.parse_args()
    canon = args.canon or ("outputs/regime_primary_daily_joint.csv" if args.regime_engine == "daily"
                           else "outputs/regime_primary_weekly_joint.csv")
    panel = build_master_panel(regime_engine=args.regime_engine,
                               fp_features=(args.arm == "full_portfolio"))

    if args.arm == "full_portfolio":
        algos = ["sac", "ppo", "td3"] if args.algo == "all" else [args.algo]
        algos = [a for a in algos
                 if args.sweep_root or os.path.isdir(os.path.join(SWEEP_OUT_ROOT_FP, a))]
        assert algos, f"no completed sweeps found under {SWEEP_OUT_ROOT_FP}/"
        jobs = [(a, args.sweep_root or os.path.join(SWEEP_OUT_ROOT_FP, a),
                 args.out_dir or os.path.join("outputs", "eval_fp1", a)) for a in algos]
    else:
        if args.arm == "sizer" and args.regime_engine == "daily":
            sweep_root_default, out_dir_default = SWEEP_OUT_ROOT_SIZER_DAILY, "outputs/eval_v5"
        elif args.arm == "sizer":
            sweep_root_default, out_dir_default = SWEEP_OUT_ROOT_SIZER, "outputs/eval_v4"
        else:
            sweep_root_default, out_dir_default = SWEEP_OUT_ROOT, "outputs/eval"
        jobs = [("sac", args.sweep_root or sweep_root_default, args.out_dir or out_dir_default)]

    for algo, sweep_root, out_dir in jobs:
        print(f"\n################ arm={args.arm} algo={algo} sweep_root={sweep_root} ################")
        res = run_full_evaluation(panel, sweep_root=sweep_root, seeds=args.seeds or SEEDS,
                                  score_temperature=args.tau_s,
                                  out_dir=out_dir, arm=args.arm, period=args.period, canon=canon,
                                  algo=algo)
        print("\n=== E1 performance table ===")
        print(res["E1_table"].round(3).to_string())
        if "E2_E3" in res:
            print("\n=== E2/E3 Sharpe-difference (primary: soft-none) ===")
            for k, v in res["E2_E3"].items():
                if "delta" in v:
                    print(f"  {k:16s} delta={v['delta']:+.3f}  p={v['pvalue']:.3f}")
                elif "lo" in v:
                    print(f"  {k:16s} point={v['point']:+.3f}  CI=({v['lo']:.3f},{v['hi']:.3f})")
        if "E4_transition_regression" in res:
            print("\n=== E4 continuous transition regression (HAC) ===")
            for k, v in res["E4_transition_regression"].items():
                if isinstance(v, dict):
                    print(f"  {k}: beta(dp_l1)={v['beta'][1]:+.5f} (p={v['pvalue'][1]:.3f}) "
                          f"beta(book_vol21)={v['beta'][2]:+.5f} (p={v['pvalue'][2]:.3f}) R2={v['r2']:.4f}")
        if "E4_DiD" in res:
            d = res["E4_DiD"]
            print(f"\n=== E4 transition DiD === DiD={d.get('did'):+.4f} "
                  f"CI=({d.get('lo'):.4f},{d.get('hi'):.4f}) threshold={d.get('threshold'):.3f}")
        if "E6_calibration" in res:
            e = res["E6_calibration"]
            print(f"\n=== E6 calibration === Brier HMM={e['brier_hmm']:.4f} "
                  f"persistence={e['brier_persistence']:.4f} DM={e['dm_hmm_vs_persistence']['dm']:.2f}")
        print(f"\nsaved -> {out_dir}/")


if __name__ == "__main__":
    main()
