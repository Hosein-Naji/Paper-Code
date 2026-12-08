#!/usr/bin/env python
"""Iteration-3 Step 0 forensics (run_log_fp1.md 2026-07-06). No training. Reads existing
train_log.csv instrumentation (iter-1 alpha=0.1 + iter-2 4 configs) for training-time turnover
and cost drag, and loads stored best.pt checkpoints to measure per-head log_std cap-saturation on
a sample of on-policy val states. Compares against the 0.008/day deterministic-eval turnover."""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys, json
import torch
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.config import TRANSACTION_COST_RATE
from src.rl.agent import GaussianActor
import src.rl.agent as agmod
LOG_STD_MAX = 0.0   # the cap in force during all iter-1 / iter-2 runs

RUNS = {
    'iter1_a0.1(none_s1)': 'outputs/sweep_fp1/sac/none_seed1',
    'iter2_a1e-3':         'outputs/smoke_fp1_iter2/a1e-3/none_seed1',
    'iter2_a3e-3':         'outputs/smoke_fp1_iter2/a3e-3/none_seed1',
    'iter2_a1e-2':         'outputs/smoke_fp1_iter2/a1e-2/none_seed1',
    'iter2_auto113':       'outputs/smoke_fp1_iter2/auto113/none_seed1',
}

# ---------- (a),(b),(c) from train_log.csv ----------
print("=== Iteration-3 Step 0: training-time churn forensics ===")
print("tc column = TRANSACTION_COST_RATE(%.4f) * turnover  ->  turnover = tc / %.4f\n"
      % (TRANSACTION_COST_RATE, TRANSACTION_COST_RATE))
tbl = []
for name, d in RUNS.items():
    tl = pd.read_csv(os.path.join(ROOT, d, 'train_log.csv'))
    tc = tl['tc'].values
    turn = tc / TRANSACTION_COST_RATE
    row = dict(run=name,
               train_turnover_mean=float(turn.mean()),
               train_turnover_plateau=float(turn[-len(turn) // 5:].mean()),
               train_turnover_peak=float(turn.max()),
               cost_drag_bpsyr_mean=float(tc.mean() * 252 * 1e4),
               cost_drag_bpsyr_plateau=float(tc[-len(tc) // 5:].mean() * 252 * 1e4),
               exposure_plateau=float(tl['gross_exposure'].values[-len(tl) // 5:].mean()))
    tbl.append(row)
fdf = pd.DataFrame(tbl)
print(fdf.round(4).to_string(index=False))
print("\ndeterministic-eval turnover reference (from per_seed_val_metrics.csv, none variant):")
pv = pd.read_csv(os.path.join(ROOT, 'outputs/analysis_fp1_sac/per_seed_val_metrics.csv'))
det_turn = pv[pv.variant == 'none']['best_mean_turnover'].mean()
print(f"  eval mean turnover (none, best.pt) = {det_turn:.5f}/day  (cost drag "
      f"{det_turn * TRANSACTION_COST_RATE * 252 * 1e4:.1f} bps/yr)")
print(f"  ratio train-plateau / eval turnover per run:")
for r in tbl:
    print(f"    {r['run']:22s} {r['train_turnover_plateau'] / det_turn:6.1f}x")

# ---------- (d) per-head log_std cap-saturation from stored checkpoints ----------
print("\n=== per-head log_std cap-saturation on on-policy val states (cap = %.1f) ===" % LOG_STD_MAX)
from src.rl.panel import build_master_panel
from src.rl.fp import FullPortfolioEnv
from src.rl.train import make_agent, resolve_arm
panel = build_master_panel(regime_engine='daily', fp_features=True)
arm, env_cls, act_dim = resolve_arm('full_portfolio')
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
obs_dim = env_cls(panel, 'train', 'none', seed=0).obs_dim
N = 112

def cap_frac(run_dir, n_states=250):
    bp = os.path.join(ROOT, run_dir, 'best.pt')
    if not os.path.exists(bp):
        return None
    ag = make_agent('sac', obs_dim, act_dim, dev, arm, learning_starts=10**9, total_timesteps=1000,
                    alpha_mode='fixed', fixed_alpha=0.1)
    ag.load(bp, restore_training_state=False)
    env = FullPortfolioEnv(panel, 'val', 'none', seed=1)
    obs = env.reset(); done = False; obss = []
    while not done and len(obss) < n_states:
        obss.append(obs.copy())
        a = ag.select_action(obs, deterministic=True)
        obs, _, done, _ = env.step(a)
    O = torch.tensor(np.array(obss), dtype=torch.float32, device=dev)
    with torch.no_grad():
        _, log_std = ag.actor.forward(O)
    ls = log_std.cpu().numpy()                     # (S, 113)
    score_ls, lev_ls = ls[:, :N], ls[:, N]
    thr = LOG_STD_MAX - 0.01
    return dict(score_capfrac=float((score_ls >= thr).mean()),
                score_meanlogstd=float(score_ls.mean()),
                lev_capfrac=float((lev_ls >= thr).mean()),
                lev_meanlogstd=float(lev_ls.mean()), n_states=len(obss))

cap_rows = []
for name, d in RUNS.items():
    c = cap_frac(d)
    if c:
        cap_rows.append(dict(run=name, **c))
cdf = pd.DataFrame(cap_rows)
print(cdf.round(4).to_string(index=False))

os.makedirs(os.path.join(ROOT, 'outputs/analysis_fp1_iter3'), exist_ok=True)
fdf.to_csv(os.path.join(ROOT, 'outputs/analysis_fp1_iter3/step0_turnover.csv'), index=False)
cdf.to_csv(os.path.join(ROOT, 'outputs/analysis_fp1_iter3/step0_capfrac.csv'), index=False)
print("\nsaved -> outputs/analysis_fp1_iter3/")
