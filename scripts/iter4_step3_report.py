#!/usr/bin/env python
"""Iteration-4 Step 3 report: read the 4 smoke runs + compute the EW-112 cumulative val log-wealth
reference, report against the criteria (train plateau exposure >= 1.0; val exposure not floor-pinned;
best-ckpt val logW >= 50% of EW's; plateau tilt <= 0.5; turnover within 2x of iter-3 best 0.375).
No compute beyond CSV reads + one EW val-window sum."""
import os, sys, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
ITER3_BEST_TURN = 0.3747   # iter-3 cap-1.0 a3e-3 plateau turnover

RUNS = {
    'SAC base-ew cap-1.0 a3e-3': 'outputs/smoke_fp1_iter4/sac_base_ew/none_seed1',
    'SAC base-ew tau_s=2':       'outputs/smoke_fp1_iter4/sac_base_ew_tau2/none_seed1',
    'PPO post-fix base-ew':      'outputs/smoke_fp1_iter4/ppo_fix_base_ew/none_seed1',
    'TD3 base-ew':               'outputs/smoke_fp1_iter4/td3_base_ew/none_seed1',
}

# EW-112 cumulative val log-wealth reference (sum log(1+ew_t) over val)
sys.path.insert(0, ROOT)
from src.rl.panel import build_master_panel
panel = build_master_panel(regime_engine='daily', fp_features=True)
vidx = panel['val_idx']; vidx = vidx[vidx >= panel['valid_start_idx']]
r = np.expm1(panel['daily_returns'][vidx]); av = panel['availability'][vidx]
ew_t = (r * av).sum(1) / np.clip(av.sum(1), 1, None)
EW_CUM_LOGW = float(np.sum(np.log(1.0 + ew_t)))
print(f"EW-112 cumulative val log-wealth reference = {EW_CUM_LOGW:.3f}  (50% threshold = {0.5*EW_CUM_LOGW:.3f})\n")

def g(tl, c):
    return tl[c].values if c in tl.columns else np.full(len(tl), np.nan)

rows = []
for name, d in RUNS.items():
    dd = os.path.join(ROOT, d)
    if not os.path.exists(os.path.join(dd, 'train_log.csv')):
        rows.append(dict(run=name, status='MISSING')); continue
    tl = pd.read_csv(os.path.join(dd, 'train_log.csv'))
    m = json.load(open(os.path.join(dd, 'metric.json')))
    h = np.load(os.path.join(dd, 'history.npy'), allow_pickle=True).item()
    tail = slice(-max(len(tl) // 5, 1), None)
    exp, turn, tilt, bvol = g(tl, 'gross_exposure'), g(tl, 'turnover'), g(tl, 'book_tilt'), g(tl, 'book_vol')
    ent, scap = g(tl, 'entropy'), g(tl, 'score_capfrac')
    best_logw = m.get('best_logwealth', float('nan'))
    rows.append(dict(
        run=name,
        exp_plateau=round(float(np.nanmean(exp[tail])), 3),
        exp_max=round(float(np.nanmax(exp)), 3),
        val_exp=str([round(x, 3) for x in h.get('val_exposure', [])]),
        val_logW=str([round(x, 3) for x in h.get('val_logwealth', [])]),
        tilt_plateau=round(float(np.nanmean(tilt[tail])), 3) if not np.all(np.isnan(tilt)) else None,
        book_vol_plateau=round(float(np.nanmean(bvol[tail])), 3) if not np.all(np.isnan(bvol)) else None,
        turn_plateau=round(float(np.nanmean(turn[tail])), 3),
        turn_vs_iter3=round(float(np.nanmean(turn[tail])) / ITER3_BEST_TURN, 2),
        best_logW=round(best_logw, 3),
        best_logW_pct_EW=round(100 * best_logw / EW_CUM_LOGW, 1),
        best_sharpe=round(m.get('best_sharpe', float('nan')), 3),
        ent_last=round(float(ent[~np.isnan(ent)][-1]), 1) if np.any(~np.isnan(ent)) else None,
    ))
df = pd.DataFrame(rows)
os.makedirs(os.path.join(ROOT, 'outputs/analysis_fp1_iter4'), exist_ok=True)
df.to_csv(os.path.join(ROOT, 'outputs/analysis_fp1_iter4/step3_smoke_summary.csv'), index=False)
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40)
print("=== Iteration-4 Step 2/3 smoke (30k x none x seed1, 4 runs) ===\n")
print(df.to_string(index=False))
print(f"\nCriteria: train plateau exp >= 1.0 | val exp not floor-pinned (>0.05) | best val logW >= "
      f"50% of EW ({0.5*EW_CUM_LOGW:.3f}) | plateau tilt <= 0.5 | turnover within 2x of iter-3 (0.375).")
print("saved -> outputs/analysis_fp1_iter4/step3_smoke_summary.csv")
