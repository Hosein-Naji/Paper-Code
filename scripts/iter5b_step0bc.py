#!/usr/bin/env python
"""Iteration-5b Steps 0b (hard-instability autopsy) + 0c (event study). VAL-ONLY, tau_s=2."""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import torch
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.rl.panel import build_master_panel
from src.rl.fp import FullPortfolioEnv
from src.rl.train import make_agent, resolve_arm
from src.config import SEEDS

SWEEP = os.path.join(ROOT, 'outputs/sweep_fp1_iter4/sac')
OUT = os.path.join(ROOT, 'outputs/analysis_fp1_iter5b'); os.makedirs(OUT, exist_ok=True)
TAU_S = 2.0
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
panel = build_master_panel(regime_engine='daily', fp_features=True)
arm, env_cls, act_dim = resolve_arm('full_portfolio')

def det_series(variant, seed):
    obs_dim = env_cls(panel, 'train', variant, seed=0).obs_dim
    ag = make_agent('sac', obs_dim, act_dim, dev, arm, learning_starts=10**9, total_timesteps=1000,
                    alpha_mode='fixed', fixed_alpha=0.003, log_std_max_score=-1.0, log_std_max_lev=-1.0,
                    score_temperature=TAU_S)
    ag.load(os.path.join(SWEEP, f'{variant}_seed{seed}', 'best.pt'), restore_training_state=False)
    env = FullPortfolioEnv(panel, 'val', variant, seed=seed)
    o = env.reset(); done = False; d, L, T, R = [], [], [], []
    while not done:
        a = ag.select_action(o, deterministic=True); o, _, done, info = env.step(a)
        d.append(info['date']); L.append(info['leverage']); T.append(info['turnover']); R.append(info['portfolio_return'])
    return pd.DataFrame({'lev': L, 'turn': T, 'ret': R}, index=pd.DatetimeIndex(d))

# collect seed-averaged daily series per variant
series = {v: [det_series(v, sd) for sd in SEEDS
              if os.path.exists(os.path.join(SWEEP, f'{v}_seed{sd}', 'best.pt'))] for v in ('soft','hard','none')}
idx = series['soft'][0].index
Lbar = {v: pd.concat([s['lev'] for s in series[v]], axis=1).mean(1).reindex(idx) for v in series}
Tbar = {v: pd.concat([s['turn'] for s in series[v]], axis=1).mean(1).reindex(idx) for v in series}

# --- regime-flip dates on the daily calibrated engine (val) ---
c = pd.read_csv('outputs/regime_primary_daily_joint.csv', index_col=0, parse_dates=True)
cc = c.reindex(idx, method='ffill')
flip = cc['hard_label'].ne(cc['hard_label'].shift(1))
flipwin = flip.rolling(7, center=True, min_periods=1).max().astype(bool)   # +/-3d window
stress = (cc['hard_label'] == cc['hard_label'].max())
entries = idx[stress.values & ~np.r_[False, stress.values[:-1]]]
exits = idx[(~stress.values) & np.r_[False, stress.values[:-1]]]

# --- 0b: mean |dw| (turnover) on flip-window vs non-flip days, per variant ---
print("=== 0b turnover: flip-window (+/-3d) vs calm days (seed-avg val) ===")
rows = []
for v in series:
    fw = Tbar[v][flipwin.values].mean(); cw = Tbar[v][~flipwin.values].mean()
    rows.append(dict(variant=v, turn_flipwin=round(float(fw), 4), turn_calm=round(float(cw), 4),
                     ratio=round(float(fw / cw), 2)))
print(pd.DataFrame(rows).to_string(index=False))
pd.DataFrame(rows).to_csv(f'{OUT}/step0b_flipday_turnover.csv', index=False)

# hard fail vs pass: train-log stability
print("\n=== 0b hard train-log stability (fail s8,s9 vs pass s3,s4) ===")
hr = []
for sd in (3, 4, 8, 9):
    tl = pd.read_csv(os.path.join(SWEEP, f'hard_seed{sd}', 'train_log.csv'))
    tail = slice(-6, None)
    hr.append(dict(seed=sd, status='pass' if sd in (3,4) else 'FAIL',
                   critic_loss_plateau=round(float(tl['critic_loss'].iloc[tail].mean()), 3),
                   actor_loss_plateau=round(float(tl['actor_loss'].iloc[tail].mean()), 1),
                   turnover_plateau=round(float(tl['turnover'].iloc[tail].mean()), 3),
                   tilt_plateau=round(float(tl['book_tilt'].iloc[tail].mean()), 3)))
print(pd.DataFrame(hr).to_string(index=False))
pd.DataFrame(hr).to_csv(f'{OUT}/step0b_hard_stability.csv', index=False)

# --- 0c: event study around stress entry/exit, seed-avg L_t + running drawdown ---
def event_avg(dates, W=10):
    out = {v: np.full(2 * W + 1, np.nan) for v in series}
    pos = {v: [[] for _ in range(2 * W + 1)] for v in series}
    ipos = {d: i for i, d in enumerate(idx)}
    for d in dates:
        k = ipos.get(d)
        if k is None or k - W < 0 or k + W >= len(idx):
            continue
        for v in series:
            for off in range(-W, W + 1):
                pos[v][off + W].append(Lbar[v].iloc[k + off])
    for v in series:
        out[v] = np.array([np.nanmean(p) if p else np.nan for p in pos[v]])
    return out

for label, dates in [('stress_entry', entries), ('stress_exit', exits)]:
    ev = event_avg(dates)
    df = pd.DataFrame(ev, index=range(-10, 11)); df.index.name = 'offset_days'
    df.to_csv(f'{OUT}/step0c_eventstudy_{label}.csv')
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for v, col in zip(('soft','hard','none'), ('#4C72B0','#DD8452','#55A868')):
        ax.plot(df.index, df[v], marker='o', ms=3, label=v, color=col)
    ax.axhline(1.0, color='gray', ls=':', label='EW (L=1)')
    ax.axvline(0, color='crimson', ls='--', alpha=0.5)
    ax.set_xlabel(f'trading days around {label} (n={len(dates)})'); ax.set_ylabel('seed-avg deterministic L_t')
    ax.set_title(f'Event study: leverage around daily {label} (val)'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f'{OUT}/step0c_eventstudy_{label}.png', dpi=150)
    print(f"\n{label} (n={len(dates)}) seed-avg L_t at offsets -3..+3:")
    print(df.loc[-3:3].round(3).to_string())

print("\nsaved -> outputs/analysis_fp1_iter5b/")
