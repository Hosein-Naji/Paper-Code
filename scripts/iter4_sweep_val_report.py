#!/usr/bin/env python
"""Iteration-4 FULL SWEEP val-only analysis (30 seeds, outputs/sweep_fp1_iter4/sac).
VAL WINDOW ONLY (2018-01-01..2020-12-31); no test access. Decodes each best.pt at the TRAINING
tau_s=2 (else the book is wrong). Emits per-seed + per-variant tables + EW/^OEX reference."""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys, json
import torch
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.rl.panel import build_master_panel
from src.rl.fp import FullPortfolioEnv
from src.rl.train import make_agent, resolve_arm
from src.config import SEEDS, TRANSACTION_COST_RATE

SWEEP = os.path.join(ROOT, 'outputs/sweep_fp1_iter4/sac')
OUT = os.path.join(ROOT, 'outputs/analysis_fp1_iter4_sweep'); os.makedirs(OUT, exist_ok=True)
TAU_S = 2.0   # the sweep was launched with --tau-s 2 (recorded here; metric.json predates the field)
VARIANTS = ('soft', 'hard', 'none')
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

panel = build_master_panel(regime_engine='daily', fp_features=True)
arm, env_cls, act_dim = resolve_arm('full_portfolio')
vidx = panel['val_idx']; vidx = vidx[vidx >= panel['valid_start_idx']]
vdates = pd.DatetimeIndex(panel['dates'][vidx])
r_ = np.expm1(panel['daily_returns'][vidx]); av_ = panel['availability'][vidx]
ew_t = (r_ * av_).sum(1) / np.clip(av_.sum(1), 1, None)
EW_CUM_LOGW = float(np.sum(np.log(1 + ew_t)))


def sharpe(x):
    x = np.asarray(x, float); s = x.std(ddof=1)
    return 0.0 if len(x) < 2 or s < 1e-9 else float(np.clip(x.mean() / s * np.sqrt(252), -20, 20))
def cagr(x):
    w = float(np.prod(1 + np.asarray(x, float)));  return w ** (252 / len(x)) - 1 if w > 0 else np.nan
def cumlogw(x):
    return float(np.sum(np.log(np.clip(1 + np.asarray(x, float), 1e-6, None))))


def val_pass(variant, seed):
    bp = os.path.join(SWEEP, f'{variant}_seed{seed}', 'best.pt')
    obs_dim = env_cls(panel, 'train', variant, seed=0).obs_dim
    ag = make_agent('sac', obs_dim, act_dim, dev, arm, learning_starts=10**9, total_timesteps=1000,
                    alpha_mode='fixed', fixed_alpha=0.003, log_std_max_score=-1.0, log_std_max_lev=-1.0,
                    score_temperature=TAU_S)
    ag.load(bp, restore_training_state=False)
    env = FullPortfolioEnv(panel, 'val', variant, seed=seed)
    obs = env.reset(); done = False
    rets, levs, tilt, bru = [], [], [], []
    nfz = 0
    while not done:
        a = ag.select_action(obs, deterministic=True)
        obs, _, done, info = env.step(a)
        rets.append(info['portfolio_return']); levs.append(info['leverage'])
        tilt.append(info.get('book_tilt', 0.0)); bru.append(info.get('book_ret_unit', 0.0))
        nfz = info.get('n_freezes', 0)
    rets = np.array(rets); levs = np.array(levs); bru = np.array(bru)
    return dict(sharpe=sharpe(rets), cagr=cagr(rets), cumlogw=cumlogw(rets),
                exposure=float(levs.mean()), turnover=float(np.mean([abs(x) for x in np.diff(levs, prepend=0)])*0),
                mean_tilt=float(np.mean(tilt)),
                book_vol=float(bru.std() * np.sqrt(252)) if len(bru) else np.nan, n_freezes=int(nfz))


rows = []
for v in VARIANTS:
    for sd in SEEDS:
        mp = os.path.join(SWEEP, f'{v}_seed{sd}', 'metric.json')
        if not os.path.exists(os.path.join(SWEEP, f'{v}_seed{sd}', 'best.pt')):
            continue
        m = json.load(open(mp))
        vp = val_pass(v, sd)
        # val-trajectory volatility (selection-on-noise check) from history.npy
        h = np.load(os.path.join(SWEEP, f'{v}_seed{sd}', 'history.npy'), allow_pickle=True).item()
        vlw = h.get('val_logwealth', [])
        rows.append(dict(variant=v, seed=sd,
                         val_sharpe=round(vp['sharpe'], 3), val_cagr=round(vp['cagr'], 4),
                         val_cumlogW=round(vp['cumlogw'], 3),
                         cumlogW_pct_EW=round(100 * vp['cumlogw'] / EW_CUM_LOGW, 1),
                         best_exposure=round(vp['exposure'], 3), mean_tilt=round(vp['mean_tilt'], 3),
                         book_vol=round(vp['book_vol'], 4), n_freezes=vp['n_freezes'],
                         Tgate=('PASS' if (m.get('val_mean_exposure', 0) >= 0.05 and m.get('best_sharpe', -9) > 0) else 'fail'),
                         final_ckpt_exposure=round(m.get('val_mean_exposure', float('nan')), 3),
                         val_logW_peak=round(max(vlw), 3) if vlw else np.nan,
                         val_logW_final=round(vlw[-1], 3) if vlw else np.nan))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, 'per_seed_val.csv'), index=False)

# EW / ^OEX val reference
def bench_row(name, series):
    return dict(strategy=name, val_sharpe=round(sharpe(series), 3), val_cagr=round(cagr(series), 4),
                val_cumlogW=round(cumlogw(series), 3), cumlogW_pct_EW=round(100*cumlogw(series)/EW_CUM_LOGW, 1))
bench = [bench_row('EW-112', ew_t)]
oex_p = os.path.join(ROOT, 'outputs/benchmark_oex.csv')
if os.path.exists(oex_p):
    s = pd.read_csv(oex_p, index_col=0, parse_dates=True).iloc[:, 0]
    bench.append(bench_row('^OEX', s.reindex(vdates).pct_change().dropna().values))
bdf = pd.DataFrame(bench)

# per-variant aggregates (IQM + mean + dispersion)
def iqm(x):
    x = np.sort(np.asarray(x, float)); n = len(x); k = n // 4
    return float(x[k:n-k].mean()) if n-2*k > 0 else float(x.mean())
agg = []
for v in VARIANTS:
    g = df[df.variant == v]
    agg.append(dict(variant=v, n=len(g), Tgate_pass=int((g.Tgate == 'PASS').sum()),
                    val_sharpe_iqm=round(iqm(g.val_sharpe), 3), val_sharpe_med=round(g.val_sharpe.median(), 3),
                    val_cumlogW_iqm=round(iqm(g.val_cumlogW), 3),
                    cumlogW_pct_EW_iqm=round(iqm(g.cumlogW_pct_EW), 1),
                    val_cagr_iqm=round(iqm(g.val_cagr), 4), exposure_iqm=round(iqm(g.best_exposure), 3),
                    tilt_iqm=round(iqm(g.mean_tilt), 3), book_vol_iqm=round(iqm(g.book_vol), 4),
                    sharpe_seed_std=round(g.val_sharpe.std(), 3), n_ruin_freeze=int((g.n_freezes > 0).sum())))
adf = pd.DataFrame(agg)
bdf.to_csv(os.path.join(OUT, 'benchmarks_val.csv'), index=False)
adf.to_csv(os.path.join(OUT, 'per_variant_agg.csv'), index=False)

pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40)
print(f"EW-112 val cumulative log-wealth = {EW_CUM_LOGW:.3f}\n")
print("=== benchmarks (val window) ==="); print(bdf.to_string(index=False))
print("\n=== per-variant aggregates (IQM across 10 seeds; best.pt @ tau_s=2) ==="); print(adf.to_string(index=False))
print("\n=== per-seed (best.pt val) ==="); print(df.to_string(index=False))
print("\nsaved -> outputs/analysis_fp1_iter4_sweep/")
