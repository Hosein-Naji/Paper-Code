"""WORKORDER Item 5 -- honest re-read of the completed v6 val sweep under corrected conventions.
Deterministic forward passes only (best.pt on val); NO retraining, NO test access, no frozen artifact
overwritten. Reuses evaluate_sleeves.eval_ckpt so the rollout is byte-identical to the official eval.

Corrections vs the shipped E1 (outputs/eval_v6/slv1/val/E1_performance_table.csv):
  (1) post-ruin capital earns rf (0.02/252) to window end, not 0.0;
  (2) three aggregations per arm: (i) daily-mean blend across seeds [current], (ii) median-seed,
      (iii) each seed compounded separately -> cross-seed mean/std of terminal log-wealth;
  (3) MeanExposure over the FULL window (0 after ruin) alongside the traded-life version.
Writes outputs/eval_v6/prereg34/E1_corrected_baseline.csv.
"""
import os, sys
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'scripts')); os.chdir(ROOT)
from src.stats import perf_metrics
from src.rl.sleeve_panel import build_sleeve_panel
from src.rl.train import resolve_arm
from src.config import RF_DAILY
from evaluate_sleeves import eval_ckpt

OUT = 'outputs/eval_v6/prereg34'; os.makedirs(OUT, exist_ok=True)
ARMS = ['soft', 'hard', 'none', 'macro_raw']
SEEDS = list(range(1, 11))
SWEEP = 'outputs/sweep_v6/slv1/sac'
MET = ['Sharpe', 'CAGR', 'Vol', 'MaxDD', 'Calmar', 'Sortino']

panel = build_sleeve_panel(engine_tag='slv1')
_, env_cls, _ = resolve_arm('sleeves')
total_weeks = len(env_cls(panel, 'val', 'none', seed=0).weeks)   # shared deterministic val week grid

idx = panel['val_idx']; idx = idx[idx >= panel['valid_start_idx']]
ref = pd.DatetimeIndex(panel['dates'][idx])

def align(r, dts, fill):
    return pd.Series(np.asarray(r, float), index=pd.DatetimeIndex(dts)).reindex(ref).fillna(fill).values

rows = []
for v in ARMS:
    runs = [eval_ckpt(panel, v, s, SWEEP, 'val') for s in SEEDS]
    runs = [r for r in runs if r is not None]
    n = len(runs)
    ruin = float(np.mean([r['ruined'] for r in runs]))
    # aligned matrices under the two fills
    M0 = np.vstack([align(r['returns'], r['dates'], 0.0) for r in runs])       # original convention
    Mrf = np.vstack([align(r['returns'], r['dates'], RF_DAILY) for r in runs])  # corrected: post-ruin earns rf

    blend0 = perf_metrics(M0.mean(0))
    blendrf = perf_metrics(Mrf.mean(0))
    per = [perf_metrics(Mrf[i]) for i in range(n)]                              # median-seed uses corrected fill
    med = {k: float(np.median([p[k] for p in per])) for k in MET}

    logw = np.array([np.log1p(Mrf[i]).sum() for i in range(n)])                 # terminal log-wealth per seed
    finalw = np.exp(logw)
    exp_full = float(np.mean([r['step_lev'].sum() / total_weeks for r in runs]))  # 0 after ruin
    exp_traded = float(np.mean([r['mean_exposure'] for r in runs]))               # current (traded-life)

    row = {'arm': v, 'n_seeds': n, 'RuinFreq': ruin,
           'total_val_weeks': total_weeks,
           'MeanExp_fullwindow': exp_full, 'MeanExp_tradedlife': exp_traded,
           'comp_logwealth_mean': float(logw.mean()), 'comp_logwealth_std': float(logw.std()),
           'comp_logwealth_median': float(np.median(logw)),
           'comp_finalwealth_mean': float(finalw.mean()), 'comp_finalwealth_median': float(np.median(finalw)),
           'n_seeds_negative_logwealth': int((logw < 0).sum())}
    for k in MET:
        row[f'blend0_{k}'] = float(blend0[k])       # original (fill 0.0) daily-mean blend
        row[f'blendRF_{k}'] = float(blendrf[k])     # corrected (fill rf) daily-mean blend
        row[f'medseed_{k}'] = med[k]                # median across seeds (corrected)
    rows.append(row)
    print(f'{v:10} ruin={ruin:.1f}  blend0_Sh={blend0["Sharpe"]:.3f} blendRF_Sh={blendrf["Sharpe"]:.3f} '
          f'medseed_Sh={med["Sharpe"]:.3f}  logW mean={logw.mean():+.3f} std={logw.std():.3f} med={np.median(logw):+.3f} '
          f'(neg {int((logw<0).sum())}/{n})  Exp full={exp_full:.2f} traded={exp_traded:.2f}')

df = pd.DataFrame(rows).set_index('arm')
cols = (['n_seeds', 'RuinFreq', 'total_val_weeks', 'MeanExp_fullwindow', 'MeanExp_tradedlife',
         'comp_logwealth_mean', 'comp_logwealth_std', 'comp_logwealth_median',
         'comp_finalwealth_mean', 'comp_finalwealth_median', 'n_seeds_negative_logwealth']
        + [f'blend0_{k}' for k in MET] + [f'blendRF_{k}' for k in MET] + [f'medseed_{k}' for k in MET])
df[cols].to_csv(f'{OUT}/E1_corrected_baseline.csv')
print('\nwrote', f'{OUT}/E1_corrected_baseline.csv')
print('\nSharpe summary (arm: blend0 -> blendRF -> median-seed):')
for v in ARMS:
    r = df.loc[v]; print(f'  {v:10} {r.blend0_Sharpe:.3f} -> {r.blendRF_Sharpe:.3f} -> {r.medseed_Sharpe:.3f}')
