#!/usr/bin/env python
"""Iteration-3 Step 3 report: read the 6 smoke runs and report against the pass criteria
(cap-saturation < 20% score head; turnover/cost >=5x reduction vs iter-2; exposure plateau >= ~0.5
train AND val not pinned at 0.05; entropy moving). No compute beyond reading CSVs + metric.json."""
import os, sys, json
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TCR = 0.001  # TRANSACTION_COST_RATE
RUNS = {
    'SAC cap-1.0 a3e-3':  'outputs/smoke_fp1_iter3/sac_c1.0_a3e-3/none_seed1',
    'SAC cap-1.6 a3e-3':  'outputs/smoke_fp1_iter3/sac_c1.6_a3e-3/none_seed1',
    'SAC cap-1.0 auto':   'outputs/smoke_fp1_iter3/sac_c1.0_auto/none_seed1',
    'SAC cap-1.6 auto':   'outputs/smoke_fp1_iter3/sac_c1.6_auto/none_seed1',
    'TD3 default(probe)': 'outputs/smoke_fp1_iter3/td3_default/none_seed1',
    'PPO default(probe)': 'outputs/smoke_fp1_iter3/ppo_default/none_seed1',
}
ITER2_TURN_PLATEAU = 0.1576   # a3e-3 iter-2 plateau turnover (step-0 table), reference for the 5x criterion

def g(tl, col):
    return tl[col].values if col in tl.columns else np.full(len(tl), np.nan)

rows = []
for name, d in RUNS.items():
    dd = os.path.join(ROOT, d)
    if not os.path.exists(os.path.join(dd, 'train_log.csv')):
        rows.append(dict(run=name, status='MISSING')); continue
    tl = pd.read_csv(os.path.join(dd, 'train_log.csv'))
    m = json.load(open(os.path.join(dd, 'metric.json')))
    h = np.load(os.path.join(dd, 'history.npy'), allow_pickle=True).item()
    tail = slice(-max(len(tl) // 5, 1), None)
    exp = g(tl, 'gross_exposure'); turn = g(tl, 'turnover'); tc = g(tl, 'tc')
    ent = g(tl, 'entropy'); scap = g(tl, 'score_capfrac')
    sls = g(tl, 'score_logstd_mean'); qt = g(tl, 'actor_q_term'); et = g(tl, 'actor_ent_term')
    turn_plateau = float(np.nanmean(turn[tail])) if not np.all(np.isnan(turn)) else float(np.nanmean(tc[tail]) / TCR)
    rows.append(dict(
        run=name,
        exp_10k=round(float(exp[9]), 3) if len(exp) > 9 else np.nan,
        exp_plateau=round(float(np.nanmean(exp[tail])), 3),
        exp_max=round(float(np.nanmax(exp)), 3),
        val_exp=str([round(x, 3) for x in h.get('val_exposure', [])]),
        val_logW=str([round(x, 3) for x in h.get('val_logwealth', [])]),
        val_sharpe=str([round(x, 2) for x in h.get('val_sharpe', [])]),
        turn_plateau=round(turn_plateau, 4),
        turn_vs_iter2=round(ITER2_TURN_PLATEAU / turn_plateau, 1) if turn_plateau > 0 else np.inf,
        costdrag_bpsyr=round(float(np.nanmean(tc[tail]) * 252 * 1e4), 1),
        score_capfrac=round(float(np.nanmean(scap[tail])), 3) if not np.all(np.isnan(scap)) else None,
        score_logstd=round(float(np.nanmean(sls[tail])), 3) if not np.all(np.isnan(sls)) else None,
        entropy_first=round(float(ent[~np.isnan(ent)][0]), 1) if np.any(~np.isnan(ent)) else None,
        entropy_last=round(float(ent[~np.isnan(ent)][-1]), 1) if np.any(~np.isnan(ent)) else None,
        q_term=round(float(np.nanmean(qt[tail])), 2) if not np.all(np.isnan(qt)) else None,
        ent_term=round(float(np.nanmean(et[tail])), 3) if not np.all(np.isnan(et)) else None,
        best_logW=round(m.get('best_logwealth', float('nan')), 3),
        best_sharpe=round(m.get('best_sharpe', float('nan')), 3),
    ))

df = pd.DataFrame(rows)
os.makedirs(os.path.join(ROOT, 'outputs/analysis_fp1_iter3'), exist_ok=True)
df.to_csv(os.path.join(ROOT, 'outputs/analysis_fp1_iter3/step3_smoke_summary.csv'), index=False)
pd.set_option('display.width', 240); pd.set_option('display.max_columns', 40)
print("=== Iteration-3 Step 2/3 smoke: 30k x none x seed1 (6 runs) ===\n")
print(df.to_string(index=False))
print("\nPASS CRITERIA (SAC): (i) score cap-sat < 0.20; (ii) turnover >=5x lower than iter-2 (0.158);"
      " (iii) exp plateau >= ~0.5 train AND val exp not pinned at 0.05; (iv) entropy below cap-max & moving.")
print("\nsaved -> outputs/analysis_fp1_iter3/step3_smoke_summary.csv")
