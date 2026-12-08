"""Rev 3.4 confirmation item: re-emit the Phase-0.4 rule-level preview under the CAP-2 rule set
(the env the agents actually face), reported ALONGSIDE the original cap-3 version. Zero-RL, pre-smoke,
train/val only. RegimeVT legs are unchanged vs cap-3 (max L 1.97/1.98<2); plain VolTarget differs on
the 1184 calm days -> diff_t = RegimeVT - VolTarget shifts. Writes outputs/eval_v6/prereg34/
phase0_rule_preview_cap2.json (keeps the original phase0_rule_preview.json)."""
import os, sys, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.rl.sleeve_panel import build_sleeve_panel
from src.rl.sleeve_rules import sleeve_rules_extended
from src.stats import hac_regression
from src.config import SLEEVE_LEVERAGE_MAX

OUT = 'outputs/eval_v6/prereg34'
TRAIN_END = pd.Timestamp('2017-12-31'); VAL_START, VAL_END = pd.Timestamp('2018-01-01'), pd.Timestamp('2020-12-31')
K = 3; WINDOW = 10

df = pd.read_csv('outputs/regime_primary_daily_slv1.csv', parse_dates=['date']).set_index('date')
hard = df['hard_label'].values.astype(int); dates = df.index
panel = build_sleeve_panel(engine_tag='slv1')
bvol = pd.Series(np.asarray(panel['book_vol21'], float), index=pd.DatetimeIndex(panel['dates'])).reindex(dates).values

switch = np.r_[False, hard[1:] != hard[:-1]]; sw_pos = np.where(switch)[0]
def build_usw(lo, hi):
    u = np.zeros(len(dates), int)
    for p in sw_pos:
        u[max(0, p + lo): p + hi + 1] = 1
    return u
U_causal = build_usw(0, WINDOW); U_sym = build_usw(-WINDOW, WINDOW)

# rules through SleevePortfolioEnv (NOW clips at SLEEVE_LEVERAGE_MAX=2)
paths, _ = sleeve_rules_extended(panel, 'val')
def series(name):
    p = paths[name]; return pd.Series(np.asarray(p['returns'], float), index=pd.DatetimeIndex(p['dates']))
vt, svt, hvt = series('VolTarget'), series('SoftRegimeVolTarget'), series('HardRegimeVolTarget')
ridx = vt.index
uc = pd.Series(U_causal, index=dates).reindex(ridx).fillna(0).values
us = pd.Series(U_sym, index=dates).reindex(ridx).fillna(0).values
bv = pd.Series(bvol, index=dates).reindex(ridx).values

def preview(diff):
    y = diff.values; m = np.isfinite(y) & np.isfinite(bv)
    res = hac_regression(y[m], np.column_stack([uc[m], bv[m]]))
    def bkt(ind):
        return {'inside_mean': float(y[m][ind[m] == 1].mean()), 'outside_mean': float(y[m][ind[m] == 0].mean()),
                'n_inside': int((ind[m] == 1).sum()), 'n_outside': int((ind[m] == 0).sum())}
    return {'hac_diff_on_[const,U_sw_causal,book_vol21]': {
                'beta': [float(b) for b in res['beta']], 'tstat': [float(t) for t in res['tstat']],
                'pvalue': [float(p) for p in res['pvalue']], 'r2': float(res['r2']),
                'coef_order': ['const', 'U_sw_causal', 'book_vol21']},
            'bucket_means_causal[0,+10]': bkt(uc), 'bucket_means_sym[-10,+10]': bkt(us)}

cap2 = {'note': 'CAP-2 rule set (Rev 3.4 env, SLEEVE_LEVERAGE_MAX=2); RegimeVT legs unchanged vs cap-3, '
                'plain VolTarget caps at 2 on calm days; MECHANISM PREVIEW only, does not gate/modify the frozen spec.',
        'sleeve_leverage_max': SLEEVE_LEVERAGE_MAX,
        'SoftRegimeVolTarget_minus_VolTarget': preview(svt - vt),
        'HardRegimeVolTarget_minus_VolTarget': preview(hvt - vt)}
json.dump(cap2, open(f'{OUT}/phase0_rule_preview_cap2.json', 'w'), indent=2)

orig = json.load(open(f'{OUT}/phase0_rule_preview.json'))
def row(d, key):
    h = d[key]['hac_diff_on_[const,U_sw_causal,book_vol21]']; b = d[key]['bucket_means_causal[0,+10]']
    return (round(b['inside_mean'], 5), round(b['outside_mean'], 5), round(h['beta'][1], 5), round(h['tstat'][1], 3), round(h['pvalue'][1], 3))
print('diff = rule - VolTarget, causal U_sw window; (inside/day, outside/day, HAC beta_Usw, t, p)')
for key in ('SoftRegimeVolTarget_minus_VolTarget', 'HardRegimeVolTarget_minus_VolTarget'):
    print(f'  {key}')
    print(f'    cap-3 (original): {row(orig, key)}')
    print(f'    cap-2 (Rev 3.4) : {row(cap2, key)}')
print(f'wrote {OUT}/phase0_rule_preview_cap2.json (original phase0_rule_preview.json kept)')
