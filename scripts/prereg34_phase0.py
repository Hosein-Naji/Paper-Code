"""WORKORDER Rev 3.4 -- PHASE 0 (zero-RL addendum; freeze remaining constants). train/val only, no
refit, no test. Writes deliverables under outputs/eval_v6/prereg34/ (thresholds_v2 supersedes the
degenerate p75/p90 but the old file is KEPT). Reproduces prereg34_verify's index construction.

0.1 U_inn_state TRAIN p95/p99 -> prereg34_thresholds_v2.json (both generations + supersession note).
0.2 SLV-1 TRAIN 1-step Brier (pred_p vs realized argmax; frozen CSV) -> slv1_train_brier.json.
0.3 U_sw variants (causal[0,+10] merged PRIMARY; sym +-10; (0,+5]; +-5) census -> U_sw_variants_census.json.
0.4 Rule-level preview diff_t=({Soft,Hard}RegimeVolTarget - VolTarget) ~ const + U_sw_causal + book_vol21
    (HAC) + inside/outside bucket means (causal & sym10) -> phase0_rule_preview.json.
"""
import os, sys, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.rl.sleeve_panel import build_sleeve_panel
from src.rl.sleeve_rules import sleeve_rules_extended
from src.stats import hac_regression, brier_multiclass

OUT = 'outputs/eval_v6/prereg34'; os.makedirs(OUT, exist_ok=True)
TRAIN_END = pd.Timestamp('2017-12-31'); VAL_START, VAL_END = pd.Timestamp('2018-01-01'), pd.Timestamp('2020-12-31')
K = 3

df = pd.read_csv('outputs/regime_primary_daily_slv1.csv', parse_dates=['date']).set_index('date')
filt = df[[f'p_regime_{i}' for i in range(K)]].values
pred = df[[f'pred_p_regime_{i}' for i in range(K)]].values
hard = df['hard_label'].values.astype(int)
dates = df.index
tr = np.asarray(dates <= TRAIN_END); va = np.asarray((dates >= VAL_START) & (dates <= VAL_END))
iso = dates.isocalendar(); wk = iso.year.values * 100 + iso.week.values
first = np.zeros(len(dates), bool); _, idx0 = np.unique(wk, return_index=True); first[np.sort(idx0)] = True

panel = build_sleeve_panel(engine_tag='slv1')
bvol = pd.Series(np.asarray(panel['book_vol21'], float), index=pd.DatetimeIndex(panel['dates'])).reindex(dates).values

# ---------- 0.1 U_inn_state train p95/p99 ----------
U_inn = -np.log(np.clip(pred[np.arange(len(dates)), hard], 1e-300, 1.0))
xt = U_inn[tr][np.isfinite(U_inn[tr])]
old = json.load(open(f'{OUT}/prereg34_thresholds.json'))
v2 = {'supersession_note': 'Rev 3.4 Phase 0.1: U_inn_state buckets move to TRAIN p95/p99. The Rev-3.3 '
      'p75/p90 (0.00716/0.00721) are DEGENERATE (spike-at-floor: ~90% of train days at -log(0.993)=0.007, '
      'so p75~=p90). Old file prereg34_thresholds.json KEPT, not deleted.',
      'generation_1_superseded': {'U_inn_state_p75': old['U_inn_state']['p75'], 'U_inn_state_p90': old['U_inn_state']['p90']},
      'generation_2_active': {'U_inn_state_p95': float(np.quantile(xt, .95)),
                              'U_inn_state_p99': float(np.quantile(xt, .99)),
                              'derived_from': 'TRAIN only (<=2017-12-31)', 'n_train': int(len(xt))},
      'U_sw': old['U_sw']}
json.dump(v2, open(f'{OUT}/prereg34_thresholds_v2.json', 'w'), indent=2)

# ---------- 0.2 SLV-1 TRAIN 1-step Brier ----------
brier_tr = float(brier_multiclass(pred[tr], hard[tr]))
brier_va = float(brier_multiclass(pred[va], hard[va]))
b02 = {'slv1_train_1step_brier': brier_tr, 'slv1_val_1step_brier': brier_va,
       'definition': 'brier_multiclass(pred_p_regime, realized argmax hard_label); frozen CSV, no refit',
       'probe_tolerance_1.15x_train': 1.15 * brier_tr,
       'note': 'reference constant for the Phase-3 probe go-gate (Brier <= 1.15x this train value)'}
json.dump(b02, open(f'{OUT}/slv1_train_brier.json', 'w'), indent=2)

# ---------- 0.3 U_sw variants ----------
switch = np.r_[False, hard[1:] != hard[:-1]]
switch_pos = np.where(switch)[0]
def build_usw(lo, hi):
    u = np.zeros(len(dates), int)
    for p in switch_pos:
        u[max(0, p + lo): p + hi + 1] = 1
    return u
VARIANTS = {'causal_0_p10_PRIMARY': (0, 10), 'sym_pm10_SECONDARY': (-10, 10),
            'causal_0_p5_ROBUST': (1, 5), 'sym_pm5_ROBUST': (-5, 5)}
def clusters(u):
    return int(np.sum(np.diff(np.r_[0, u, 0]) == 1))
def pb(u, m):
    uu, xx = u[m].astype(float), bvol[m]; ok = np.isfinite(xx)
    return float(np.corrcoef(uu[ok], xx[ok])[0, 1])
usw = {}
c03 = {'unique_switches_train': int(switch[tr].sum()), 'unique_switches_val': int(switch[va].sum())}
for name, (lo, hi) in VARIANTS.items():
    u = build_usw(lo, hi); usw[name] = u
    c03[name] = {'offset_range': [lo, hi], 'merged_clusters_val': clusters(u[va]),
                 'merged_clusters_train': clusters(u[tr]),
                 'pct_val_day_coverage': float(100 * u[va].mean()),
                 'weekly_decision_pts_val_covered': int(u[first & va].sum()),
                 'weekly_decision_pts_val_total': int((first & va).sum()),
                 'corr_book_vol21_val': pb(u, va)}
json.dump(c03, open(f'{OUT}/U_sw_variants_census.json', 'w'), indent=2)
U_sw_causal = usw['causal_0_p10_PRIMARY']; U_sw_sym = usw['sym_pm10_SECONDARY']

# ---------- 0.4 rule-level preview ----------
paths, _ = sleeve_rules_extended(panel, 'val')
def series(name):
    p = paths[name]; return pd.Series(np.asarray(p['returns'], float), index=pd.DatetimeIndex(p['dates']))
vt = series('VolTarget'); svt = series('SoftRegimeVolTarget'); hvt = series('HardRegimeVolTarget')
ridx = vt.index
uc = pd.Series(U_sw_causal, index=dates).reindex(ridx).fillna(0).values
us = pd.Series(U_sw_sym, index=dates).reindex(ridx).fillna(0).values
bv = pd.Series(bvol, index=dates).reindex(ridx).values

def preview(diff, label):
    y = diff.values; m = np.isfinite(y) & np.isfinite(bv)
    res = hac_regression(y[m], np.column_stack([uc[m], bv[m]]))
    def bkt(ind):
        return {'inside_mean': float(y[m][ind[m] == 1].mean()), 'outside_mean': float(y[m][ind[m] == 0].mean()),
                'n_inside': int((ind[m] == 1).sum()), 'n_outside': int((ind[m] == 0).sum())}
    return {'hac_diff_on_[const,U_sw_causal,book_vol21]': {
                'beta': [float(b) for b in res['beta']], 'se': [float(s) for s in res['se']],
                'tstat': [float(t) for t in res['tstat']], 'pvalue': [float(p) for p in res['pvalue']],
                'r2': float(res['r2']), 'lags': int(res['lags']),
                'coef_order': ['const', 'U_sw_causal', 'book_vol21']},
            'bucket_means_causal[0,+10]': bkt(uc), 'bucket_means_sym[-10,+10]': bkt(us)}
p04 = {'note': 'MECHANISM PREVIEW only; does not modify any spec. diff_t = rule - VolTarget daily net returns, val.',
       'SoftRegimeVolTarget_minus_VolTarget': preview(svt - vt, 'soft'),
       'HardRegimeVolTarget_minus_VolTarget': preview(hvt - vt, 'hard')}
json.dump(p04, open(f'{OUT}/phase0_rule_preview.json', 'w'), indent=2)

print('0.1 U_inn_state TRAIN p95/p99 =', round(v2['generation_2_active']['U_inn_state_p95'], 4),
      '/', round(v2['generation_2_active']['U_inn_state_p99'], 4), '(superseded p75/p90 ~0.0072)')
print('0.2 SLV-1 train Brier =', round(brier_tr, 5), ' val Brier =', round(brier_va, 5),
      ' probe tol 1.15x =', round(1.15 * brier_tr, 5))
print('0.3 U_sw variants (val): ', {k: (c03[k]['merged_clusters_val'], round(c03[k]['pct_val_day_coverage'], 1),
      c03[k]['weekly_decision_pts_val_covered'], round(c03[k]['corr_book_vol21_val'], 3)) for k in VARIANTS})
print('    (tuple = merged_clusters, %val-cov, wk-dec-pts, corr_bvol)')
print('0.4 soft-VT causal bucket:', {k: round(v, 5) for k, v in p04['SoftRegimeVolTarget_minus_VolTarget']['bucket_means_causal[0,+10]'].items()})
print('    soft-VT HAC U_sw_causal beta/t/p:',
      [round(p04['SoftRegimeVolTarget_minus_VolTarget']['hac_diff_on_[const,U_sw_causal,book_vol21]'][k][1], 5) for k in ('beta', 'tstat', 'pvalue')])
print('    hard-VT causal bucket:', {k: round(v, 5) for k, v in p04['HardRegimeVolTarget_minus_VolTarget']['bucket_means_causal[0,+10]'].items()})
print('    hard-VT HAC U_sw_causal beta/t/p:',
      [round(p04['HardRegimeVolTarget_minus_VolTarget']['hac_diff_on_[const,U_sw_causal,book_vol21]'][k][1], 5) for k in ('beta', 'tstat', 'pvalue')])
print('wrote:', [f for f in os.listdir(OUT) if 'phase0' in f or 'v2' in f or 'brier' in f or 'variants' in f])
