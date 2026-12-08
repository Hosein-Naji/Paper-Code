"""WORKORDER Pre-Rev-3.4 verification -- Items 1-4 (zero-RL, train/val only, no engine refit).

Reads the FROZEN outputs/regime_primary_daily_slv1.csv + the SLV-1 sleeve panel (for book_vol21),
constructs two uncertainty-index candidates (U_sw switch-windows [EVAL-ONLY], U_inn_state model
surprise), a confound screen vs book_vol21, and TRAIN-only bucket thresholds. Writes deliverables to
outputs/eval_v6/prereg34/. No test access. No frozen artifact overwritten. n_trials unchanged.

U_inn_obs (predictive log-lik under the frozen emissions) is NOT computed: the fitted engine object
(Student-t emission mu/var/nu + transition A) is NOT persisted anywhere (only labels/forecast/moments
CSVs), and recomputing it requires a refit -- forbidden by the work order. Reported, then skipped.
"""
import os, sys, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: F401  -- import BEFORE numpy/pandas on this machine (DLL clash workaround)
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.rl.sleeve_panel import build_sleeve_panel
from src.stats import hac_regression

OUT = 'outputs/eval_v6/prereg34'
os.makedirs(OUT, exist_ok=True)
TRAIN_END = pd.Timestamp('2017-12-31')
VAL_START, VAL_END = pd.Timestamp('2018-01-01'), pd.Timestamp('2020-12-31')
STRESS = 2            # RV-ordered stress state (outputs/slv1_state_moments.json: stress_state=2)
WINDOW = 10           # U_sw +/- trading-day window (frozen constant)
K = 3

# ---- load frozen regime artifact ----
df = pd.read_csv('outputs/regime_primary_daily_slv1.csv', parse_dates=['date']).set_index('date')
filt = df[[f'p_regime_{i}' for i in range(K)]].values
pred = df[[f'pred_p_regime_{i}' for i in range(K)]].values   # 1-step forecast = filt[t-1] @ A
hard = df['hard_label'].values.astype(int)                    # filtered argmax
dates = df.index

# dp_l1 from the filtered probs (contemporaneous; the panel's slv1_dp_l1 is this lagged 1d for obs)
dp = np.r_[np.nan, np.abs(filt[1:] - filt[:-1]).sum(1)]

# ---- book_vol21 from the frozen SLV-1 panel, aligned to the regime dates ----
panel = build_sleeve_panel(engine_tag='slv1')
bvol = pd.Series(np.asarray(panel['book_vol21'], float), index=pd.DatetimeIndex(panel['dates'])).reindex(dates).values

tr = np.asarray(dates <= TRAIN_END)
va = np.asarray((dates >= VAL_START) & (dates <= VAL_END))

# weekly decision points = first trading day of each ISO week
iso = dates.isocalendar(); wk = iso.year.values * 100 + iso.week.values
first = np.zeros(len(dates), bool); _, idx0 = np.unique(wk, return_index=True); first[np.sort(idx0)] = True

# ============================ ITEM 1 -- U_sw (switch windows, EVAL-ONLY) ============================
switch = np.r_[False, hard[1:] != hard[:-1]]          # day where argmax filtered state changes
switch_pos = np.where(switch)[0]
U_sw = np.zeros(len(dates), int)
for p in switch_pos:
    U_sw[max(0, p - WINDOW): p + WINDOW + 1] = 1       # +/-10 td of any switch (uses FUTURE dates -> eval-only)

val_switch_dates = [d.date().isoformat() for d in dates[switch & va]]
def pbcorr(u, x, m):
    uu, xx = u[m].astype(float), x[m].astype(float); ok = np.isfinite(xx)
    return float(np.corrcoef(uu[ok], xx[ok])[0, 1])

item1 = {
    'definition': 'U_sw(t)=1 if t within +/-10 trading days of any argmax-filtered-state switch date, else 0',
    'EVAL_ONLY': True,
    'note': 'The +/-window uses FUTURE dates by construction (conditions post-hoc analysis, like NBER '
            'recession conditioning). MUST NEVER enter any observation vector or env input. Understood.',
    'window_td': WINDOW,
    'switch_count_train': int(switch[tr].sum()), 'switch_count_val': int(switch[va].sum()),
    'val_switch_dates': val_switch_dates,
    'pct_days_U_sw1_train': float(100 * U_sw[tr].mean()), 'pct_days_U_sw1_val': float(100 * U_sw[va].mean()),
    'n_weekly_decision_pts_val': int((first & va).sum()),
    'n_weekly_decision_pts_val_U_sw1': int(U_sw[first & va].sum()),
    'overlap_U_sw1_with_stress_days_val_pct': float(100 * ((U_sw == 1) & (hard == STRESS))[va].mean()),
    'stress_days_that_are_U_sw1_val_pct': float(100 * (U_sw[va & (hard == STRESS)] == 1).mean()) if (va & (hard == STRESS)).any() else None,
    'pointbiserial_corr_U_sw_book_vol21_val': pbcorr(U_sw, bvol, va),
}
json.dump(item1, open(f'{OUT}/U_sw_census.json', 'w'), indent=2)

# ============================ ITEM 2 -- U_inn (model surprise) ============================
engine_object_persisted = False   # verified: no pickle/joblib/npz of emission+transition params
U_inn_obs = None                  # -> U_inn_obs NOT computable without a refit (forbidden). Skipped.

# U_inn_state(t) = -log pred_p[t, k*(t)], k*(t)=argmax filtered state on day t
p_at_state = pred[np.arange(len(dates)), hard]
U_inn_state = -np.log(np.clip(p_at_state, 1e-300, 1.0))

def census(u, m):
    x = u[m][np.isfinite(u[m])]
    return {'n': int(len(x)), 'p50': float(np.quantile(x, .5)), 'p75': float(np.quantile(x, .75)),
            'p90': float(np.quantile(x, .9)), 'p99': float(np.quantile(x, .99)),
            'mean': float(x.mean()), 'max': float(x.max())}
def corr(a, b, m):
    aa, bb = a[m], b[m]; ok = np.isfinite(aa) & np.isfinite(bb)
    return float(np.corrcoef(aa[ok], bb[ok])[0, 1])

def top20(m, label):
    sub = pd.Series(U_inn_state, index=dates)[m].sort_values(ascending=False).head(20)
    return [{'date': d.date().isoformat(), 'U_inn_state': round(float(v), 4),
             'hard_state': int(hard[dates.get_loc(d)])} for d, v in sub.items()]

item2 = {
    'U_inn_obs': {'computed': False,
                  'reason': 'fitted engine object (Student-t emission mu/var/nu + transition A) is NOT '
                            'persisted (only labels/forecast/moments CSVs); computing -log p(x_t|info<t) '
                            'requires a refit, forbidden by this order. NOTE: SLV-1 is StudentTHMMDiagonal '
                            'with a CONSTANT transition A (regime_engines.py:99), not TVTP.'},
    'U_inn_state': {
        'definition': '-log pred_p[t, argmax_filtered_state(t)] (prob yesterday-forecast gave to today-state)',
        'train': census(U_inn_state, tr), 'val': census(U_inn_state, va),
        'corr_book_vol21_val': corr(U_inn_state, bvol, va),
        'corr_dp_l1_val': corr(U_inn_state, dp, va),
        'corr_book_vol21_train': corr(U_inn_state, bvol, tr),
        'corr_dp_l1_train': corr(U_inn_state, dp, tr),
        'top20_val_days': top20(va, 'val'), 'top20_train_days': top20(tr, 'train'),
    },
}
json.dump(item2, open(f'{OUT}/U_inn_census.json', 'w'), indent=2)
# daily series deliverable
pd.DataFrame({'date': dates, 'U_inn_state': U_inn_state, 'U_sw': U_sw, 'dp_l1': dp,
              'hard_label': hard, 'book_vol21': bvol,
              'is_train': tr, 'is_val': va, 'is_weekly_decision': first}
             ).to_csv(f'{OUT}/U_indices_daily.csv', index=False)

# ============================ ITEM 3 -- confound screen (val, daily) ============================
def hac_on_bvol(u):
    m = va & np.isfinite(u) & np.isfinite(bvol)
    res = hac_regression(u[m], bvol[m])
    return {'r2': float(res['r2']), 'beta_book_vol21': float(res['beta'][1]),
            'hac_t_book_vol21': float(res['tstat'][1]), 'pvalue': float(res['pvalue'][1]),
            'abs_corr_book_vol21': abs(corr(u, bvol, va)), 'lags': int(res['lags'])}
screen = {'U_sw': hac_on_bvol(U_sw.astype(float)), 'U_inn_state': hac_on_bvol(U_inn_state)}
for k in screen:
    screen[k]['UNUSABLE_flag'] = bool(screen[k]['abs_corr_book_vol21'] > 0.9)
# pairwise corr matrix over the val block
mat_vars = {'U_sw': U_sw.astype(float), 'U_inn_obs': np.full(len(dates), np.nan),
            'U_inn_state': U_inn_state, 'book_vol21': bvol, 'dp_l1': dp}
names = list(mat_vars); cmat = {}
for a in names:
    cmat[a] = {}
    for b in names:
        try:
            cmat[a][b] = round(corr(mat_vars[a], mat_vars[b], va), 4) if not (np.all(np.isnan(mat_vars[a][va])) or np.all(np.isnan(mat_vars[b][va]))) else None
        except Exception:
            cmat[a][b] = None
item3 = {'val_daily': True, 'decision_rule': '|corr(U, book_vol21)| > 0.9 on val -> UNUSABLE',
         'per_index': screen, 'pairwise_corr_matrix_val': cmat,
         'note_U_inn_obs': 'not computed (see U_inn_census.json) -> row/col NaN'}
json.dump(item3, open(f'{OUT}/U_confound_screen.json', 'w'), indent=2)

# ============================ ITEM 4 -- TRAIN-only bucket thresholds ============================
usable = {'U_sw': not screen['U_sw']['UNUSABLE_flag'], 'U_inn_state': not screen['U_inn_state']['UNUSABLE_flag']}
xt = U_inn_state[tr][np.isfinite(U_inn_state[tr])]
item4 = {
    'derived_from': 'TRAIN distribution only (<=2017-12-31); frozen for the Rev 3.4 amendment',
    'usable': usable,
    'U_inn_state': {'p75': float(np.quantile(xt, .75)), 'p90': float(np.quantile(xt, .90)),
                    'usable': usable['U_inn_state']},
    'U_sw': {'type': 'indicator as-is', 'window_td': WINDOW, 'usable': usable['U_sw']},
}
json.dump(item4, open(f'{OUT}/prereg34_thresholds.json', 'w'), indent=2)

print('ITEM1 U_sw:', json.dumps({k: item1[k] for k in ('switch_count_train','switch_count_val',
      'pct_days_U_sw1_train','pct_days_U_sw1_val','n_weekly_decision_pts_val','n_weekly_decision_pts_val_U_sw1',
      'pointbiserial_corr_U_sw_book_vol21_val')}, indent=0))
print('  val switches:', item1['switch_count_val'], item1['val_switch_dates'])
print('ITEM2 U_inn_state val census:', item2['U_inn_state']['val'])
print('  corr(U_inn_state, book_vol21) val =', round(item2['U_inn_state']['corr_book_vol21_val'],4),
      ' corr(U_inn_state, dp_l1) val =', round(item2['U_inn_state']['corr_dp_l1_val'],4))
print('  top5 val days:', [(d['date'], d['U_inn_state']) for d in item2['U_inn_state']['top20_val_days'][:5]])
print('ITEM3 screen:', json.dumps(screen, indent=0))
print('ITEM4 thresholds:', json.dumps(item4, indent=0))
print('\\nwrote:', os.listdir(OUT))
