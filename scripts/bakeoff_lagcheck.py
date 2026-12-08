#!/usr/bin/env python
"""DESIGN_V6_SLV1 §4.5(a) -- MANDATORY lag-robust bake-off re-verification (zero-RL, train->val).

The 2026-07-08 bake-off selected studentt_K3+macro on UNLAGGED macro. §3.1 requires release-
availability lags on the engine-side macro (FRED publication delay + STLFSI4 weekly release) so the
engine only ever sees values publicly available at decision time. This script re-runs the K3 +macro
engine criteria under those release lags and compares to the unlagged rows, then applies the fixed
§4.5(a) decision rule.

Release-availability lag table (§3.1), config-driven here (moves to config.yaml at productionization):
  vix, vix_change        : 0 td  (market close, same day)
  yield_curve (T10Y2Y)   : +1 td (FRED next-business-day publication)
  credit_spread (BAA10Y) : +1 td (FRED next-business-day publication)
  financial_stress (STLFSI4): +5 td (weekly series; released ~1 wk after week-end -> conservative)

NO test window, NO 2022, NO RL. Outputs -> outputs/bakeoff_2026-07-08/lagcheck.csv."""
import os, sys
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import random; np.random.seed(42); random.seed(42)

from src.config import TRAIN_END, VAL_END, JOINT_FEATURES
from src.regimes import construct_daily_joint_features, GaussianHMMDiagonal, fit_best_hmm, hmm_filtered
from src.regime_engines import StudentTHMMDiagonal
from sklearn.preprocessing import StandardScaler

OUT = os.path.join(ROOT, 'outputs', 'bakeoff_2026-07-08')
RV_IDX = JOINT_FEATURES.index('realized_variance')
MACRO_COLS = ['vix', 'credit_spread', 'yield_curve', 'financial_stress']
RELEASE_LAG_TD = {'vix': 0, 'vix_change': 0, 'yield_curve': 1, 'credit_spread': 1,
                  'financial_stress': 5}

# ---- unit test (§3.1): a synthetic series with a known release lag maps to the correct trading days
def apply_release_lags(macro_full, lags):
    """Shift each column by its release lag (in trading days) on the FULL daily grid."""
    out = macro_full.copy()
    for c in out.columns:
        out[c] = out[c].shift(int(lags.get(c, 0)))
    return out

def _test_release_lag():
    idx = pd.bdate_range('2020-01-01', periods=20)
    s = pd.DataFrame({'a': np.arange(20.0), 'b': np.arange(20.0)}, index=idx)
    out = apply_release_lags(s, {'a': 0, 'b': 5})
    assert out['a'].equals(s['a']), 'zero-lag must be identity'
    assert out['b'].iloc[7] == s['b'].iloc[2] and np.isnan(out['b'].iloc[:5]).all(), 'lag=5 mis-mapped'
    print('[PASS] release-lag known-answer (lag=0 identity; lag=5 -> value shifted 5 trading days)')
_test_release_lag()

# ---------------------------------------------------------------- data
dret = pd.read_parquet('log_returns.parquet'); dret = dret[sorted(dret.columns)]
avail = dret.notna(); simple = np.expm1(dret.fillna(0.0))
book_ret = (simple * avail).sum(1) / avail.sum(1).clip(lower=1)
wealth = (1 + book_ret).cumprod(); dd = 1 - wealth / wealth.cummax()

feats = construct_daily_joint_features(dret, book_ret).dropna()
macro_full = pd.read_csv('macro_features_daily_fred.csv', index_col=0, parse_dates=True)[MACRO_COLS]
macro_lagged_full = apply_release_lags(macro_full, RELEASE_LAG_TD)

tr = feats.index <= TRAIN_END
idx_all = feats.index[feats.index <= VAL_END]
tr_all = idx_all <= TRAIN_END
val_pos = np.where(idx_all > TRAIN_END)[0]
Ntr = int(tr_all.sum()); Nval = len(val_pos); grid = feats.index

def event(lo, hi):
    w = wealth.loc[lo:hi]; peak = w.idxmax(); return peak, w.loc[peak:].idxmin()
EVENTS = {'Q4_2018': event('2018-08-01', '2019-01-15'), 'COVID': event('2020-01-15', '2020-04-30')}

sc_b = StandardScaler().fit(feats.loc[tr, JOINT_FEATURES].values)
Xb = sc_b.transform(feats.loc[idx_all, JOINT_FEATURES].values)

def macro_matrix(macro_src):
    m = macro_src.reindex(idx_all)
    assert m.isna().sum().sum() == 0, 'macro NaN in train/val after release-lag (expected: burn-in only)'
    sc = StandardScaler().fit(m.values[tr_all]); return sc.transform(m.values)

# ---------------------------------------------------------------- metrics (match engine_bakeoff.py)
def runs_mean(lab):
    if len(lab) == 0: return np.nan
    ch = np.flatnonzero(np.diff(lab) != 0); return float(np.mean(np.diff(np.r_[-1, ch, len(lab) - 1])))

def metrics(m, X, filt, t_model):
    ll_tr = m.score(X[tr_all]); ll_all = m.score(X)
    heldout = (ll_all - ll_tr) / Nval
    K = filt.shape[1]; realized = filt.argmax(1); b = []
    for t in val_pos:
        if t == 0: continue
        b.append(((filt[t - 1] @ m.A - np.eye(K)[realized[t]]) ** 2).sum())
    brier = float(np.mean(b))
    fv = filt[val_pos]; mix = 100 * float(np.mean(fv.max(1) < 0.9)); dwell = runs_mean(fv.argmax(1))
    stress = int(np.argmax(m.mu[:, RV_IDX]))
    hard = pd.Series(filt.argmax(1), index=idx_all)
    leads = {}
    for k, (pk, tr_) in EVENTS.items():
        seg = hard.loc[pk:tr_]; ent = seg[seg == stress]
        if len(ent):
            e = ent.index[0]; leads[k] = (e.date().isoformat(), round(float(dd.loc[e]), 4),
                                          int(grid.searchsorted(tr_) - grid.searchsorted(e)))
        else:
            leads[k] = ('none', None, None)
    return dict(ll=round(heldout, 3), brier=round(brier, 4), mixed=round(mix, 1),
                dwell=round(dwell, 1), stress=stress,
                Q4=f"{leads['Q4_2018'][0]}({leads['Q4_2018'][2]}td)",
                COVID=f"{leads['COVID'][0]}({leads['COVID'][2]}td)")

def fit_gauss(X):
    m = fit_best_hmm(X[tr_all], 3, restarts=8); return m, hmm_filtered(m, X)

def fit_t(X):
    best = None
    for r in range(4):
        mm = StudentTHMMDiagonal(3, random_state=r).fit(X[tr_all])
        if best is None or mm.loglik_ > best.loglik_: best = mm
    return best, best.filtered(X)

# ---------------------------------------------------------------- run
Xm_unlag = macro_matrix(macro_full)
Xm_lag = macro_matrix(macro_lagged_full)
rows = []
def add(name, m, X, filt, t): rows.append(dict(engine=name, **metrics(m, X, filt, t)))

print('\nfitting K3 engines (train<=2017, score val 2018-2020) ...')
mg, fg = fit_gauss(Xb); add('gauss_K3 (base, ref)', mg, Xb, fg, False)
mt, ft = fit_t(Xb); add('studentt_K3 (base, ref)', mt, Xb, ft, True)
for tag, Xm in [('UNLAGGED', Xm_unlag), ('release-LAGGED', Xm_lag)]:
    Xbm = np.hstack([Xb, Xm])
    mg, fg = fit_gauss(Xbm); add(f'gauss_K3+macro [{tag}]', mg, Xbm, fg, False)
    mt, ft = fit_t(Xbm); add(f'studentt_K3+macro [{tag}]', mt, Xbm, ft, True)

tbl = pd.DataFrame(rows)
tbl.to_csv(os.path.join(OUT, 'lagcheck.csv'), index=False)
print()
print(tbl.to_string(index=False))

# ---------------------------------------------------------------- §4.5(a) decision rule
print('\n' + '=' * 78 + '\n§4.5(a) DECISION\n' + '=' * 78)
def row(nm): return tbl[tbl.engine == nm].iloc[0]
gu, gl = row('gauss_K3+macro [UNLAGGED]'), row('gauss_K3+macro [release-LAGGED]')
tu, tl = row('studentt_K3+macro [UNLAGGED]'), row('studentt_K3+macro [release-LAGGED]')
print(f"ordering (val LL/obs, base features): studentt {row('studentt_K3 (base, ref)').ll} "
      f"vs gauss {row('gauss_K3 (base, ref)').ll}  -> t {'>' if row('studentt_K3 (base, ref)').ll > row('gauss_K3 (base, ref)').ll else '<='} gauss")
print(f"+macro LL ordering LAGGED: studentt {tl.ll} vs gauss {gl.ll} -> "
      f"t {'>' if tl.ll > gl.ll else '<='} gauss  (unlagged: t {tu.ll} vs gauss {gu.ll})")
q4_survives = ('none' not in gl.Q4) or ('none' not in tl.Q4)
print(f"Q4-2018 stress entry under LAGGED macro: gauss={gl.Q4}  studentt={tl.Q4}")
print(f"  -> Q4-2018 catch {'SURVIVES' if q4_survives else 'DISAPPEARS for BOTH'} under release lags.")
if not q4_survives:
    print("  => per §4.5(a): downgrade the early-warning claim in the write-up; design PROCEEDS "
          "(info-asymmetry rationale does not depend on a single event). LOG THIS.")
else:
    print("  => early-warning claim HOLDS under release lags.")
print(f"\nsaved -> {OUT}/lagcheck.csv")
