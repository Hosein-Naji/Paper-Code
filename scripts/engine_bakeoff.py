#!/usr/bin/env python
"""Zero-RL regime-engine bake-off (operator-approved 2026-07-08). Fit each engine on TRAIN
(<=2017-12-31), score on VAL (2018-01-01..2020-12-31). NO test window, NO 2022, NO RL, NO policy.

Engines (12): Gaussian K3 (current) / K4, Student-t K3 / K4 -- each +-macro; TVTP-Gaussian K3 / K4
(macro-driven transitions); statistical jump model K3 +-macro. Feature base = the 6 JOINT_FEATURES
(book-derived), contemporaneous (same convention as the production daily engine -- lagging is an
RL-obs concern, not a signal-quality one). +macro appends {vix, credit_spread, yield_curve,
financial_stress} from macro_features_daily_fred.csv (re-pulled real series). All standardized on
TRAIN only.

Criteria per engine (val): held-out predictive log-lik/obs (= LL(train+val) - LL(train), conditional
on train history) + train BIC; one-step forecast Brier vs realized filtered hard label; belief
mixedness (% val days max-posterior < 0.9); mean dwell (hard-state run length); stress-entry lead on
Q4-2018 and COVID (entry date + book DD-at-entry + trading-days-before-trough). Stress = the highest
mean realized_variance state (feature index 3), identified per engine so it is comparable.

Jump model has no HMM likelihood: LL/BIC are Gaussian PSEUDO values (flagged), Brier from its path's
empirical transition matrix, mixedness 0 by construction (hard). Outputs -> outputs/bakeoff_2026-07-08/."""
import os, sys, json
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import random; np.random.seed(42); random.seed(42)

from src.config import TRAIN_END, VAL_START, VAL_END, JOINT_FEATURES
from src.regimes import construct_daily_joint_features, GaussianHMMDiagonal, fit_best_hmm, hmm_filtered
from src.regime_engines import (StudentTHMMDiagonal, TVTPGaussianHMM, StatisticalJumpModel,
                                gauss_logB, fb_stable)
from sklearn.preprocessing import StandardScaler

OUT = os.path.join(ROOT, 'outputs', 'bakeoff_2026-07-08'); os.makedirs(OUT, exist_ok=True)
RV_IDX = JOINT_FEATURES.index('realized_variance')             # stress = argmax mu[:, RV_IDX]
MACRO_COLS = ['vix', 'credit_spread', 'yield_curve', 'financial_stress']

# ---------------------------------------------------------------- data
dret = pd.read_parquet('log_returns.parquet'); dret = dret[sorted(dret.columns)]
avail = dret.notna(); simple = np.expm1(dret.fillna(0.0))
book_ret = (simple * avail).sum(1) / avail.sum(1).clip(lower=1)
wealth = (1 + book_ret).cumprod(); dd = 1 - wealth / wealth.cummax()   # book drawdown, full grid

feats = construct_daily_joint_features(dret, book_ret).dropna()
macro = pd.read_csv('macro_features_daily_fred.csv', index_col=0, parse_dates=True)[MACRO_COLS]
macro = macro.reindex(feats.index)
assert macro.loc[:VAL_END].isna().sum().sum() == 0, 'macro NaN in train/val span'

tr = feats.index <= TRAIN_END
va = (feats.index > TRAIN_END) & (feats.index <= VAL_END)
idx_all = feats.index[feats.index <= VAL_END]                  # train+val (fit history + scoring)
tr_all = idx_all <= TRAIN_END
val_pos = np.where((idx_all > TRAIN_END))[0]                   # positions of val rows within idx_all

sc_b = StandardScaler().fit(feats.loc[tr, JOINT_FEATURES].values)
sc_m = StandardScaler().fit(macro.loc[tr].values)
Xb = sc_b.transform(feats.loc[idx_all, JOINT_FEATURES].values)     # base, train+val
Xm = sc_m.transform(macro.loc[idx_all].values)                    # macro, train+val
Xbm = np.hstack([Xb, Xm])
Ntr = int(tr_all.sum()); Nval = len(val_pos)
print(f'feats {len(feats)} rows; train+val {len(idx_all)} (train {Ntr}, val {Nval}); '
      f'events in val. base d={Xb.shape[1]} macro p={Xm.shape[1]}')

# ---------------------------------------------------------------- event windows (peak->trough)
def event(lo, hi):
    w = wealth.loc[lo:hi]; peak = w.idxmax(); trough = w.loc[peak:].idxmin()
    return peak, trough
EVENTS = {'Q4_2018': event('2018-08-01', '2019-01-15'), 'COVID': event('2020-01-15', '2020-04-30')}
for k, (p, t) in EVENTS.items():
    print(f'  event {k}: peak {p.date()} -> trough {t.date()} (book DD {dd.loc[t]:.1%})')
grid = feats.index

# ---------------------------------------------------------------- metric helpers
def runs_mean(labels):
    if len(labels) == 0: return np.nan
    ch = np.flatnonzero(np.diff(labels) != 0); segs = np.diff(np.r_[-1, ch, len(labels) - 1])
    return float(np.mean(segs))

def brier_1step(filt, A_seq_or_A, tvtp=False):
    """filt (T,K) causal posteriors over train+val; forecast fc[t]=filt[t-1]@A. Brier on val rows."""
    K = filt.shape[1]; realized = filt.argmax(1)
    b = []
    for t in val_pos:
        if t == 0: continue
        A = A_seq_or_A[t] if tvtp else A_seq_or_A
        fc = filt[t - 1] @ A
        oh = np.eye(K)[realized[t]]
        b.append(((fc - oh) ** 2).sum())
    return float(np.mean(b))

def val_stats(filt):
    """mixedness (% val max-post<0.9), dwell (val hard-run mean)."""
    fv = filt[val_pos]; mix = float(np.mean(fv.max(1) < 0.9)); dwell = runs_mean(fv.argmax(1))
    return mix, dwell

def stress_leads(hard_full, stress_state):
    """hard_full: (len idx_all,) hard labels aligned to idx_all. For each event, first stress day in
    [peak, trough]; return dict of entry date / DD-at-entry / trading-days-before-trough."""
    out = {}
    hard = pd.Series(hard_full, index=idx_all)
    for k, (peak, trough) in EVENTS.items():
        seg = hard.loc[peak:trough]
        ent = seg[seg == stress_state]
        if len(ent):
            e = ent.index[0]
            lead_td = int(grid.searchsorted(trough) - grid.searchsorted(e))
            out[k] = (e.date().isoformat(), round(float(dd.loc[e]), 4), lead_td)
        else:
            out[k] = ('none', None, None)
    return out

def n_params_hmm(K, d, t=False, tvtp=False, p=0):
    base = (K - 1) + 2 * K * d                        # init + emissions
    if tvtp: return base + K * (K - 1) * (p + 1)       # covariate transition params
    return base + K * (K - 1) + (K if t else 0)        # static transitions (+ nu for t)

# ---------------------------------------------------------------- engine runners
rows = []; paths = {}

def record(name, family, K, macro_on, heldout_ll, bic, brier, mix, dwell, stress_state, hard_full,
           extra=''):
    leads = stress_leads(hard_full, stress_state)
    r = dict(engine=name, family=family, K=K, macro=macro_on,
             val_ll_per_obs=round(heldout_ll, 4), train_BIC=round(bic, 1),
             forecast_brier=round(brier, 4), pct_mixed=round(100 * mix, 1),
             mean_dwell_td=round(dwell, 1), stress_state=int(stress_state),
             Q4_2018_entry=leads['Q4_2018'][0], Q4_2018_DDatEntry=leads['Q4_2018'][1],
             Q4_2018_leadTD=leads['Q4_2018'][2],
             COVID_entry=leads['COVID'][0], COVID_DDatEntry=leads['COVID'][1],
             COVID_leadTD=leads['COVID'][2], note=extra)
    rows.append(r); paths[name] = pd.Series(hard_full, index=idx_all)
    print(f'  {name:22s} ll/obs {r["val_ll_per_obs"]:8.3f} BIC {r["train_BIC"]:10.1f} '
          f'Brier {r["forecast_brier"]:.3f} mixed {r["pct_mixed"]:4.1f}% dwell {r["mean_dwell_td"]:5.1f} '
          f'| Q4-18 {r["Q4_2018_entry"]}({r["Q4_2018_leadTD"]}td) COVID {r["COVID_entry"]}({r["COVID_leadTD"]}td)')

def run_gauss_or_t(family, K, macro_on):
    X = Xbm if macro_on else Xb; d = X.shape[1]
    Xtr = X[tr_all]; Xt = X
    if family == 'gauss':
        m = fit_best_hmm(Xtr, K, restarts=8)
        ll_tr = m.score(Xtr); ll_all = m.score(Xt); filt = hmm_filtered(m, Xt)
        t_flag = False
    else:
        best = None
        for r in range(4):
            mm = StudentTHMMDiagonal(K, random_state=r).fit(Xtr)
            if best is None or mm.loglik_ > best.loglik_: best = mm
        m = best; ll_tr = m.score(Xtr); ll_all = m.score(Xt); filt = m.filtered(Xt); t_flag = True
    heldout = (ll_all - ll_tr) / Nval
    bic = -2 * ll_tr + n_params_hmm(K, d, t=t_flag) * np.log(Ntr)
    brier = brier_1step(filt, m.A); mix, dwell = val_stats(filt)
    stress = int(np.argmax(m.mu[:, RV_IDX]))
    nm = f'{family}_K{K}{"+macro" if macro_on else ""}'
    record(nm, family, K, macro_on, heldout, bic, brier, mix, dwell, stress, filt.argmax(1))

def run_tvtp(K):
    Xtr = Xb[tr_all]; Ztr = Xm[tr_all]
    best = None
    for r in range(3):
        mm = TVTPGaussianHMM(K, random_state=r).fit(Xtr, Ztr)
        if best is None or mm.loglik_ > best.loglik_: best = mm
    m = best
    ll_tr = m.score(Xb[tr_all], Xm[tr_all]); ll_all = m.score(Xb, Xm)
    heldout = (ll_all - ll_tr) / Nval
    filt = m.filtered(Xb, Xm); A_seq = m._A_seq(Xm)
    bic = -2 * ll_tr + n_params_hmm(K, Xb.shape[1], tvtp=True, p=Xm.shape[1]) * np.log(Ntr)
    brier = brier_1step(filt, A_seq, tvtp=True); mix, dwell = val_stats(filt)
    stress = int(np.argmax(m.mu[:, RV_IDX]))
    record(f'tvtp_K{K}', 'tvtp', K, True, heldout, bic, brier, mix, dwell, stress, filt.argmax(1),
           extra='macro in transitions')

def run_jump(K, macro_on):
    X = Xbm if macro_on else Xb; Xtr = X[tr_all]
    # select lambda on TRAIN by a jump-penalized pseudo-BIC
    best = None
    for lam in [1, 2, 4, 8, 16, 32]:
        cand = min((StatisticalJumpModel(K, lam=lam, random_state=r).fit(Xtr) for r in range(3)),
                   key=lambda mm: mm.objective_)
        pll = cand.pseudo_loglik(Xtr, cand.labels_)
        njump = int((np.diff(cand.labels_) != 0).sum())
        pbic = -2 * pll + (2 * K * X.shape[1] + njump) * np.log(Ntr)
        if best is None or pbic < best[0]: best = (pbic, lam, cand, njump)
    pbic, lam, m, njump = best
    hard_all = m.assign(X)                                   # hard path over train+val
    pll_tr = m.pseudo_loglik(X[tr_all], hard_all[tr_all]); pll_all = m.pseudo_loglik(X, hard_all)
    heldout = (pll_all - pll_tr) / Nval                      # pseudo held-out
    # one-step Brier from empirical transition matrix (hard path)
    K_ = m.A.shape[0]; b = []
    for t in val_pos:
        if t == 0: continue
        fc = m.A[hard_all[t - 1]]; oh = np.eye(K_)[hard_all[t]]; b.append(((fc - oh) ** 2).sum())
    brier = float(np.mean(b)); dwell = runs_mean(hard_all[val_pos]); mix = 0.0   # hard -> one-hot
    stress = int(np.argmax(m.mu[:, RV_IDX]))
    record(f'jump_K{K}{"+macro" if macro_on else ""}', 'jump', K, macro_on, heldout, pbic, brier,
           mix, dwell, stress, hard_all, extra=f'PSEUDO ll/bic; lambda={lam}; njumps={njump}')

# ---------------------------------------------------------------- run all
print('\nfitting engines (train<=2017, score val 2018-2020) ...')
for K in (3, 4):
    for macro_on in (False, True):
        run_gauss_or_t('gauss', K, macro_on)
for K in (3, 4):
    for macro_on in (False, True):
        run_gauss_or_t('studentt', K, macro_on)
for K in (3, 4):
    run_tvtp(K)
run_jump(3, False); run_jump(3, True)

# ---------------------------------------------------------------- save
tbl = pd.DataFrame(rows)
tbl.to_csv(os.path.join(OUT, 'criteria_table.csv'), index=False)
pd.DataFrame({k: v for k, v in paths.items()}).to_csv(os.path.join(OUT, 'val_hard_paths.csv'))
json.dump({k: [str(p.date()), str(t.date())] for k, (p, t) in EVENTS.items()},
          open(os.path.join(OUT, 'events.json'), 'w'), indent=2)
print(f'\nsaved -> {OUT}/criteria_table.csv  ({len(tbl)} engines)')
