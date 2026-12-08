#!/usr/bin/env python
"""DESIGN_V6_SLV1 §4 (§13.2) -- productionize a regime engine on RELEASE-LAGGED macro. Fit on train
(<=2017), freeze, persist signal + calibration tau + per-state moments; §4.5(b) train-event &
per-feature exhibits; §4.5(c) fold-stability.

  python scripts/build_engine.py --engine studentt_k3_macro --lag-check   # SLV-1 primary  (tag slv1)
  python scripts/build_engine.py --engine gauss_k3_macro                   # runner-up (§8) (tag gauss)

Zero-RL, train/val only. Outputs tagged by engine: regime_primary_daily_<tag>.csv (+ slim
label/forecast at repo root), calibration_tau_<tag>.json, <tag>_state_moments.json,
outputs/<tag>_engine_exhibits/. tag: studentt->slv1, gauss->gauss."""
import os, sys, json, argparse
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import random; np.random.seed(42); random.seed(42)

from src.config import TRAIN_END, VAL_START, VAL_END, JOINT_FEATURES, REGIME_K
from src.regimes import construct_daily_joint_features, fit_best_hmm, hmm_filtered
from src.regime_engines import StudentTHMMDiagonal
from src.macro_lags import load_engine_macro, MACRO_ENGINE_COLS
from src.calibration import temperature_scale, brier_score_multiclass
from sklearn.preprocessing import StandardScaler

RV_IDX = JOINT_FEATURES.index('realized_variance')
FEAT_NAMES = list(JOINT_FEATURES) + list(MACRO_ENGINE_COLS)
TAU_GRID = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
TAGS = {'studentt_k3_macro': 'slv1', 'gauss_k3_macro': 'gauss'}


def atomic_csv(df, path, **kw):
    t = path + '.tmp'; df.to_csv(t, **kw); os.replace(t, path)


def norm_entropy(P):
    P = np.clip(P, 1e-12, 1.0)
    return -(P * np.log(P)).sum(1) / np.log(P.shape[1])


def fit_studentt(Xtr, K=3, restarts=8):
    best = None
    for r in range(restarts):
        m = StudentTHMMDiagonal(K, random_state=r).fit(Xtr)
        if best is None or m.loglik_ > best.loglik_:
            best = m
    return best


def fit_and_filter(engine, Xtr, Xf, K=REGIME_K, restarts=8):
    if engine == 'studentt_k3_macro':
        m = fit_studentt(Xtr, K, restarts); return m, m.filtered(Xf), m.predict_proba(Xf)
    m = fit_best_hmm(Xtr, K, restarts=restarts); return m, hmm_filtered(m, Xf), m.predict_proba(Xf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', default='studentt_k3_macro', choices=list(TAGS))
    ap.add_argument('--lag-check', action='store_true')
    args = ap.parse_args()
    TAG = TAGS[args.engine]; IS_T = args.engine == 'studentt_k3_macro'
    EXO = os.path.join(ROOT, 'outputs', f'{TAG}_engine_exhibits'); os.makedirs(EXO, exist_ok=True)

    dret = pd.read_parquet('log_returns.parquet'); dret = dret[sorted(dret.columns)]
    avail = dret.notna(); simple = np.expm1(dret.fillna(0.0))
    book_ret = (simple * avail).sum(1) / avail.sum(1).clip(lower=1)
    feats6 = construct_daily_joint_features(dret, book_ret).dropna()
    macro = load_engine_macro(feats6.index)
    feats = pd.concat([feats6, macro], axis=1).dropna()
    X_cols = FEAT_NAMES
    tr = feats.index <= TRAIN_END; va = (feats.index > TRAIN_END) & (feats.index <= VAL_END)
    print(f'[{args.engine} tag={TAG}] {len(feats)} rows; train {int(tr.sum())} val {int(va.sum())}')

    scaler = StandardScaler().fit(feats.loc[tr, X_cols].values)
    Xtr = scaler.transform(feats.loc[tr, X_cols].values)
    Xf = scaler.transform(feats[X_cols].values)

    model, filt_raw, smoo_raw = fit_and_filter(args.engine, Xtr, Xf)
    remap = {int(o): n for n, o in enumerate(np.argsort(model.mu[:, RV_IDX]))}

    def relab(P):
        out = np.zeros_like(P)
        for a, b in remap.items():
            out[:, b] = P[:, a]
        return out

    filt, smoo = relab(filt_raw), relab(smoo_raw)
    A_re = np.zeros_like(model.A)
    for a, b in remap.items():
        for c, d in remap.items():
            A_re[b, d] = model.A[a, c]
    pi_re = relab(model.pi[None, :])[0]
    fc = np.vstack([pi_re @ A_re, filt[:-1] @ A_re])
    stress = REGIME_K - 1

    canon = pd.DataFrame(index=feats.index)
    for i in range(REGIME_K):
        canon[f'p_regime_{i}'] = filt[:, i]; canon[f'p_smoothed_{i}'] = smoo[:, i]
        canon[f'pred_p_regime_{i}'] = fc[:, i]
    canon['hard_label'] = filt.argmax(1); canon['hard_smoothed'] = smoo.argmax(1)
    canon['pred_hard_label'] = fc.argmax(1)
    canon['entropy_filtered'] = norm_entropy(filt); canon['entropy_forecast'] = norm_entropy(fc)
    canon.index.name = 'date'
    atomic_csv(canon, os.path.join(ROOT, 'outputs', f'regime_primary_daily_{TAG}.csv'))
    rcols = [f'p_regime_{i}' for i in range(REGIME_K)]; pcols = [f'pred_p_regime_{i}' for i in range(REGIME_K)]
    atomic_csv(canon[rcols + ['hard_label']], os.path.join(ROOT, f'regime_labels_daily_{TAG}.csv'))
    atomic_csv(canon[pcols + ['pred_hard_label']], os.path.join(ROOT, f'forecast_daily_{TAG}.csv'))
    print(f'persisted regime_primary_daily_{TAG}.csv (+ slim). stress state = {stress}.')

    # calibration tau
    vmask = (canon.index >= VAL_START) & (canon.index <= VAL_END)
    Pv = canon.loc[vmask, pcols].values; yv = canon.loc[vmask, 'hard_label'].values
    rows = [(t, brier_score_multiclass(temperature_scale(Pv, t), yv, REGIME_K)) for t in TAU_GRID]
    tau, tau_brier = min(rows, key=lambda r: r[1])
    assert np.array_equal(canon[pcols].values.argmax(1),
                          temperature_scale(canon[pcols].values, tau).argmax(1)), 'tau broke argmax'
    json.dump({'tau': float(tau), 'val_brier': float(tau_brier),
               'grid': [(float(t), float(b)) for t, b in rows], 'argmax_invariant': True},
              open(os.path.join(ROOT, 'outputs', f'calibration_tau_{TAG}.json'), 'w'), indent=2)
    print(f'calibration tau={tau} (val Brier {tau_brier:.4f}); argmax-invariance asserted.')

    # per-state moments from TRAIN hard labels
    tr_idx = feats.index[tr]; br_tr = book_ret.reindex(tr_idx).values; lb_tr = np.log1p(br_tr)
    hard_tr = canon.loc[tr_idx, 'hard_label'].values
    pooled = dict(sigma_s=float(np.std(lb_tr, ddof=1)), mu_daily=float(np.mean(br_tr)), var_daily=float(np.var(br_tr)))
    moments = {}
    for s in range(REGIME_K):
        m = hard_tr == s
        moments[s] = (dict(sigma_s=float(np.std(lb_tr[m], ddof=1)), mu_daily=float(np.mean(br_tr[m])),
                           var_daily=float(np.var(br_tr[m])), n_train=int(m.sum())) if m.sum() >= 30
                      else dict(**pooled, n_train=int(m.sum()), pooled_fallback=True))
    json.dump({'stress_state': stress, 'pooled': pooled, 'per_state': {int(k): v for k, v in moments.items()}},
              open(os.path.join(ROOT, 'outputs', f'{TAG}_state_moments.json'), 'w'), indent=2)
    print('per-state sigma_s:', {s: round(moments[s]['sigma_s'], 5) for s in range(REGIME_K)})

    # events
    wealth = (1 + book_ret).cumprod(); dd = 1 - wealth / wealth.cummax(); grid = feats.index

    def event(lo, hi):
        w = wealth.loc[lo:hi]; pk = w.idxmax(); return pk, w.loc[pk:].idxmin()

    def stress_entry(peak, trough):
        seg = canon.loc[peak:trough, 'hard_label']; ent = seg[seg == stress]
        if len(ent):
            e = ent.index[0]
            return e.date().isoformat(), round(float(dd.loc[e]), 4), int(grid.searchsorted(trough) - grid.searchsorted(e))
        return 'none', None, None

    covid_pk, covid_tr = event('2020-01-15', '2020-04-30'); covid_entry = stress_entry(covid_pk, covid_tr)
    q4_pk, q4_tr = event('2018-08-01', '2019-01-15'); q4_entry = stress_entry(q4_pk, q4_tr)
    print(f'SANITY: COVID stress entry {covid_entry[0]}; Q4-2018 {q4_entry[0]}')
    if IS_T:
        assert covid_entry[0] == '2020-02-25', f'COVID entry {covid_entry[0]} != 2020-02-25 (SLV-1 canon)'

    # §4.5(b) train-event exhibit
    train_events = {'GFC_2008': ('2007-10-01', '2009-03-31'), 'downgrade_2011': ('2011-05-01', '2011-11-30'),
                    'china_vol_2015_16': ('2015-06-01', '2016-03-31')}
    rows_ev = []
    for nm, (lo, hi) in train_events.items():
        pk, trh = event(lo, hi); e, ddv, lead = stress_entry(pk, trh)
        rows_ev.append(dict(event=nm, peak=str(pk.date()), trough=str(trh.date()),
                            trough_DD=round(float(dd.loc[trh]), 3), stress_entry=e, DD_at_entry=ddv,
                            lead_td=lead, frac_days_stress=round(float((canon.loc[pk:trh, 'hard_label'] == stress).mean()), 3)))
    atomic_csv(pd.DataFrame(rows_ev), os.path.join(EXO, 'train_event_exhibit.csv'), index=False)
    print('\n§4.5(b) train-event stress behavior:'); print(pd.DataFrame(rows_ev).to_string(index=False))

    # per-feature stress-vs-calm LLR around entries
    mu_re = np.zeros_like(model.mu); var_re = np.zeros_like(model.var)
    for a, b in remap.items():
        mu_re[b] = model.mu[a]; var_re[b] = model.var[a]
    contrib_rows = []
    for nm, entry in [('Q4_2018', q4_entry), ('COVID', covid_entry)]:
        if entry[0] == 'none':
            continue
        e = pd.Timestamp(entry[0]); win = feats.loc[e - pd.Timedelta(days=10):e + pd.Timedelta(days=10)]
        Xw = scaler.transform(win[X_cols].values)
        llr = -0.5 * ((Xw - mu_re[stress]) ** 2 / var_re[stress] - (Xw - mu_re[0]) ** 2 / var_re[0])
        for k, fn in enumerate(X_cols):
            contrib_rows.append(dict(event=nm, feature=fn, llr_stress_vs_calm=round(float(llr.mean(0)[k]), 4),
                                     is_macro=fn in MACRO_ENGINE_COLS))
    cdf = pd.DataFrame(contrib_rows); atomic_csv(cdf, os.path.join(EXO, 'per_feature_contribution.csv'), index=False)
    print('\n§4.5(b) per-feature stress-vs-calm LLR (top macro drivers):')
    for nm in cdf['event'].unique():
        top = cdf[(cdf.event == nm) & cdf.is_macro].sort_values('llr_stress_vs_calm', ascending=False).head(4)
        print(f'  {nm}: ' + ', '.join(f'{r.feature}={r.llr_stress_vs_calm:+.2f}' for r in top.itertuples()))

    # §4.5(c) fold-stability
    def runs_mean(lab):
        if len(lab) == 0: return np.nan
        ch = np.flatnonzero(np.diff(lab) != 0); return float(np.mean(np.diff(np.r_[-1, ch, len(lab) - 1])))
    vm = (feats.index >= VAL_START) & (feats.index <= VAL_END)
    fold_rows = []
    for end in ['2011-12-31', '2013-12-31', '2015-12-31', '2017-12-31']:
        fm = feats.index <= end
        sc = StandardScaler().fit(feats.loc[fm, X_cols].values)
        mf, fvr_raw, _ = fit_and_filter(args.engine, sc.transform(feats.loc[fm, X_cols].values),
                                        sc.transform(feats.loc[vm, X_cols].values), restarts=6)
        rmp = {int(o): n for n, o in enumerate(np.argsort(mf.mu[:, RV_IDX]))}
        fvr = np.zeros_like(fvr_raw)
        for a, b in rmp.items():
            fvr[:, b] = fvr_raw[:, a]
        Af = np.zeros_like(mf.A)
        for a, b in rmp.items():
            for c, d2 in rmp.items():
                Af[b, d2] = mf.A[a, c]
        fcv = np.vstack([fvr[0], fvr[:-1] @ Af]); realized = fvr.argmax(1)
        brier = float(((fcv - np.eye(REGIME_K)[realized]) ** 2).sum(1).mean())
        fold_rows.append(dict(train_end=end, brier=round(brier, 4),
                              pct_mixed=round(100 * float((fvr.max(1) < 0.9).mean()), 1),
                              dwell_td=round(runs_mean(fvr.argmax(1)), 1)))
    fdf = pd.DataFrame(fold_rows); atomic_csv(fdf, os.path.join(EXO, 'fold_stability.csv'), index=False)
    print('\n§4.5(c) fold-stability:'); print(fdf.to_string(index=False))
    collapse = (fdf.dwell_td < 5).any() or (fdf.brier > 0.25).any() or (fdf.pct_mixed > 40).any()
    print(f'  {"COLLAPSE -> re-selection (§4.5c)" if collapse else "STABLE (no collapse)"}')
    print(f'\nengine [{TAG}] productionization DONE.')


if __name__ == '__main__':
    main()
