"""WORKORDER Rev 3.4 -- PHASE 3 (D6c): 4-state probe engine, pre-registered before fitting.
ONE StudentTHMMDiagonal K=4, identical features/lags/train-window/code-path as SLV-1 (no search,
single fit, RV-ordered). Census vs the FROZEN gates: mixedness go-gate >= 25/157 val weekly decision
points with max filtered p < 0.9 (SLV-1: 12); Brier tolerance <= 1.15x SLV-1 train Brier = 0.01302
(both raw-4-state and collapsed-to-3 reported). GO -> soft4/hard4 arms join the smoke; NO-GO -> stop
at census (evidence one-hotness is a data property). Writes outputs/eval_v634/probe_k4/.
No test access; frozen slv1 artifacts NOT touched; n_trials unchanged.
"""
import os, sys, json, random
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
np.random.seed(42); random.seed(42)   # same seeds as build_engine (reproducible fit)
from src.config import TRAIN_END, VAL_START, VAL_END, JOINT_FEATURES
from src.regimes import construct_daily_joint_features
from src.regime_engines import StudentTHMMDiagonal
from src.macro_lags import load_engine_macro, MACRO_ENGINE_COLS
from src.calibration import brier_score_multiclass
from sklearn.preprocessing import StandardScaler

OUT = 'outputs/eval_v634/probe_k4'; os.makedirs(OUT, exist_ok=True)
RV_IDX = JOINT_FEATURES.index('realized_variance')
FEAT_NAMES = list(JOINT_FEATURES) + list(MACRO_ENGINE_COLS)
K = 4
SLV1_TRAIN_BRIER = 0.01132; BRIER_TOL = 1.15 * SLV1_TRAIN_BRIER   # = 0.01302 (Phase-0 constant)
GO_GATE = 25   # >= 25/157 mixed val weekly decision points

# --- identical feature construction to build_engine (SLV-1 recipe) ---
dret = pd.read_parquet('log_returns.parquet'); dret = dret[sorted(dret.columns)]
avail = dret.notna(); simple = np.expm1(dret.fillna(0.0))
book_ret = (simple * avail).sum(1) / avail.sum(1).clip(lower=1)
feats6 = construct_daily_joint_features(dret, book_ret).dropna()
macro = load_engine_macro(feats6.index)
feats = pd.concat([feats6, macro], axis=1).dropna()
tr = feats.index <= TRAIN_END
scaler = StandardScaler().fit(feats.loc[tr, FEAT_NAMES].values)
Xtr = scaler.transform(feats.loc[tr, FEAT_NAMES].values)
Xf = scaler.transform(feats[FEAT_NAMES].values)

# --- single K=4 fit, 8 restarts, best loglik (identical to fit_studentt) ---
best = None
for r in range(8):
    m = StudentTHMMDiagonal(K, random_state=r).fit(Xtr)
    if best is None or m.loglik_ > best.loglik_:
        best = m
model = best
remap = {int(o): n for n, o in enumerate(np.argsort(model.mu[:, RV_IDX]))}   # RV-ordered states


def relab(P):
    out = np.zeros_like(P)
    for a, b in remap.items():
        out[:, b] = P[:, a]
    return out


filt = relab(model.filtered(Xf))
A_re = np.zeros_like(model.A)
for a, b in remap.items():
    for c, d in remap.items():
        A_re[b, d] = model.A[a, c]
pi_re = relab(model.pi[None, :])[0]
fc = np.vstack([pi_re @ A_re, filt[:-1] @ A_re])     # 1-step forecast (RV-ordered)
hard = filt.argmax(1)
dates = feats.index
trm = np.asarray(dates <= TRAIN_END)
vam = np.asarray((dates >= VAL_START) & (dates <= VAL_END))

# --- weekly decision points (first trading day of each ISO week) ---
iso = dates.isocalendar(); wk = iso.year.values * 100 + iso.week.values
first = np.zeros(len(dates), bool); _, i0 = np.unique(wk, return_index=True); first[np.sort(i0)] = True
val_wk = vam & first
maxp_val = filt[val_wk].max(1)
n_mixed = int((maxp_val < 0.9).sum()); n_val_wk = int(val_wk.sum())

# --- Brier: train 1-step, raw-4-state AND collapsed-to-3 (merge the 2 middle RV states) ---
brier4 = float(brier_score_multiclass(fc[trm], hard[trm], K))
# collapse 4 RV-ordered states -> 3 (calm=0, mid=1u2, stress=3): matched to SLV-1's 3-state basis
C = np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]], float)
filt3 = filt @ C; fc3 = fc @ C; hard3 = filt3.argmax(1)
brier3 = float(brier_score_multiclass(fc3, hard3, 3))

self_persist = np.diag(A_re)
census = {
    'engine': 'studentt_K4+macro (probe, RV-ordered)', 'n_states': K, 'restarts': 8,
    'train_loglik_per_obs': float(model.loglik_ / len(Xtr)),
    'self_transition_diag': [float(x) for x in self_persist],
    'mixedness_go_gate': {'n_mixed_val_weeks': n_mixed, 'n_val_weeks': n_val_wk, 'gate': GO_GATE,
                          'slv1_reference': 12, 'PASS': bool(n_mixed >= GO_GATE)},
    'brier': {'raw_4state_train': brier4, 'collapsed_3state_train': brier3,
              'slv1_train_brier': SLV1_TRAIN_BRIER, 'tolerance_1.15x': BRIER_TOL,
              'collapse_method': 'merge RV-ordered middle states {1,2} -> one (calm/mid/stress)',
              'PASS_collapsed': bool(brier3 <= BRIER_TOL), 'PASS_raw4': bool(brier4 <= BRIER_TOL)},
    'val_maxp_pctiles': {p: float(np.percentile(maxp_val, q)) for p, q in [('p10', 10), ('p50', 50), ('p90', 90)]},
}
go = census['mixedness_go_gate']['PASS'] and census['brier']['PASS_collapsed']
census['DECISION'] = 'GO' if go else 'NO-GO (stop at census)'
json.dump(census, open(f'{OUT}/probe_census.json', 'w'), indent=2)
# persist the RV-ordered filtered path for transparency (no overwrite of any slv1 artifact)
pd.DataFrame({'date': dates, **{f'p_regime_{i}': filt[:, i] for i in range(K)}, 'hard_label': hard,
              'is_train': trm, 'is_val': vam}).to_csv(f'{OUT}/probe_k4_filtered.csv', index=False)

print(f'K=4 probe fit: loglik/obs={model.loglik_/len(Xtr):.3f}  self-transition diag={np.round(self_persist,4)}')
print(f'MIXEDNESS: {n_mixed}/{n_val_wk} val weekly decision points max filtered p<0.9 '
      f'(gate >={GO_GATE}; SLV-1 ref 12) -> {"PASS" if census["mixedness_go_gate"]["PASS"] else "FAIL"}')
print(f'  val max-p pctiles p10/p50/p90 = {census["val_maxp_pctiles"]}')
print(f'BRIER train: raw-4state={brier4:.5f}  collapsed-3state={brier3:.5f}  (tol {BRIER_TOL:.5f}) '
      f'-> collapsed {"PASS" if census["brier"]["PASS_collapsed"] else "FAIL"}')
print(f'DECISION: {census["DECISION"]}')
print(f'wrote {OUT}/probe_census.json + probe_k4_filtered.csv')
