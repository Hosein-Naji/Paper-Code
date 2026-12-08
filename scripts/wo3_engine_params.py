#!/usr/bin/env python
"""WO-3 (Stage-1 K documentation) -- recover the FROZEN SLV-1 engine's transition matrix, stationary
distribution, and expected state durations. Re-fits the engine with build_engine.py's EXACT recipe
(seed 42, StudentTHMMDiagonal K=3, 8 restarts, best-LL, RV-ordered relabel), then VERIFIES the re-fit
reproduces the frozen outputs/regime_primary_daily_slv1.csv before reporting A. Read-only; writes only
to outputs/wo3_engine_params.json."""
import os, sys, json, random
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
np.random.seed(42); random.seed(42)   # identical to build_engine.py:17
from src.config import TRAIN_END, VAL_END, JOINT_FEATURES, REGIME_K
from src.regimes import construct_daily_joint_features
from src.regime_engines import StudentTHMMDiagonal
from src.macro_lags import load_engine_macro, MACRO_ENGINE_COLS
from sklearn.preprocessing import StandardScaler

RV_IDX = JOINT_FEATURES.index('realized_variance')
FEAT_NAMES = list(JOINT_FEATURES) + list(MACRO_ENGINE_COLS)


def fit_studentt(Xtr, K=3, restarts=8):
    best = None
    for r in range(restarts):
        m = StudentTHMMDiagonal(K, random_state=r).fit(Xtr)
        if best is None or m.loglik_ > best.loglik_:
            best = m
    return best


def main():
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

    model = fit_studentt(Xtr, REGIME_K, 8)
    remap = {int(o): n for n, o in enumerate(np.argsort(model.mu[:, RV_IDX]))}  # ascending RV -> 0..K-1
    filt = model.filtered(Xf)
    # relabel posteriors + transition matrix into RV order
    def relab(P):
        out = np.zeros_like(P)
        for a, b in remap.items():
            out[:, b] = P[:, a]
        return out
    filt_re = relab(filt)
    A_re = np.zeros_like(model.A)
    for a, b in remap.items():
        for c, d in remap.items():
            A_re[b, d] = model.A[a, c]
    pi_re = relab(model.pi[None, :])[0]

    # --- verify reproduction against the frozen canonical CSV ---
    frozen = pd.read_csv('outputs/regime_primary_daily_slv1.csv', index_col=0, parse_dates=True)
    fcols = [f'p_regime_{i}' for i in range(REGIME_K)]
    max_abs_dev = float(np.max(np.abs(frozen[fcols].values - filt_re)))
    hard_match = bool((frozen['hard_label'].values == filt_re.argmax(1)).all())

    # --- stationary distribution (left eigenvector for eigenvalue 1) ---
    w, V = np.linalg.eig(A_re.T)
    k = int(np.argmin(np.abs(w - 1.0)))
    stat = np.real(V[:, k]); stat = stat / stat.sum()

    # --- expected duration (geometric dwell) = 1/(1-A_ii) ---
    dur = [float(1.0 / (1.0 - A_re[i, i])) for i in range(REGIME_K)]

    # --- empirical transition matrix from the frozen hard labels (train window), cross-check ---
    hard_tr = frozen.loc[frozen.index <= TRAIN_END, 'hard_label'].values.astype(int)
    C = np.zeros((REGIME_K, REGIME_K))
    for a, b in zip(hard_tr[:-1], hard_tr[1:]):
        C[a, b] += 1
    A_emp = C / C.sum(1, keepdims=True)
    # empirical train-window state frequencies
    freqs = np.bincount(hard_tr, minlength=REGIME_K) / len(hard_tr)

    out = {
        'verification': {'max_abs_posterior_dev_vs_frozen': max_abs_dev,
                         'hard_label_exact_match': hard_match,
                         'note': 'A reported below is authoritative iff max_abs_dev ~ 0 and hard_label_exact_match'},
        'K': REGIME_K, 'restarts': 8, 'train_loglik': float(model.loglik_),
        'per_state_nu_RVordered': [float(model.nu[o]) for o in np.argsort(model.mu[:, RV_IDX])],
        'transition_matrix_A_RVordered': A_re.tolist(),
        'stationary_distribution': [float(x) for x in stat],
        'expected_duration_td': dur,
        'initial_pi_RVordered': [float(x) for x in pi_re],
        'empirical_transition_matrix_train_hardlabels': A_emp.tolist(),
        'empirical_train_state_freq': [float(x) for x in freqs],
        'train_state_counts': [int(x) for x in np.bincount(hard_tr, minlength=REGIME_K)],
        'labels': {'0': 'calm (lowest RV emission mean)', '1': 'intermediate', '2': 'stress (highest RV, = REGIME_K-1)'},
    }
    json.dump(out, open('outputs/wo3_engine_params.json', 'w'), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
