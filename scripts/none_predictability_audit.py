#!/usr/bin/env python
"""R8 WO-6.3 / R11 §5 -- none-predictability audit. TRAIN-ONLY, pre-sweep, INTERPRETIVE (does not change any
arm's observations). Quantifies how much of the regime signal is ALREADY recoverable from the `none` arm's
base-28 observation -- i.e. the incremental value the HMM signal must clear beyond the deliberately strong
base features (METHODOLOGY §4 CONTRAST DEFINITION). Pre-registered expectation on record (R2, 2026-07-24):
HIGH predictability. Reported against that expectation explicitly.

  python scripts/none_predictability_audit.py
"""
import os, sys, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import cross_val_score, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from src.rl.sleeve_panel import build_sleeve_panel
from src.rl.sleeve_env import SleevePortfolioEnv
from src.config import REGIME_K


def main():
    panel = build_sleeve_panel(engine_tag='slv1')
    # none base-28 obs on TRAIN decision days (weekly), reconstructed from panel channels (0-20 exogenous;
    # prev_L/prev_sleeve_w are endogenous/rule-dependent -> excluded so the audit reads EXOGENOUS features only).
    env = SleevePortfolioEnv(panel, 'train', 'none', seed=0, episode_length_weeks=10 ** 9)
    dec = np.array([w[0] for w in env.weeks], int)
    feats = np.column_stack([
        panel['sleeve_mom21'][dec], panel['sleeve_vol21'][dec],
        panel['book_mom21'][dec], panel['book_mom63'][dec], panel['book_vol21'][dec], panel['book_vol63'][dec],
        panel['garch_sigma'][dec], panel['avg_corr63'][dec], panel['pc1_share63'][dec],
        panel['dd_from_peak'][dec], panel['days_under_water'][dec]]).astype(float)
    X = StandardScaler().fit_transform(np.nan_to_num(feats))
    hard = np.asarray(panel['contemporaneous_hard_regime'], int)[dec]
    soft = np.asarray(panel['slv1_soft_t1'], float)[dec]   # calibrated posterior (3 dims)
    base_rate = np.bincount(hard, minlength=REGIME_K).max() / len(hard)

    out = {'n_train_decision_weeks': int(len(dec)), 'expectation': 'HIGH (R2 2026-07-24)'}
    # hard label recoverability (5-fold CV accuracy vs majority base rate)
    acc = float(cross_val_score(LogisticRegression(max_iter=2000, C=1.0), X, hard, cv=5, scoring='accuracy').mean())
    out['hard_label'] = {'cv_accuracy': acc, 'majority_base_rate': float(base_rate),
                         'lift_over_base': acc - float(base_rate)}
    # soft posterior recoverability. The posteriors are NEAR-ONE-HOT (train p75 entropy 6.1e-5), so a linear
    # R2 on them is unreliable (near-binary target). The meaningful measure is the STRESS-STATE indicator
    # P(hard==stress) via classification (CV AUC + accuracy) -- this is what 'p_stress predictability' means.
    r2s = []
    for k in range(REGIME_K):
        pred = cross_val_predict(LinearRegression(), X, soft[:, k], cv=5)
        ss_res = ((soft[:, k] - pred) ** 2).sum(); ss_tot = ((soft[:, k] - soft[:, k].mean()) ** 2).sum()
        r2s.append(float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0)
    y_stress = (hard == REGIME_K - 1).astype(int)
    stress_auc = float(cross_val_score(LogisticRegression(max_iter=2000), X, y_stress, cv=5, scoring='roc_auc').mean())
    stress_acc = float(cross_val_score(LogisticRegression(max_iter=2000), X, y_stress, cv=5, scoring='accuracy').mean())
    # near-one-hot -> linear R2 meaningless; recorded, not used for the verdict
    out['soft_posterior_cvR2_UNRELIABLE'] = {f'state_{k}': r2s[k] for k in range(REGIME_K)}
    out['stress_indicator'] = {'cv_AUC': stress_auc, 'cv_accuracy': stress_acc,
                               'stress_base_rate': float(y_stress.mean())}
    verdict = ('HIGH (matches expectation)' if (acc - base_rate > 0.15 or stress_auc > 0.75)
               else 'LOW (REFUTES expectation)')
    out['verdict'] = verdict

    os.makedirs('outputs/none_predictability', exist_ok=True)
    json.dump(out, open('outputs/none_predictability/audit.json', 'w'), indent=2)
    print('=== none-predictability audit (TRAIN-only, interpretive) ===')
    print(f"  train decision weeks: {len(dec)}")
    print(f"  hard label: CV accuracy {acc:.3f} vs base rate {base_rate:.3f} (lift {acc-base_rate:+.3f})")
    print(f"  stress indicator P(hard==stress): CV AUC {stress_auc:.3f}, accuracy {stress_acc:.3f} "
          f"(base rate {y_stress.mean():.3f})")
    print(f"  soft posterior linear R2 (UNRELIABLE, near-one-hot): "
          + ", ".join(f"state{k} {r2s[k]:.2f}" for k in range(REGIME_K)))
    print(f"  VERDICT vs pre-registered HIGH expectation: {verdict}")


if __name__ == '__main__':
    main()
