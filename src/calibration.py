"""FP-1 temperature calibration of the daily-engine HMM probabilities (DESIGN_FP1.md §5).

Temperature scaling p_i^(1/tau) / sum_j p_j^(1/tau) is ARGMAX-INVARIANT for any tau > 0
(x -> x^(1/tau) is monotone), so the hard and none variants are untouched by construction
(unit-tested). tau is selected on the VALIDATION window only (Brier score of the calibrated
one-step forecast against the realized filtered hard label); the train-window Brier is recorded
alongside for the record. Test is never touched. The selected tau is cached to
outputs/calibration_tau_daily.json (atomic write); config fp.calibration_tau overrides when set.
"""
import json
import os
import numpy as np
import pandas as pd
from .config import *


def temperature_scale(P, tau):
    """p^(1/tau), renormalized along the last axis. tau=1 -> identity (up to fp roundoff)."""
    P = np.clip(np.asarray(P, dtype=np.float64), 1e-12, 1.0)
    Q = P ** (1.0 / float(tau))
    return Q / Q.sum(axis=-1, keepdims=True)


def brier_score_multiclass(P, labels, k):
    onehot = np.eye(k)[np.asarray(labels, int)]
    return float(((np.asarray(P, float) - onehot) ** 2).sum(axis=1).mean())


def select_calibration_tau(canon_path='outputs/regime_primary_daily_joint.csv',
                           cache_path='outputs/calibration_tau_daily.json'):
    """Returns the calibration temperature for the daily engine's probability outputs.

    Priority: config fp.calibration_tau (explicit override) > cached selection > fresh selection
    on the val window (Brier primary, per DESIGN_FP1.md §5) over FP_CALIBRATION_TAU_GRID."""
    if FP_CALIBRATION_TAU is not None:
        return float(FP_CALIBRATION_TAU)
    if os.path.exists(cache_path):
        return float(json.load(open(cache_path))['tau'])

    c = pd.read_csv(canon_path, index_col=0, parse_dates=True)
    K = REGIME_K
    pcols = [f'pred_p_regime_{k}' for k in range(K)]
    need = pcols + ['hard_label']
    val = c.loc[(c.index >= VAL_START) & (c.index <= VAL_END)].dropna(subset=need)
    tr = c.loc[c.index <= TRAIN_END].dropna(subset=need)
    assert len(val) > 50 and len(tr) > 200, "calibration: not enough labeled rows in train/val"

    rows = []
    for tau in FP_CALIBRATION_TAU_GRID:
        rows.append(dict(
            tau=float(tau),
            brier_val=brier_score_multiclass(temperature_scale(val[pcols].values, tau),
                                             val['hard_label'].values, K),
            brier_train=brier_score_multiclass(temperature_scale(tr[pcols].values, tau),
                                               tr['hard_label'].values, K)))
    best = min(rows, key=lambda r: r['brier_val'])
    out = dict(tau=best['tau'], grid=rows,
               target='contemporaneous filtered hard_label',
               selected_on=f'val {VAL_START.date()}..{VAL_END.date()} (Brier primary)')
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp = cache_path + '.tmp'
    json.dump(out, open(tmp, 'w'), indent=2)
    os.replace(tmp, cache_path)
    print(f"calibration: selected tau={best['tau']} (val Brier={best['brier_val']:.4f}) -> {cache_path}")
    return float(best['tau'])
