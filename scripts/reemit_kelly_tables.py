"""WORKORDER Rev 3.4 -- 2.6: re-emit the Kelly/rule leverage tables under L_max=2 and ASSERT the
VolTarget family + BC anchors are bit-identical vs L_max=3 (autopsy Item-4 prediction). Any diff is
a stop-and-report. Zero-RL, train/val only. Writes outputs/eval_v634/kelly_tables_Lmax2.json."""
import os, sys, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.rl.sleeve_panel import build_sleeve_panel
from src.rl.sleeve_rules import sleeve_calibration, smoothed_hard_probs
from src.baselines import (kelly_leverage, vol_target_leverage, soft_regime_kelly_leverage,
                           regime_voltarget_hard, regime_voltarget_soft)
from src.config import KELLY_FRACTION, LEVERAGE_MIN, SLEEVE_LEVERAGE_MAX, REGIME_K

OUT = 'outputs/eval_v634'; os.makedirs(OUT, exist_ok=True)
assert SLEEVE_LEVERAGE_MAX == 1.0, f'config sleeve_leverage_max must be 1.0 for Rev 3.6, got {SLEEVE_LEVERAGE_MAX}'
panel = build_sleeve_panel(engine_tag='slv1')
c = sleeve_calibration(panel)
ss, vt, mom, Lf = c['sigma_star'], c['vol_table'], c['kelly_moments'], c['L_fixed']

# per-state Kelly table at hi=3 (frozen record) and hi=2 (Rev 3.4)
ktab = {hi: {s: kelly_leverage(mom[s][0], mom[s][1], hi=hi) for s in range(REGIME_K)} for hi in (3.0, 2.0)}

# daily leverage series for each rule over train+val valid days, hi=2 vs hi=3
idx = np.r_[panel['train_idx'], panel['val_idx']]; idx = idx[idx >= panel['valid_start_idx']]
sfc, hfc, bvol = panel['slv1_soft_fc'], panel['slv1_hard_fc'], panel['book_vol21']
smooth = smoothed_hard_probs(panel)
rules = {
    'FixedKelly':            lambda i, hi: float(np.clip(Lf, LEVERAGE_MIN, hi)),
    'VolTarget':             lambda i, hi: vol_target_leverage(float(bvol[i]), ss, hi=hi),
    'HardRegimeVolTarget':   lambda i, hi: regime_voltarget_hard(int(hfc[i]), vt, ss, hi=hi),
    'SoftRegimeVolTarget':   lambda i, hi: regime_voltarget_soft(sfc[i], vt, ss, hi=hi),
    'SmoothedHardVolTarget': lambda i, hi: regime_voltarget_soft(smooth[i], vt, ss, hi=hi),
    'HardRegimeKelly':       lambda i, hi: kelly_leverage(mom[int(hfc[i])][0], mom[int(hfc[i])][1], hi=hi),
    'SoftRegimeKelly':       lambda i, hi: soft_regime_kelly_leverage(sfc[i], mom, hi=hi),
}
cmp = {}
for name, fn in rules.items():
    L3 = np.array([fn(i, 3.0) for i in idx]); L2 = np.array([fn(i, 2.0) for i in idx])
    d = np.abs(L2 - L3)
    cmp[name] = {'max_L_hi3': float(L3.max()), 'max_L_hi2': float(L2.max()),
                 'n_days_differ': int((d > 1e-12).sum()), 'bit_identical': bool((d <= 1e-12).all()),
                 'max_abs_diff': float(d.max())}

VT_FAMILY = ['VolTarget', 'HardRegimeVolTarget', 'SoftRegimeVolTarget', 'SmoothedHardVolTarget']
BC_ANCHORS = {'soft->SoftRegimeVolTarget': 'SoftRegimeVolTarget', 'hard->HardRegimeVolTarget': 'HardRegimeVolTarget',
              'none/macro_raw->VolTarget': 'VolTarget'}
report = {
    'sleeve_leverage_max_Rev34': SLEEVE_LEVERAGE_MAX, 'kelly_fraction': KELLY_FRACTION,
    'sigma_star': ss, 'L_fixed': Lf,
    'kelly_table_per_state': {'hi3': {str(s): ktab[3.0][s] for s in range(REGIME_K)},
                              'hi2': {str(s): ktab[2.0][s] for s in range(REGIME_K)}},
    'rule_leverage_cap_comparison': cmp,
    'vol_target_family_bit_identical': {r: cmp[r]['bit_identical'] for r in VT_FAMILY},
    'bc_anchors_bit_identical': {k: cmp[v]['bit_identical'] for k, v in BC_ANCHORS.items()},
}
json.dump(report, open(f'{OUT}/kelly_tables_Lmax2.json', 'w'), indent=2, default=float)

print('=== Kelly table per state (half-Kelly) ===')
for s in range(REGIME_K):
    print(f'  state {s}: hi=3 -> {ktab[3.0][s]:.3f}   hi=2 -> {ktab[2.0][s]:.3f}')
print(f'FixedKelly (const) = {Lf:.4f}  (< 2 -> unchanged)')
print('\n=== rule leverage: bit-identical under L_max 3 vs 2? (over train+val valid days) ===')
for name in rules:
    r = cmp[name]
    print(f'  {name:24} max_L@3={r["max_L_hi3"]:.3f} max_L@2={r["max_L_hi2"]:.3f} '
          f'differ_days={r["n_days_differ"]:4d} bit_identical={r["bit_identical"]}')
vt_ok = all(cmp[r]['bit_identical'] for r in VT_FAMILY)
anch_ok = all(cmp[v]['bit_identical'] for v in BC_ANCHORS.values())
print(f'\nVolTarget family bit-identical: {vt_ok}   BC anchors bit-identical: {anch_ok}')
if not (vt_ok and anch_ok):
    print('*** STOP-AND-REPORT: a VolTarget-family/BC-anchor rule changed under L_max=2 (Item-4 edge case) ***')
print(f'wrote {OUT}/kelly_tables_Lmax2.json')
