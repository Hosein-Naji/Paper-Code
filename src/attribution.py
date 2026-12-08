"""ENHANCEMENT_PLAN_R1w_Rev3.5 §IV A-13 -- P&L attribution ladder v2.

Extends the evaluator's ladder v1 (a 7-layer counterfactual log-wealth decomposition, full-window)
with the two explicit A-13 requirements plus the financing-above-1x implied cost:
  - stress / non-stress split of EVERY layer (per-day hard-regime==stress mask);
  - event-window slices (Q4-2018 grind, Feb-Mar 2020 COVID -- both fall in the val window);
  - implied cost: financing incurred ABOVE 1x gross (the leverage leg's implied financing; realized
    financing depends only on gross=Lt, so it is attributable to the leverage-timing leg L1).

Exactness: each layer is a difference of per-day log-wealth of nested return streams, and log-wealth
is additive across days, so a layer's contribution on any day-subset D is exactly the sum of that
layer's per-day log contributions over D. Hence full == stress + non-stress, byte-for-byte with v1's
full-window numbers. Ladder v1 is retained one cycle for continuity (DESIGN §IV).

The tc-per-leg turnover split (leverage-rebalance vs rotation turnover) is a documented pending
refinement: it needs the env to expose per-week drifted/EW/target weights, an additive change held
until the sweep completes (no mid-run env edit). tc here is the realized total (layer L3)."""
import numpy as np
import pandas as pd

LAYERS = ['L0_EWbook', 'L1_leverage_timing', 'L2_rotation', 'L3_txn_cost',
          'L4_financing', 'L5_forced_sale', 'residual_drift']


def _cl(x):
    return np.log1p(np.clip(np.asarray(x, float), -0.999999, None))


def attribution_ladder_v2(book_ref, Lt, risky, tc, fin, forced, returns, dates,
                          stress_mask, event_windows):
    """All inputs are day-aligned arrays of equal length (one deterministic seed path, already
    aligned to the eval reference grid). event_windows = {name: (lo, hi)} date strings/Timestamps.
    Returns {layer: {full, stress, nonstress, <event...>}} + counts + an _implied_costs block."""
    book_ref = np.asarray(book_ref, float); Lt = np.asarray(Lt, float)
    risky = np.asarray(risky, float); tc = np.asarray(tc, float)
    fin = np.asarray(fin, float); forced = np.asarray(forced, float)
    s0 = _cl(book_ref)
    s1 = _cl(Lt * book_ref)
    s2 = _cl(risky)
    s3 = _cl(risky - tc)
    s4 = _cl(risky - tc + fin)
    s5 = _cl(risky - tc + fin - forced)
    s6 = _cl(returns)
    per_day = {'L0_EWbook': s0, 'L1_leverage_timing': s1 - s0, 'L2_rotation': s2 - s1,
               'L3_txn_cost': s3 - s2, 'L4_financing': s4 - s3, 'L5_forced_sale': s5 - s4,
               'residual_drift': s6 - s5}
    dates = pd.DatetimeIndex(dates)
    stress = np.asarray(stress_mask, bool)
    masks = {'full': np.ones(len(dates), bool), 'stress': stress, 'nonstress': ~stress}
    for name, (lo, hi) in event_windows.items():
        masks[name] = np.asarray((dates >= pd.Timestamp(lo)) & (dates <= pd.Timestamp(hi)))
    out = {layer: {m: float(arr[msk].sum()) for m, msk in masks.items()} for layer, arr in per_day.items()}
    out['_counts'] = {m: int(msk.sum()) for m, msk in masks.items()}
    above1x = Lt > 1.0 + 1e-9
    out['_implied_costs'] = {
        'financing_above_1x': float(fin[above1x].sum()),          # leverage-leg implied financing cost
        'financing_stress': out['L4_financing']['stress'], 'financing_nonstress': out['L4_financing']['nonstress'],
        'txn_stress': out['L3_txn_cost']['stress'], 'txn_nonstress': out['L3_txn_cost']['nonstress'],
        'forced_stress': out['L5_forced_sale']['stress'], 'forced_nonstress': out['L5_forced_sale']['nonstress'],
        'note': 'financing depends only on gross=Lt -> attributed to the leverage-timing leg (L1); '
                'tc-per-leg turnover split pending additive env weight logging (post-sweep)'}
    return out


def average_ladders_v2(ladders):
    """Mean over seeds of a list of attribution_ladder_v2 dicts (same masks). Averages the numeric
    layer/mask cells and the _implied_costs numbers; keeps _counts from the first (identical)."""
    if not ladders:
        return {}
    out = {}
    for layer in LAYERS:
        out[layer] = {m: float(np.mean([ld[layer][m] for ld in ladders])) for m in ladders[0][layer]}
    out['_counts'] = ladders[0]['_counts']
    ic_keys = [k for k, v in ladders[0]['_implied_costs'].items() if not isinstance(v, str)]
    out['_implied_costs'] = {k: float(np.mean([ld['_implied_costs'][k] for ld in ladders])) for k in ic_keys}
    out['_implied_costs']['note'] = ladders[0]['_implied_costs']['note']
    return out
