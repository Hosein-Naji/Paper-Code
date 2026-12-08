#!/usr/bin/env python
"""ENHANCEMENT_PLAN_R1w_Rev3.5 §III.4 -- momentum-block feature screens (zero-RL, TRAIN-ONLY).
F3 (truncation-invariance leakage) is certified in scripts/run_tests.py; this script runs the
non-RL screens whose bars are frozen in the plan:

  F4 redundancy   -- |Pearson corr| of each candidate vs the EXISTING base momentum feature on
                     TRAIN; frozen rule |corr| > 0.9 => DROP. (sleeve_mom63[k] vs sleeve_mom21[k];
                     book_12_1 vs book_mom21 and book_mom63.)
  F5 dim census   -- obs-dim deltas per arm; obs change => all-six BC re-gen.
  F6a usefulness  -- weekly CROSS-SLEEVE rank-IC (sleeve_mom63 at the week's decision day -> that
                     week's per-sleeve return ranks), Newey-West t; SHIP iff mean IC > 0 AND NW t > 2.

Writes outputs/screens_rev35/momentum_{screens.json, f4_redundancy.csv}. NO test-window data is used
(TRAIN <= 2017-12-31 only). Range-vol screens (F1/F2/F6b) are a separate script (need OHLC).

    python scripts/screen_rev35_momentum.py
"""
import os
import sys
import json

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from src.config import TRAIN_START, TRAIN_END                       # noqa: E402
from src.rl.panel import compute_per_asset_rolling_features          # noqa: E402
from src.rl.rev35_features import sleeve_mom63, book_12_1_momentum, _sleeve_aggregate  # noqa: E402
from src.rl.sleeve_panel import load_sleeve_members, SLEEVE_NAMES    # noqa: E402
from src.stats import newey_west_tstat                               # noqa: E402


def _corr(a, b, mask):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = mask & np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return float('nan')
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main():
    out_dir = os.path.join('outputs', 'screens_rev35'); os.makedirs(out_dir, exist_ok=True)
    dr = pd.read_parquet('log_returns.parquet'); dr = dr[sorted(dr.columns)]
    avail = (pd.read_parquet('availability_mask.parquet')
             .reindex(index=dr.index, columns=dr.columns).astype(float))
    dr_filled = dr.fillna(0.0); grid = dr.index; avv = avail.values
    members = load_sleeve_members(list(dr.columns))
    tr = np.asarray((grid >= TRAIN_START) & (grid <= TRAIN_END))
    print(f"train days: {int(tr.sum())} ({grid[tr][0].date()}..{grid[tr][-1].date()})")

    # --- candidate features (lagged) ---
    cand_sm63 = sleeve_mom63(dr_filled, avail, members)
    cand_b121 = book_12_1_momentum(dr_filled, avail)

    # --- existing base momentum features (recomputed IDENTICALLY to build_sleeve_panel; lagged) ---
    mom21, _, _, _ = compute_per_asset_rolling_features(dr_filled)
    base_sm21 = _sleeve_aggregate(mom21.shift(1).values, avv, members)
    simple = np.expm1(dr_filled)
    book_ret = (simple * avail).sum(1) / avail.sum(1).clip(lower=1.0)
    book_log = np.log1p(book_ret)
    base_bm21 = book_log.rolling(21, min_periods=21).sum().shift(1).to_numpy()
    base_bm63 = book_log.rolling(63, min_periods=63).sum().shift(1).to_numpy()

    # ================= F4 redundancy (train) =================
    f4_sm = {SLEEVE_NAMES[k]: _corr(cand_sm63[:, k], base_sm21[:, k], tr) for k in range(6)}
    f4_bk = {'book_mom21': _corr(cand_b121, base_bm21, tr), 'book_mom63': _corr(cand_b121, base_bm63, tr)}
    max_sm = float(np.nanmax(np.abs(list(f4_sm.values()))))
    max_bk = float(np.nanmax(np.abs(list(f4_bk.values()))))
    F4 = {'rule': '|corr| > 0.9 on train => drop the candidate',
          'sleeve_mom63_vs_sleeve_mom21': f4_sm, 'max_abs_sleeve': max_sm,
          'book_12_1_vs_base': f4_bk, 'max_abs_book': max_bk,
          'DROP_sleeve_mom63': bool(max_sm > 0.9), 'DROP_book_12_1': bool(max_bk > 0.9)}
    pd.DataFrame({'sleeve_mom63_vs_sleeve_mom21': f4_sm}).to_csv(os.path.join(out_dir, 'momentum_f4_redundancy.csv'))

    # ================= F6a usefulness: weekly cross-sleeve rank-IC (train) =================
    sret = np.zeros((len(grid), 6))                       # per-sleeve daily availability-EW simple return
    sv = simple.values
    for k, mem in enumerate(members):
        w = avv[:, mem]; wsum = w.sum(1); wsum[wsum == 0] = 1.0
        sret[:, k] = (np.nan_to_num(sv[:, mem]) * w).sum(1) / wsum
    dts = pd.DatetimeIndex(grid)
    wk = dts.isocalendar().year.values * 100 + dts.isocalendar().week.values
    weeks = []
    s = 0
    for i in range(1, len(grid)):
        if wk[i] != wk[s]:
            weeks.append(np.arange(s, i)); s = i
    weeks.append(np.arange(s, len(grid)))
    ics = []
    for wdays in weeks:
        d0 = wdays[0]
        if not tr[d0]:
            continue
        feat = cand_sm63[d0]                              # feature known at the week's decision day
        wret = np.prod(1.0 + sret[wdays], axis=0) - 1.0   # that week's per-sleeve return (6-vector)
        if np.all(np.isfinite(feat)) and np.std(feat) > 0 and np.std(wret) > 0:
            ic = sps.spearmanr(feat, wret).correlation
            if np.isfinite(ic):
                ics.append(ic)
    ics = np.array(ics)
    nw = newey_west_tstat(ics)
    F6a = {'metric': 'weekly cross-sleeve Spearman rank-IC (sleeve_mom63 -> same-week sleeve returns)',
           'rule': 'ship iff mean IC > 0 AND Newey-West t > 2 (train-only)',
           'n_weeks': int(len(ics)), 'mean_ic': float(ics.mean()), 'median_ic': float(np.median(ics)),
           'nw_tstat': float(nw['tstat']), 'nw_lags': int(nw['lags']),
           'SHIP_sleeve_mom63': bool(ics.mean() > 0 and nw['tstat'] > 2)}

    # ================= F5 dim census =================
    F5 = {'base_obs_dim': 28,
          'momentum_block_dims': {'sleeve_mom63': 6, 'book_12_1': 1},
          'momentum_block_total': 7,
          'range_vol_dim_pending_F6b': 1,
          'per_arm_obs_after_momentum_block': {'none': 28 + 7, 'macro_raw': 32 + 7,
                                               'hard': 39 + 7, 'soft': 40 + 7},
          'note': 'obs change => all-six BC re-gen (F5); +1 range-vol dim decided by F6b (OHLC screen)'}

    report = {'screen': 'Rev3.5 momentum block (F3 tested in run_tests)', 'window': 'train-only',
              'F4_redundancy': F4, 'F5_census': F5, 'F6a_usefulness': F6a}
    with open(os.path.join(out_dir, 'momentum_screens.json'), 'w') as f:
        json.dump(report, f, indent=2, default=float)

    print("\n=== F4 REDUNDANCY (|corr| vs base on train; >0.9 => drop) ===")
    print("  sleeve_mom63 vs sleeve_mom21:", {k: round(v, 3) for k, v in f4_sm.items()}, "max", round(max_sm, 3))
    print("  book_12_1 vs base          :", {k: round(v, 3) for k, v in f4_bk.items()}, "max", round(max_bk, 3))
    print(f"  DROP sleeve_mom63={F4['DROP_sleeve_mom63']}  DROP book_12_1={F4['DROP_book_12_1']}")
    print("\n=== F6a USEFULNESS (weekly cross-sleeve rank-IC, train) ===")
    print(f"  n_weeks={F6a['n_weeks']} mean_IC={F6a['mean_ic']:+.4f} NW_t={F6a['nw_tstat']:+.2f} "
          f"(lags {F6a['nw_lags']}) -> SHIP={F6a['SHIP_sleeve_mom63']}")
    print("\n=== F5 CENSUS ===")
    print(f"  momentum block = 7 dims; per-arm obs {F5['per_arm_obs_after_momentum_block']}")
    print(f"\nsaved -> {out_dir}/momentum_screens.json")


if __name__ == '__main__':
    main()
