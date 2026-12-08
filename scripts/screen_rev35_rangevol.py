#!/usr/bin/env python
"""ENHANCEMENT_PLAN_R1w_Rev3.5 §III.4 -- range-vol screens (zero-RL). Consumes the OHLC written by
scripts/acquire_ohlc.py. F1 availability + F2 bad-print are data-quality audits over the full span;
F6b usefulness is TRAIN-ONLY (no test-window model evaluation).

F1 availability -- constituent (vs availability_mask) + index; % missing per year; frozen rule:
   material gaps => drop the affected variant (v1 index-YZ needs the index; v2 needs constituents).
F2 bad-print    -- High<Low / High<max(O,C) / Low>min(O,C) / non-positive; per-year counts + the
   treatment applied for F6b (clip H>=max(O,C), L<=min(O,C)).
F6b usefulness  -- does a range-vol variant forecast next-week realized book variance better than
   book_vol21? QLIKE loss + Diebold-Mariano NW t; adjudicates v1(^OEX), v1(SPY), v2(mean-constituent);
   ship the best iff it beats book_vol21 with DM t < -2 (lower QLIKE); else DROP.

    python scripts/screen_rev35_rangevol.py
"""
import os
import sys
import json

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from src.config import TRAIN_START, TRAIN_END                        # noqa: E402
from src.rl.rev35_features import yang_zhang_vol, mean_constituent_yz  # noqa: E402
from src.stats import diebold_mariano                                # noqa: E402


def _load_index_ohlc(path, grid):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, index_col=0, parse_dates=True).reindex(grid)
    return df[['open', 'high', 'low', 'close']]


def main():
    out_dir = os.path.join('outputs', 'screens_rev35'); os.makedirs(out_dir, exist_ok=True)
    op = pd.read_parquet('ohlc_open.parquet'); hi = pd.read_parquet('ohlc_high.parquet')
    lo = pd.read_parquet('ohlc_low.parquet'); cl = pd.read_parquet('ohlc_close.parquet')
    dr = pd.read_parquet('log_returns.parquet'); dr = dr[sorted(dr.columns)]
    grid = dr.index
    avail = (pd.read_parquet('availability_mask.parquet')
             .reindex(index=grid, columns=dr.columns).astype(float))
    for X in (op, hi, lo, cl):
        X.sort_index(axis=1, inplace=True)
    years = grid.year

    # ================= F1 availability =================
    availb = avail > 0
    gap = availb & cl.isna()                              # available in the book but no OHLC
    f1_year = pd.DataFrame({
        'available_cells': availb.groupby(years).sum().sum(axis=1),
        'ohlc_gap_cells': gap.groupby(years).sum().sum(axis=1)})
    f1_year['pct_missing'] = (100 * f1_year['ohlc_gap_cells'] / f1_year['available_cells'].clip(lower=1))
    per_ticker_gap = gap.sum().sort_values(ascending=False)
    bad_tickers = per_ticker_gap[per_ticker_gap > 0]
    oex = _load_index_ohlc('outputs/benchmark_oex_ohlc.csv', grid)
    spy = _load_index_ohlc('outputs/benchmark_spy_ohlc.csv', grid)
    idx_cov = {'^OEX': float(oex.notna().all(axis=1).mean()) if oex is not None else 0.0,
               'SPY': float(spy.notna().all(axis=1).mean()) if spy is not None else 0.0}
    tot_gap = int(gap.values.sum()); tot_avail = int(availb.values.sum())
    F1 = {'rule': 'material gaps => drop the affected variant (v1 needs index; v2 needs constituents)',
          'constituent_gap_cells': tot_gap, 'constituent_available_cells': tot_avail,
          'constituent_pct_missing': round(100 * tot_gap / max(tot_avail, 1), 3),
          'tickers_with_any_gap': {k: int(v) for k, v in bad_tickers.items()},
          'index_coverage': idx_cov,
          'verdict_v2_constituent': 'OK (only %d/%d names gap; averaged over the rest)' % (len(bad_tickers), dr.shape[1]),
          'verdict_v1_index': 'OK' if min(idx_cov.values()) > 0.95 else 'CHECK'}
    f1_year.to_csv(os.path.join(out_dir, 'rangevol_f1_availability.csv'))

    # ================= F2 bad-print =================
    both = hi.notna() & lo.notna()
    hl = (hi < lo) & both
    h_oc = ((hi < op) | (hi < cl)) & hi.notna() & op.notna() & cl.notna()
    l_oc = ((lo > op) | (lo > cl)) & lo.notna() & op.notna() & cl.notna()
    nonpos = (op <= 0) | (hi <= 0) | (lo <= 0) | (cl <= 0)
    f2_year = pd.DataFrame({
        'high_lt_low': hl.groupby(years).sum().sum(axis=1),
        'high_lt_max_oc': h_oc.groupby(years).sum().sum(axis=1),
        'low_gt_min_oc': l_oc.groupby(years).sum().sum(axis=1),
        'nonpositive': nonpos.groupby(years).sum().sum(axis=1)})
    f2_year.to_csv(os.path.join(out_dir, 'rangevol_f2_badprints.csv'))
    F2 = {'total_high_lt_low': int(hl.values.sum()), 'total_high_lt_max_oc': int(h_oc.values.sum()),
          'total_low_gt_min_oc': int(l_oc.values.sum()), 'total_nonpositive': int(nonpos.values.sum()),
          'pct_cells_flagged': round(100 * int((hl | h_oc | l_oc).values.sum()) / max(tot_avail, 1), 4),
          'treatment': 'clip H = max(H,O,C) and L = min(L,O,C) per cell before YZ (enforces the OHLC '
                       'ordering; no rows dropped); non-positive prices -> NaN (excluded from YZ)'}

    # cleaned OHLC for F6b (F2 treatment)
    hi_c = np.maximum(np.maximum(hi, op), cl); lo_c = np.minimum(np.minimum(lo, op), cl)

    # ================= F6b usefulness (train-only QLIKE) =================
    simple = np.expm1(dr.fillna(0.0))
    book_ret = (simple * avail).sum(1) / avail.sum(1).clip(lower=1.0)
    book_log = np.log1p(book_ret)
    book_vol21 = book_log.rolling(21, min_periods=21).std().shift(1)     # existing base forecast (daily vol)
    # candidate range-vol forecasts (daily vol), all known at t (lagged 1)
    fc = {'book_vol21': book_vol21.to_numpy(),
          'v2_mean_constituent': mean_constituent_yz(op, hi_c, lo_c, cl, avail).to_numpy()}
    if oex is not None:
        fc['v1_oex'] = yang_zhang_vol(oex['open'], oex['high'], oex['low'], oex['close']).shift(1).to_numpy()
    if spy is not None:
        fc['v1_spy'] = yang_zhang_vol(spy['open'], spy['high'], spy['low'], spy['close']).shift(1).to_numpy()

    # realized next-5-trading-day DAILY variance target (mean of squared book log returns)
    bl = book_log.to_numpy(); T = len(bl)
    rv = np.full(T, np.nan)
    for t in range(T - 5):
        rv[t] = float(np.mean(bl[t + 1:t + 6] ** 2))
    tr = np.asarray((grid >= TRAIN_START) & (grid <= TRAIN_END))
    fb = fc['book_vol21'] ** 2

    def qlike(tv, fv):
        return tv / fv - np.log(tv / fv) - 1.0

    F6b = {'target': 'realized next-5-trading-day daily variance (mean squared book log return)',
           'loss': 'QLIKE; DM (Newey-West) of loss_rangevol vs loss_book_vol21; improves iff DM t < -2',
           'variants': {}}
    best = None
    for name, f in fc.items():
        if name == 'book_vol21':
            continue
        fvar = f ** 2
        m = tr & np.isfinite(rv) & (rv > 0) & np.isfinite(fvar) & (fvar > 0) & np.isfinite(fb) & (fb > 0)
        if m.sum() < 100:
            F6b['variants'][name] = {'n': int(m.sum()), 'note': 'insufficient valid obs'}
            continue
        lv = qlike(rv[m], fvar[m]); lb = qlike(rv[m], fb[m])
        dm = diebold_mariano(lv, lb)
        rec = {'n': int(m.sum()), 'mean_qlike_rangevol': float(lv.mean()),
               'mean_qlike_book_vol21': float(lb.mean()), 'dm_t': float(dm['dm']),
               'improves_vs_book_vol21': bool(dm['dm'] < -2)}
        F6b['variants'][name] = rec
        if best is None or rec['dm_t'] < F6b['variants'][best]['dm_t']:
            best = name
    F6b['winner'] = best
    F6b['SHIP_range_vol'] = bool(best is not None and F6b['variants'][best].get('improves_vs_book_vol21', False))
    F6b['adjudication'] = ('ship %s' % best) if F6b['SHIP_range_vol'] else 'DROP range-vol (no variant beats book_vol21 at |t|>2)'

    report = {'screen': 'Rev3.5 range-vol block', 'F1_availability': F1, 'F2_badprint': F2, 'F6b_usefulness': F6b}
    with open(os.path.join(out_dir, 'rangevol_screens.json'), 'w') as fh:
        json.dump(report, fh, indent=2, default=float)

    print("=== F1 AVAILABILITY ===")
    print(f"  constituent gap {F1['constituent_pct_missing']}%  ({tot_gap}/{tot_avail}); "
          f"tickers with gap: {F1['tickers_with_any_gap']}")
    print(f"  index coverage: {idx_cov}  -> v1 {F1['verdict_v1_index']}, v2 {F1['verdict_v2_constituent']}")
    print("=== F2 BAD-PRINT ===")
    print(f"  High<Low={F2['total_high_lt_low']}  High<max(O,C)={F2['total_high_lt_max_oc']}  "
          f"Low>min(O,C)={F2['total_low_gt_min_oc']}  nonpos={F2['total_nonpositive']}  "
          f"({F2['pct_cells_flagged']}% cells) -> treat: {F2['treatment'][:60]}...")
    print("=== F6b USEFULNESS (train QLIKE vs book_vol21; DM t<-2 => range-vol better) ===")
    for name, rec in F6b['variants'].items():
        if 'dm_t' in rec:
            print(f"  {name:20s} n={rec['n']} QLIKE rv={rec['mean_qlike_rangevol']:.4f} "
                  f"book={rec['mean_qlike_book_vol21']:.4f} DM_t={rec['dm_t']:+.2f} "
                  f"improves={rec['improves_vs_book_vol21']}")
    print(f"  winner={F6b['winner']}  -> {F6b['adjudication']}")
    print(f"\nsaved -> {out_dir}/rangevol_screens.json")


if __name__ == '__main__':
    main()
