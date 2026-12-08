#!/usr/bin/env python
"""Re-pull the daily macro block from FRED with REAL series (operator-approved 2026-07-08).

Fixes the degenerate stored `credit_spread` (flat 4.15 for 2005-2022) and refreshes the
discontinued ted_rate / financial_stress with live successors. Writes a NEW file
`macro_features_daily_fred.csv` (the pipeline's `macro_features_daily.csv` is NOT overwritten --
no-overwrite discipline; block_F/leak-probes still read the old file until the operator switches).

Series (FRED public CSV endpoint, no API key):
  vix              = VIXCLS        (CBOE VIX close, 1990+)
  credit_spread    = BAA10Y        (Moody's Baa corporate - 10y Treasury, daily 1986+; fully public)
                     NOTE: the intended ICE BofA HY OAS (BAMLH0A0HYM2) is licensing-restricted on the
                     keyless endpoint -- it only serves ~3 recent years (2023+). BAA10Y is the standard
                     fully-public daily credit spread with correct crisis dynamics (5.92 @2008-11,
                     4.31 @COVID, 2.35 @Q4-2018). For actual HY OAS full history, use a free FRED API key.
  yield_curve      = T10Y2Y        (10y-2y Treasury, 1976+)
  ted_rate         = TEDRATE       (TED spread, 1986 - 2022-01 discontinuation; real over train/val)
  financial_stress = STLFSI4       (St. Louis Fed Financial Stress Index, weekly ~1993+; live)
  vix_change       = daily log-change of VIXCLS (derived)

Weekly STLFSI is forward-filled onto the daily trading grid (standard treatment). ted_rate is left
NaN after its 2022 discontinuation (NOT ffilled -- that would fabricate a constant)."""
import os, io, sys
import numpy as np
import pandas as pd
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
OUT = os.path.join(ROOT, 'macro_features_daily_fred.csv')


def fred(series_id):
    """Download a full FRED series via the public fredgraph CSV endpoint -> clean pd.Series."""
    url = f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}'
    with urllib.request.urlopen(url, timeout=60) as r:
        raw = r.read().decode('utf-8')
    df = pd.read_csv(io.StringIO(raw))
    date_col = df.columns[0]                     # 'observation_date' or 'DATE'
    val_col = [c for c in df.columns if c != date_col][0]
    s = pd.Series(pd.to_numeric(df[val_col], errors='coerce').values,
                  index=pd.to_datetime(df[date_col]), name=series_id).dropna()
    return s


def main():
    # trading grid from the return panel (2005-01-03 .. 2026-06-30)
    grid = pd.read_parquet('log_returns.parquet').index

    print('pulling FRED series ...')
    vix = fred('VIXCLS')
    hy = fred('BAA10Y')   # credit_spread (public full-history substitute for the ICE HY OAS; see header)
    t10y2y = fred('T10Y2Y')
    ted = fred('TEDRATE')
    # financial-stress successor: STLFSI4 (live) -> STLFSI2 -> STLFSI fallbacks
    stress = None
    for sid in ('STLFSI4', 'STLFSI2', 'STLFSI'):
        try:
            s = fred(sid)
            if len(s) > 500:
                stress = s; stress_id = sid; break
        except Exception as e:
            print(f'  {sid} failed: {e}')
    assert stress is not None, 'no financial-stress series available'
    print(f'  financial_stress <- {stress_id} ({stress.index.min().date()}..{stress.index.max().date()}, '
          f'{len(stress)} obs, native freq weekly)')

    def onto_grid(s, ffill=True):
        out = s.reindex(s.index.union(grid)).sort_index()
        if ffill:
            out = out.ffill()
        return out.reindex(grid)

    vix_g = onto_grid(vix)
    m = pd.DataFrame(index=grid)
    m.index.name = 'date'
    m['vix'] = vix_g
    m['vix_change'] = np.log(vix_g / vix_g.shift(1))
    m['credit_spread'] = onto_grid(hy)
    m['yield_curve'] = onto_grid(t10y2y)
    # TED: discontinued 2022-01; do NOT ffill past its true last obs (would fabricate a constant)
    ted_last = ted.index.max()
    ted_g = onto_grid(ted)
    ted_g.loc[ted_g.index > ted_last] = np.nan
    m['ted_rate'] = ted_g
    m['financial_stress'] = onto_grid(stress)   # weekly -> ffill is the standard daily treatment

    tmp = OUT + '.tmp'; m.to_csv(tmp); os.replace(tmp, OUT)

    # ---- verification (compact) ----
    print(f'\nwrote {OUT}  shape {m.shape}  {m.index.min().date()}..{m.index.max().date()}')
    print('\nper-column coverage (real from / last / n / gaps within span):')
    for c in m.columns:
        s = m[c]; fv, lv = s.first_valid_index(), s.last_valid_index()
        gaps = s.loc[fv:lv].isna().sum()
        print(f'  {c:18s} first={fv.date()} last={lv.date()} n={s.notna().sum():5d} gaps={gaps}')
    print('\nCRISIS SANITY (credit_spread must now SPIKE, not read 4.15):')
    for d in ['2008-11-20', '2020-03-23', '2018-12-24']:
        row = m.reindex([pd.Timestamp(d)]).iloc[0]
        print(f'  {d}: vix={row.vix:.1f} credit_spread={row.credit_spread:.2f} '
              f'yield_curve={row.yield_curve:+.2f} financial_stress={row.financial_stress:+.2f}')
    print('\ntrain/val span check (bake-off needs all real <= 2020-12-31):')
    tv = m.loc[:'2020-12-31']
    for c in ['vix', 'credit_spread', 'yield_curve', 'ted_rate', 'financial_stress']:
        print(f'  {c:18s} <=2020: n_missing={tv[c].isna().sum()}  std={tv[c].std():.4f}')


if __name__ == '__main__':
    main()
