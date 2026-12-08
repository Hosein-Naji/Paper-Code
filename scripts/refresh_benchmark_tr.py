#!/usr/bin/env python
"""DESIGN_V6_SLV1 §3.2 -- construct an ^OEX TOTAL-RETURN benchmark (2026-07-12).

No S&P-100 TR index is available on Yahoo (^SP100TR / ^OEXTR return nothing). Per §3.2's documented
fallback, reconstruct ^OEX TR = ^OEX price return + a dividend-reinvestment increment, using the
S&P-500's TR-minus-PR spread as the dividend proxy (S&P 500 and S&P 100 are both mega-cap with
near-identical dividend yields, ~1.7-1.9%/yr):

    div_incr_t = log(^SP500TR_t / ^SP500TR_{t-1}) - log(^GSPC_t / ^GSPC_{t-1})   (SPX reinvested-div log-return)
    oex_tr_logret_t = log(^OEX_t / ^OEX_{t-1}) + div_incr_t
    ^OEX-TR level    = ^OEX_0 * cumprod(exp(oex_tr_logret))                       (anchored at the ^OEX start level)

Writes outputs/benchmark_oex_tr.csv (date, adjclose_tr). The existing PR file outputs/benchmark_oex.csv
is left untouched; E1 will carry both, labeled TR / PR (§3.2)."""
import os, sys, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
OUT = os.path.join(ROOT, 'outputs', 'benchmark_oex_tr.csv')


def yf_close(ticker, start='2004-06-01', end=None):
    import yfinance as yf
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df is None or len(df) == 0:
        sys.exit(f'no data for {ticker}')
    c = df['Close']
    if hasattr(c, 'columns'):
        c = c.iloc[:, 0]
    return pd.Series(c.values, index=pd.to_datetime(c.index), name=ticker).dropna()


def main():
    grid = pd.read_parquet('log_returns.parquet').index
    print('pulling ^OEX (PR), ^GSPC (SPX PR), ^SP500TR (SPX TR) ...')
    oex = yf_close('^OEX'); gspc = yf_close('^GSPC'); sptr = yf_close('^SP500TR')

    # align on common trading days
    df = pd.concat([oex.rename('oex'), gspc.rename('gspc'), sptr.rename('sptr')], axis=1).dropna()
    r_oex = np.log(df['oex'] / df['oex'].shift(1))
    r_gspc = np.log(df['gspc'] / df['gspc'].shift(1))
    r_sptr = np.log(df['sptr'] / df['sptr'].shift(1))
    div_incr = (r_sptr - r_gspc).clip(lower=0.0)          # reinvested-div increment (>=0 by construction)
    oex_tr_logret = (r_oex + div_incr).fillna(0.0)
    oex_tr_level = df['oex'].iloc[0] * np.exp(oex_tr_logret.cumsum())
    oex_tr_level.name = 'adjclose_tr'

    # align to the project trading grid
    out = oex_tr_level.reindex(oex_tr_level.index.union(grid)).sort_index().ffill().reindex(grid)
    out = out.dropna()
    tmp = OUT + '.tmp'; out.rename('adjclose_tr').to_csv(tmp, header=True); os.replace(tmp, OUT)

    # ---- verification ----
    pr = pd.read_csv('outputs/benchmark_oex.csv', index_col=0, parse_dates=True)['adjclose']
    print(f'\nwrote {OUT}  {out.index.min().date()}..{out.index.max().date()}  ({len(out)} rows)')
    print(f'annualized dividend increment (mean): {div_incr.mean()*252:.3%}/yr '
          f'(expected ~1.7-1.9% S&P-100 yield)')
    for lbl, s0, s1 in [('TEST 2021-01-01..2026-06-30', '2021-01-01', '2026-06-30'),
                        ('FULL 2005..2026', '2005-01-01', '2026-06-30')]:
        pr_w = pr.loc[s0:s1]; tr_w = out.loc[s0:s1]
        yrs = (pd.Timestamp(s1) - pd.Timestamp(s0)).days / 365.25
        pr_cagr = (pr_w.iloc[-1] / pr_w.iloc[0]) ** (1 / yrs) - 1
        tr_cagr = (tr_w.iloc[-1] / tr_w.iloc[0]) ** (1 / yrs) - 1
        print(f'  [{lbl}] ^OEX PR CAGR {pr_cagr:+.2%}  vs  ^OEX TR CAGR {tr_cagr:+.2%}  '
              f'(TR-PR = {(tr_cagr-pr_cagr)*100:+.2f} pp/yr)')


if __name__ == '__main__':
    main()
