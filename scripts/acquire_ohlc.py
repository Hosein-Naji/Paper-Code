#!/usr/bin/env python
"""Acquire per-constituent + index OHLC for the Rev 3.5 range-vol feature screens
(ENHANCEMENT_PLAN_R1w_Rev3.5 §III.4 F1/F2/F6b; DESIGN_V6_SLV1). This is the range-vol counterpart
to acquire_data.py, which keeps only adjusted CLOSE. Yang-Zhang / range estimators need O/H/L/C.

SAFETY (CLAUDE.md Tier 1/3): writes ONLY new files; NEVER touches the frozen log_returns.parquet /
availability_mask.parquet that the live sweep is reading. Atomic temp->rename on every write.

Outputs:
  ohlc_open.parquet ohlc_high.parquet ohlc_low.parquet ohlc_close.parquet   (repo root)
      -- each (T x 112), REINDEXED to the log_returns.parquet grid + sorted-ticker columns so the
         existing availability_mask.parquet lines up 1:1 (F1 availability / F2 bad-print screens).
  outputs/benchmark_oex_ohlc.csv  outputs/benchmark_spy_ohlc.csv
      -- index OHLC (open/high/low/close) for the F6b v1 index-level Yang-Zhang variant.

auto_adjust=True (identical to acquire_data.py): a split adjusts all four fields by the same factor,
so the intraday ratios H/L and C/O that Yang-Zhang uses are split-invariant. Dividend adjustment
rescales history multiplicatively, which perturbs the OVERNIGHT O_t/C_{t-1} term slightly -- disclosed
as a limitation for the index-YZ overnight component (F2/F6b document it; the H/L range term is clean).

    python scripts/acquire_ohlc.py                 # 2005-01-01 .. 2026-06-30 (matches log_returns)
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _atomic_parquet(df, path):
    tmp = path + ".tmp"
    df.to_parquet(tmp)
    os.replace(tmp, path)


def _atomic_csv(df, path):
    tmp = path + ".tmp"
    df.to_csv(tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--end", default="2026-07-01")   # exclusive; inclusive of 2026-06-30
    ap.add_argument("--tickers", default=os.path.join(ROOT, "config", "universe_tickers.csv"))
    ap.add_argument("--indices", nargs="+", default=["^OEX", "SPY"])
    args = ap.parse_args()
    try:
        import pandas as pd
        import yfinance as yf
    except ImportError as e:
        sys.exit(f"missing dependency ({e}); `pip install -r requirements.txt`.")

    # --- alignment target: the FROZEN log_returns grid + column order (READ ONLY) ---
    lr = pd.read_parquet(os.path.join(ROOT, "log_returns.parquet"))
    grid = lr.index
    cols = sorted(lr.columns)
    tickers = pd.read_csv(args.tickers)["ticker"].tolist()
    assert sorted(tickers) == cols, "universe_tickers.csv does not match log_returns columns"

    print(f"downloading OHLC for {len(tickers)} constituents {args.start}..{args.end} ...")
    raw = yf.download(tickers, start=args.start, end=args.end, auto_adjust=True,
                      progress=True, group_by="column")
    lvl0 = set(raw.columns.get_level_values(0)) if hasattr(raw.columns, "levels") else set(raw.columns)
    assert {"Open", "High", "Low", "Close"} <= lvl0, f"unexpected yfinance columns: {lvl0}"

    for field, fname in [("Open", "ohlc_open"), ("High", "ohlc_high"),
                         ("Low", "ohlc_low"), ("Close", "ohlc_close")]:
        f = raw[field].reindex(index=grid, columns=cols).sort_index()
        _atomic_parquet(f, os.path.join(ROOT, f"{fname}.parquet"))
        cover = float(f.notna().mean().mean())
        print(f"  wrote {fname}.parquet  shape={f.shape}  coverage={cover:.3f}")

    # --- index OHLC (F6b v1 range-vol): one CSV per index (open/high/low/close) ---
    os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
    for idx in args.indices:
        d = yf.download(idx, start=args.start, end=args.end, auto_adjust=True, progress=False)
        if d.empty:
            print(f"  WARNING: no data returned for {idx}")
            continue
        if hasattr(d.columns, "levels"):
            d.columns = d.columns.get_level_values(0)
        out = d[["Open", "High", "Low", "Close"]].rename(columns=str.lower).reindex(grid)
        name = idx.lstrip("^").lower()
        _atomic_csv(out, os.path.join(ROOT, "outputs", f"benchmark_{name}_ohlc.csv"))
        print(f"  wrote outputs/benchmark_{name}_ohlc.csv  shape={out.shape}  "
              f"coverage={float(out.notna().all(axis=1).mean()):.3f}")

    # --- informational bad-print tripwire (the real accounting is the F2 screen) ---
    hi = pd.read_parquet(os.path.join(ROOT, "ohlc_high.parquet"))
    lo = pd.read_parquet(os.path.join(ROOT, "ohlc_low.parquet"))
    op = pd.read_parquet(os.path.join(ROOT, "ohlc_open.parquet"))
    cl = pd.read_parquet(os.path.join(ROOT, "ohlc_close.parquet"))
    both = hi.notna() & lo.notna()
    hl = int(((hi < lo) & both).sum().sum())
    h_oc = int(((hi < op) & hi.notna() & op.notna()).sum().sum()
               + ((hi < cl) & hi.notna() & cl.notna()).sum().sum())
    l_oc = int(((lo > op) & lo.notna() & op.notna()).sum().sum()
               + ((lo > cl) & lo.notna() & cl.notna()).sum().sum())
    print(f"sanity (F2 quantifies/treats): High<Low={hl}; High<max(O,C)={h_oc}; Low>min(O,C)={l_oc}")
    print("done.")


if __name__ == "__main__":
    main()
