#!/usr/bin/env python
"""Reconstruct the price data that is intentionally NOT committed (Yahoo licensing +
dead-ticker survivorship; see REVISION_PLAN.md Phase 6 / Phase 1 disclosure).

Ships the universe definition instead of the data:
  - config/universe_tickers.csv         : the 112 kept tickers (the investable universe)
  - outputs/universe_exclusion_table.csv : the reconstructed DROPPED tail (delisted names) + reasons

This script downloads adjusted-close prices for the 112 tickers over the project window and writes
sp100_adjusted_close_2005_2025.xlsx + log_returns.parquet + availability_mask.parquet, matching what
the pipeline expects.

    python scripts/acquire_data.py            # 2005-01-01 .. 2025-11-28 (project window)

NOTE on survivorship: this reconstructs only the SURVIVING 112 names. The ~30 delisted names in
outputs/universe_exclusion_table.csv have no Yahoo data and remain absent -- this is the disclosed
upward bias, not a bug. Macro features (macro_features_*.csv) are provided separately / via FRED.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--end", default="2025-11-29")   # inclusive of 2025-11-28
    ap.add_argument("--tickers", default=os.path.join(ROOT, "config", "universe_tickers.csv"))
    args = ap.parse_args()
    try:
        import numpy as np
        import pandas as pd
        import yfinance as yf
    except ImportError as e:
        sys.exit(f"missing dependency ({e}); `pip install -r requirements.txt`.")

    tickers = pd.read_csv(args.tickers)["ticker"].tolist()
    print(f"downloading {len(tickers)} tickers {args.start}..{args.end} ...")
    # yfinance uses '-' tickers (e.g. BRK-B) as in config/universe_tickers.csv
    raw = yf.download(tickers, start=args.start, end=args.end, auto_adjust=True, progress=True)
    px = raw["Close"] if "Close" in raw else raw
    px = px.reindex(columns=tickers).sort_index()

    xlsx = os.path.join(ROOT, "sp100_adjusted_close_2005_2025.xlsx")
    px.to_excel(xlsx)
    print(f"  wrote {xlsx}  shape={px.shape}")

    logret = np.log(px / px.shift(1))
    logret.to_parquet(os.path.join(ROOT, "log_returns.parquet"))
    px.notna().astype("float32").to_parquet(os.path.join(ROOT, "availability_mask.parquet"))
    print("  wrote log_returns.parquet + availability_mask.parquet")
    missing = px.columns[px.notna().sum() == 0].tolist()
    if missing:
        print(f"  WARNING: no data returned for {len(missing)} tickers: {missing}")
    print("done.")


if __name__ == "__main__":
    main()
