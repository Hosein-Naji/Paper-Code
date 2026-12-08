#!/usr/bin/env python
"""Acquire the external ^OEX (S&P 100) benchmark for Phase 5 evaluation.

Yahoo price data is NOT committed (licensing + dead-ticker issues, see REVISION_PLAN.md Phase 6).
This script downloads the ^OEX adjusted-close series and writes outputs/benchmark_oex.csv
(date, adjclose). run_full_evaluation() picks it up automatically if present; if absent it falls
back to the own EW-112 benchmark only.

    python scripts/get_benchmark.py            # 2005-01-01 .. today
    python scripts/get_benchmark.py --start 2019-12-01 --end 2025-12-31
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "benchmark_oex.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ticker", default="^OEX")
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--end", default=None)
    args = ap.parse_args()
    try:
        import yfinance as yf
    except ImportError:
        sys.exit("yfinance not installed. `pip install yfinance` then re-run "
                 "(or supply outputs/benchmark_oex.csv manually: columns date, adjclose).")
    df = yf.download(args.ticker, start=args.start, end=args.end, auto_adjust=True, progress=False)
    if df is None or len(df) == 0:
        sys.exit(f"no data returned for {args.ticker}; check ticker / network.")
    close = df["Close"]
    if hasattr(close, "columns"):
        close = close.iloc[:, 0]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    close.rename("adjclose").to_csv(OUT)
    print(f"saved {len(close)} rows -> {OUT}  ({close.index.min().date()} .. {close.index.max().date()})")


if __name__ == "__main__":
    main()
