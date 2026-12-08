#!/usr/bin/env python
"""Fit the isolated four-cell experiment's single shared C0 behavior clone."""
import argparse
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # import before numpy/pandas modules on Windows

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)

from src.rl.four_cell_bc import train_shared_c0_clone
from src.rl.four_cell_config import FREEZE
from src.rl.four_cell_panel import build_four_cell_panel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="25-epoch pipeline smoke, not a final freeze clone")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    path = args.out or FREEZE["artifacts"]["bc_path"]
    t0 = time.perf_counter()
    panel = build_four_cell_panel(FREEZE["artifacts"]["regime_engine"])
    out, metric = train_shared_c0_clone(panel, path, smoke=args.smoke)
    try:
        import psutil
        mi = psutil.Process().memory_info()
        peak_mb = float(getattr(mi, "peak_wset", mi.rss)) / (1024 ** 2)
    except Exception:
        peak_mb = float("nan")
    print(f"four-cell shared BC saved: {out}")
    print(f"runtime_seconds={time.perf_counter()-t0:.3f}")
    print(f"process_peak_memory_mb={peak_mb:.3f}")
    print(metric)


if __name__ == "__main__":
    main()
