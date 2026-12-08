#!/usr/bin/env python
"""Delete partial (non-DONE) sweep runs so they restart fresh under the current checkpoint format.
Completed runs (those with a DONE marker) are kept. Run with all training terminals STOPPED.

    python scripts/clean_partial_runs.py
"""
import glob
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SWEEP = os.path.join(ROOT, "outputs", "sweep")

kept, removed, locked = [], [], []
for d in sorted(glob.glob(os.path.join(SWEEP, "*_seed*"))):
    name = os.path.basename(d)
    if os.path.exists(os.path.join(d, "DONE")):
        kept.append(name)
        continue
    try:
        shutil.rmtree(d)
        removed.append(name)
    except PermissionError:
        locked.append(name)

print("KEPT (completed, DONE):", kept or "none")
print("REMOVED (partial -> will retrain fresh):", removed or "none")
if locked:
    print("\nLOCKED (still in use -> STOP that terminal, then re-run this script):", locked)
    raise SystemExit(1)
print("\nClean. Safe to restart the sweep.")
