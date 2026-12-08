#!/usr/bin/env python
"""Materialize isolated four-cell inputs from the repository's frozen root data.

This does not overwrite historical files or outputs. Regime temperature uses validation only;
state moments use training only.
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)

from scripts.build_sleeve_map import SECTOR, defcyc
from src.calibration import brier_score_multiclass, temperature_scale
from src.rl.four_cell_config import FREEZE, date_bounds
from scripts.freeze_four_cell_stage1 import freeze_stage1


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_csv(df, path, **kwargs):
    tmp = path + ".tmp"; df.to_csv(tmp, **kwargs); os.replace(tmp, path)


def main():
    out = FREEZE["artifacts"]["input_root"]
    os.makedirs(out, exist_ok=True)
    tag = FREEZE["artifacts"]["regime_engine"]
    labels_path = f"regime_labels_daily_{tag}.csv"
    forecast_path = f"forecast_daily_{tag}.csv"
    labels = pd.read_csv(labels_path, index_col=0, parse_dates=True)
    forecast = pd.read_csv(forecast_path, index_col=0, parse_dates=True)

    # Static map copied into the isolated artifact set; no historical output is touched.
    returns = pd.read_parquet("log_returns.parquet")
    tickers = sorted(returns.columns)
    missing = [t for t in tickers if t not in SECTOR]
    assert not missing, f"unmapped tickers: {missing}"
    smap = pd.DataFrame({"ticker": tickers, "gics_sector": [SECTOR[t] for t in tickers],
                         "def_cyc": [defcyc(t) for t in tickers]})
    atomic_csv(smap, os.path.join(out, "sleeve_map.csv"), index=False)

    # Canonical combined file is needed for availability/start provenance; values come from frozen slim files.
    canon = labels.join(forecast, how="inner")
    canon.index.name = "date"
    atomic_csv(canon, os.path.join(out, f"regime_primary_daily_{tag}.csv"))

    # Validation-only calibration of the already-frozen one-step posterior.
    va0, va1 = date_bounds("validation_dates")
    pcols = [f"pred_p_regime_{s}" for s in range(3)]
    Pv = forecast.loc[(forecast.index >= va0) & (forecast.index <= va1), pcols].values
    yv = labels["hard_label"].reindex(forecast.index).loc[va0:va1].astype(int).values
    grid = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    scores = [(tau, brier_score_multiclass(temperature_scale(Pv, tau), yv, 3)) for tau in grid]
    tau, score = min(scores, key=lambda x: x[1])
    with open(os.path.join(out, f"calibration_tau_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump({"tau": float(tau), "val_brier": float(score), "grid": scores,
                   "source": "validation-only from frozen forecast/labels"}, f, indent=2)

    # Training-only conditional scalar book-volatility moments used by existing C1 mathematics.
    tr0, tr1 = date_bounds("train_dates")
    availability = returns.notna()
    simple = np.expm1(returns.fillna(0.0))
    book_ret = (simple * availability).sum(1) / availability.sum(1).clip(lower=1)
    idx = labels.index[(labels.index >= tr0) & (labels.index <= tr1)]
    br = book_ret.reindex(idx).values
    hard = labels.loc[idx, "hard_label"].astype(int).values
    log_br = np.log1p(br)
    pooled = {"sigma_s": float(np.std(log_br, ddof=1)), "mu_daily": float(np.mean(br)),
              "var_daily": float(np.var(br))}
    moments = {}
    for state in range(3):
        mask = hard == state
        moments[state] = ({"sigma_s": float(np.std(log_br[mask], ddof=1)),
                           "mu_daily": float(np.mean(br[mask])), "var_daily": float(np.var(br[mask])),
                           "n_train": int(mask.sum())} if mask.sum() >= 30
                          else {**pooled, "n_train": int(mask.sum()), "pooled_fallback": True})
    with open(os.path.join(out, f"{tag}_state_moments.json"), "w", encoding="utf-8") as f:
        json.dump({"stress_state": 2, "pooled": pooled, "per_state": moments,
                   "source": "training-only from frozen labels and book returns"}, f, indent=2)

    # Refit the declared Stage-1 recipe, require exact reproduction of the frozen
    # posterior, and preserve the fitted scaler/HMM parameters for reproducibility.
    stage1_path = os.path.join(out, f"stage1_engine_{tag}.json")
    freeze_stage1(stage1_path)

    generated = [os.path.join(out, x) for x in ("sleeve_map.csv", f"regime_primary_daily_{tag}.csv",
                                                  f"calibration_tau_{tag}.json", f"{tag}_state_moments.json",
                                                  f"stage1_engine_{tag}.json")]
    manifest = {"schema": "four_cell_inputs/v1", "sources": {p: sha256(p) for p in
                ("log_returns.parquet", "availability_mask.parquet", labels_path, forecast_path,
                 "macro_features_daily_fred.csv", "config/four_cell_freeze.yaml")},
                "generated": {p.replace('\\', '/'): sha256(p) for p in generated}}
    with open(os.path.join(out, "manifest_sha256.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"materialized {len(generated)} isolated artifacts under {out}; tau={tau}, val_brier={score:.6f}")


if __name__ == "__main__":
    main()
