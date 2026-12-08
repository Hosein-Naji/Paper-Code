#!/usr/bin/env python
"""WO-1 A1.3: frozen b_t as a standalone strategy, through the identical SleevePortfolioEnv
economics as the RL arms (same costs, cadence, availability, financing, leverage cap).

Validation window only. The test window is NOT run: WO-1 says "test 2021-2026" but the
four-cell freeze splits that span into exploratory (2021-2025) and confirmatory (2026-H1).
That choice is left to the analyze chat.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import RF_DAILY, SIGMA_STAR_SLEEVE
from src.rl.four_cell_panel import build_four_cell_panel
from src.rl.four_cell_rules import evaluate_C0, evaluate_C1
from src.stats import perf_metrics
from src.rl.sleeve_rules import (_baseline_bt_rule, panelA_ew_sleeve_L1, run_sleeve_rule,
                                 sleeve_calibration)

ANN = 252
OUT = "outputs/four_cell/wo1"


def metrics(ret, lev, dates):
    r = np.asarray(ret, float)
    lg = np.log1p(r)
    wealth = np.exp(np.cumsum(lg))
    peak = np.maximum.accumulate(wealth)
    dd = wealth / peak - 1.0
    downside = lg[lg < 0]
    vol = float(lg.std(ddof=1) * np.sqrt(ANN))
    ann_ret = float(lg.mean() * ANN)
    cagr = float(wealth[-1] ** (ANN / len(r)) - 1.0)
    q = float(np.quantile(r, 0.05))
    return {
        "n_days": len(r),
        "AnnLogReturn": ann_ret,
        "CAGR": cagr,
        "AnnVol": vol,
        "Sharpe": float((lg.mean() - RF_DAILY) / lg.std(ddof=1) * np.sqrt(ANN)),
        "Sortino": float((lg.mean() - RF_DAILY) / downside.std(ddof=1) * np.sqrt(ANN))
        if len(downside) > 1 else np.nan,
        "MaxDD": float(dd.min()),
        "CVaR5": float(r[r <= q].mean()),
        "TerminalWealth": float(wealth[-1]),
        "Calmar_UNRELIABLE": float(cagr / abs(dd.min())) if dd.min() < 0 else np.nan,
        "MeanExposure": float(np.mean(lev)),
    }


def by_state(panel, dates, lev, hard):
    idx = pd.DatetimeIndex(dates)
    pos = panel["dates"].searchsorted(idx)
    st = np.asarray(hard)[pos]
    out = {}
    for s in range(3):
        m = st == s
        out[f"mean_exposure_state{s}"] = float(np.mean(lev[m])) if m.any() else np.nan
        out[f"n_days_state{s}"] = int(m.sum())
    calm, stress = out["mean_exposure_state0"], out["mean_exposure_state2"]
    out["stress_over_calm_exposure_ratio"] = float(stress / calm) if calm else np.nan
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    panel = build_four_cell_panel()
    calib = sleeve_calibration(panel)
    hard = panel["contemporaneous_hard_regime"]

    rows = []
    strategies = {
        "b_t_standalone": lambda: run_sleeve_rule(panel, _baseline_bt_rule, period="val",
                                                  decision_freq="weekly",
                                                  episode_length_weeks=10 ** 9),
        "C0_VolTarget": lambda: evaluate_C0(panel, period="val"),
        "C1_SoftRegimeVolTarget": lambda: evaluate_C1(panel, period="val"),
        "EW_L1_fully_invested": lambda: panelA_ew_sleeve_L1(panel, period="val"),
    }
    paths = {}
    for name, fn in strategies.items():
        p = fn()
        paths[name] = p
        row = {"strategy": name, "period": "val"}
        row.update(metrics(p["returns"], p["day_leverage"], p["dates"]))
        # same path under the repo's existing estimator, for the two-artifact reconciliation
        row.update({f"repo_{k}": v for k, v in perf_metrics(p["returns"]).items()})
        row.update(by_state(panel, p["dates"], p["day_leverage"], hard))
        rows.append(row)
        print(f"  {name:26s} Sharpe={row['Sharpe']:.4f} meanL={row['MeanExposure']:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/wo1_bt_standalone.csv", index=False)

    # second, independent artifact: the raw daily series each metric was computed from
    raw = pd.DataFrame({"date": paths["b_t_standalone"]["dates"],
                        "net_return": paths["b_t_standalone"]["returns"],
                        "leverage": paths["b_t_standalone"]["day_leverage"]})
    raw.to_csv(f"{OUT}/wo1_bt_standalone_daily_series.csv", index=False)

    # b_t vs C0 divergence: same sigma*, different clip bounds
    ti = panel["train_idx"]
    ti = ti[ti >= panel["valid_start_idx"]]
    vi = panel["val_idx"]
    vi = vi[vi >= panel["valid_start_idx"]]
    bv = np.asarray(panel["book_vol21"], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        vt = np.where(bv > 1e-12, SIGMA_STAR_SLEEVE / bv, 1.0)
    bt = np.clip(np.minimum(vt, 1.0), 0.05, 0.95)
    c0 = np.clip(vt, 0.0, 1.0)
    diag = {
        "sigma_star_frozen_constant": float(SIGMA_STAR_SLEEVE),
        "sigma_star_recomputed_from_train_book": float(calib["sigma_star"]),
        "abs_difference": float(abs(SIGMA_STAR_SLEEVE - calib["sigma_star"])),
        "bt_clip_bounds": [0.05, 0.95],
        "C0_clip_bounds": [0.0, 1.0],
        "val_frac_days_bt_ne_C0": float(np.mean(~np.isclose(bt[vi], c0[vi]))),
        "val_frac_days_bt_at_upper_0.95": float(np.mean(bt[vi] >= 0.95 - 1e-12)),
        "val_frac_days_C0_at_upper_1.00": float(np.mean(c0[vi] >= 1.0 - 1e-12)),
        "val_mean_bt": float(bt[vi].mean()),
        "val_mean_C0": float(c0[vi].mean()),
        "train_frac_days_bt_at_upper_0.95": float(np.mean(bt[ti] >= 0.95 - 1e-12)),
    }
    json.dump(diag, open(f"{OUT}/wo1_bt_vs_c0_clip_diagnostic.json", "w"), indent=2)
    print(json.dumps(diag, indent=2))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
