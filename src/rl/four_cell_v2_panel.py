"""Frozen Stage-2 panel for four_cell_v2.

Builds the 36-dimension observation basis, the weekly decision calendar, the
one-trading-day execution lag, and the frozen T3 treatment block
(p_current + p_h8) from the frozen Stage-1 specification.

Never imports torch. Never reads a date after 2018-12-31.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..four_cell_v2_diagnostic import (
    INDUSTRIES, MACRO_COLUMNS, HARD_MAX_DATE,
    load_diagnostic_config, load_causal_macro,
    build_common_market_features, build_stage1_features,
    fit_train_transform, decision_calendar, predictive_term_structure,
)
from ..four_cell_v2_data import load_config as load_data_config
from ..regime_engines import TVTPGaussianHMM

ROOT = Path(__file__).resolve().parents[2]
TRAIN_END = pd.Timestamp("2013-12-31")
VALIDATION_END = pd.Timestamp("2018-12-31")

MARKET_FEATURES = ([f"{c}_vol21" for c in INDUSTRIES]
                   + ["market_vol21", "market_vol63", "avg_corr_63", "pc1_share_63",
                      "market_drawdown"])
TREATMENT_COLUMNS = ([f"p_current_{s}" for s in ("low", "intermediate", "high")]
                      + [f"p_h8_{s}" for s in ("low", "intermediate", "high")])
CONVENTIONAL_H1_COLUMNS = [f"p_h1_{s}" for s in ("low", "intermediate", "high")]

N_MARKET = 17
N_SLEEVES = 12
N_PREV = N_SLEEVES + 1
N_TREATMENT = 6
OBS_DIM = N_MARKET + N_PREV + N_TREATMENT          # 36
MARKET_SLICE = slice(0, N_MARKET)                  # dims 1-17
PREV_SLICE = slice(N_MARKET, N_MARKET + N_PREV)    # dims 18-30
BASE_SLICE = slice(0, N_MARKET + N_PREV)           # dims 1-30, must be cell-identical
TREATMENT_SLICE = slice(N_MARKET + N_PREV, OBS_DIM)  # dims 31-36

STAGE1_HORIZON = 8


def _assert_dev(idx, ctx):
    if len(idx) and pd.DatetimeIndex(idx).max() > HARD_MAX_DATE:
        raise ValueError(f"{ctx} exceeds the development cutoff")


def load_sealed_development_data():
    """Read only training/validation row groups via parquet predicate pushdown.

    The general data-layer loader supports all prespecified partitions and materializes the
    complete parquet before slicing. Generation 3 is stricter: the production path must never
    materialize any return after 2018-12-31, so this loader applies date predicates at read time.
    """
    data_cfg = load_data_config()
    root = ROOT / data_cfg["paths"]["artifact_root"]
    outputs = data_cfg["outputs"]
    parts = {}
    for partition in ("train", "validation"):
        bounds = data_cfg["partitions"][partition]
        start, end = pd.Timestamp(bounds["start"]), pd.Timestamp(bounds["end"])
        if end > VALIDATION_END:
            raise ValueError(f"{partition} crosses the sealed evaluation boundary")
        filters = [("date", ">=", start), ("date", "<=", end)]
        vw = pd.read_parquet(root / outputs["vw_simple_returns"], filters=filters)
        factors = pd.read_parquet(root / outputs["factors"], filters=filters)
        vw.index = pd.DatetimeIndex(vw.index, name="date")
        factors.index = pd.DatetimeIndex(factors.index, name="date")
        for frame, name in ((vw, "VW"), (factors, "factors")):
            if len(frame) == 0 or frame.index.min() < start or frame.index.max() > end:
                raise AssertionError(f"{name} {partition} parquet filter failed closed")
            _assert_dev(frame.index, f"{name} {partition}")
        if list(vw.columns) != INDUSTRIES:
            raise AssertionError("industry column order drift")
        parts[f"vw_{partition}"] = vw
        parts[f"factors_{partition}"] = factors
    return parts


def fit_stage1_h8(market, vw, macro, cfg):
    """Frozen Stage-1 fit; emits treatment [current,h8] plus conventional causal h1."""
    feats, realized_var = build_stage1_features(market, vw, "weekly")
    macro_f = macro.reindex(feats.index, method="ffill")
    keep = macro_f.notna().all(axis=1)
    feats, realized_var, macro_f = feats.loc[keep], realized_var.loc[keep], macro_f.loc[keep]
    tr = feats.index <= TRAIN_END
    xt, zt = fit_train_transform(feats.loc[tr]), fit_train_transform(macro_f.loc[tr])
    X, Z = xt.apply(feats).to_numpy(), zt.apply(macro_f).to_numpy()
    best = None
    for seed in cfg["stage1"]["restarts"]:
        try:
            m = TVTPGaussianHMM(3, n_iter=cfg["stage1"]["max_em_iterations"],
                                random_state=seed, beta_l2=cfg["stage1"]["beta_l2"])
            m.fit(X[tr], Z[tr])
            if np.isfinite(m.loglik_) and (best is None or m.loglik_ > best[0]):
                best = (m.loglik_, m, seed)
        except Exception:
            continue
    if best is None:
        raise RuntimeError("all Stage-1 restarts failed")
    model, best_seed = best[1], best[2]
    filt = model.filtered(X, Z)
    state_rv = np.array([(filt[tr, k] * realized_var.loc[tr]).sum() / filt[tr, k].sum()
                         for k in range(3)])
    order = np.argsort(state_rv)
    terms = np.stack([predictive_term_structure(model, filt[i], Z[i], (1, STAGE1_HORIZON))[:, order]
                      for i in range(len(feats))])
    term_columns = ([f"p_current_{s}" for s in ("low", "intermediate", "high")]
                    + CONVENTIONAL_H1_COLUMNS
                    + [f"p_h8_{s}" for s in ("low", "intermediate", "high")])
    frame = pd.DataFrame(terms.reshape(len(feats), 9), index=feats.index, columns=term_columns)
    treatment = frame[TREATMENT_COLUMNS]
    conventional_h1 = frame[CONVENTIONAL_H1_COLUMNS]
    meta = {"best_seed": int(best_seed), "training_loglik": float(best[0]),
            "state_realized_variance_ordered": np.sort(state_rv).tolist(),
            "restarts": list(cfg["stage1"]["restarts"]), "horizon": STAGE1_HORIZON,
            "n_observations": int(len(frame)), "available_horizons": [1, STAGE1_HORIZON],
            "emissions": list(feats.columns), "transition_covariates": list(MACRO_COLUMNS)}
    return treatment, conventional_h1, meta


def _cache_path(cfg):
    root = ROOT / "artifacts" / "four_cell_v2" / "stage2"
    root.mkdir(parents=True, exist_ok=True)
    return (root / "treatment_h8.parquet", root / "conventional_h1.parquet",
            root / "treatment_h8_meta.json")


def build_panel(cfg=None, use_cache=True):
    cfg = cfg or load_diagnostic_config()
    d = load_sealed_development_data()
    vw = pd.concat([d["vw_train"], d["vw_validation"]])
    factors = pd.concat([d["factors_train"], d["factors_validation"]])
    market, rf = factors["market_total_return"], factors["risk_free_return"]
    _assert_dev(vw.index, "VW panel")
    if list(vw.columns) != INDUSTRIES:
        raise AssertionError("industry column order drift")

    macro, _ = load_causal_macro(vw.index)
    f1 = build_common_market_features(vw, market)["F1"]
    if list(f1.columns) != MARKET_FEATURES:
        raise AssertionError(f"F1 column drift: {list(f1.columns)}")

    pq, h1q, mj = _cache_path(cfg)
    if use_cache and pq.exists() and h1q.exists() and mj.exists():
        treatment = pd.read_parquet(pq)
        conventional_h1 = pd.read_parquet(h1q)
        stage1_meta = json.loads(mj.read_text(encoding="utf-8"))
    else:
        treatment, conventional_h1, stage1_meta = fit_stage1_h8(market, vw, macro, cfg)
        treatment.to_parquet(pq)
        conventional_h1.to_parquet(h1q)
        mj.write_text(json.dumps(stage1_meta, indent=2), encoding="utf-8")
    _assert_dev(treatment.index, "treatment block")
    if list(treatment.columns) != TREATMENT_COLUMNS:
        raise AssertionError("treatment column drift")
    _assert_dev(conventional_h1.index, "conventional h1 block")
    if list(conventional_h1.columns) != CONVENTIONAL_H1_COLUMNS:
        raise AssertionError("conventional h1 column drift")

    # Frozen training-window transform for the 17 market features. Previous-action and
    # treatment channels are structurally in [0,1] and are never rescaled.
    tr_rows = f1.index <= TRAIN_END
    transform = fit_train_transform(f1.loc[tr_rows].dropna())
    market_scaled = transform.apply(f1)

    treatment_daily = treatment.reindex(vw.index, method="ffill")
    h1_daily = conventional_h1.reindex(vw.index, method="ffill")
    current_daily = treatment.iloc[:, :3].reindex(vw.index, method="ffill")

    decisions = decision_calendar(vw.index, "weekly")
    pos = {d_: i for i, d_ in enumerate(vw.index)}
    usable = [d_ for d_ in decisions if d_ in pos and pos[d_] > 0]
    rows = []
    for j, d_ in enumerate(usable):
        i = pos[d_]
        signal = vw.index[i - 1]
        end = pos[usable[j + 1]] if j + 1 < len(usable) else len(vw.index)
        if not np.isfinite(market_scaled.loc[signal].to_numpy()).all():
            continue
        if not np.isfinite(treatment_daily.loc[signal].to_numpy()).all():
            continue
        if not np.isfinite(h1_daily.loc[signal].to_numpy()).all():
            continue
        rows.append({"decision": d_, "signal": signal, "start": i, "end": end})
    if not rows:
        raise RuntimeError("no usable decisions")

    dec = pd.DataFrame(rows)
    dec["partition"] = np.where(dec["decision"] <= TRAIN_END, "train", "validation")
    train_idx = np.flatnonzero((dec["partition"] == "train").to_numpy())
    val_idx = np.flatnonzero((dec["partition"] == "validation").to_numpy())

    sig = pd.DatetimeIndex(dec["signal"])
    market_obs = market_scaled.loc[sig].to_numpy(np.float32)
    treatment_obs = treatment_daily.loc[sig].to_numpy(np.float32)
    conventional_h1_obs = h1_daily.loc[sig].to_numpy(np.float64)
    tri = treatment_obs.reshape(len(treatment_obs), 2, 3).sum(axis=2)
    if not np.allclose(tri, 1.0, atol=1e-6):
        raise AssertionError("treatment triples do not normalize")

    panel = {
        "dates": vw.index,
        "returns": vw.to_numpy(np.float64),
        "rf": rf.to_numpy(np.float64),
        "decisions": dec,
        "train_decisions": train_idx,
        "validation_decisions": val_idx,
        "market_obs": market_obs,
        "treatment_obs": treatment_obs,
        "conventional_h1": conventional_h1_obs,
        "current_probabilities_daily": current_daily.to_numpy(np.float64),
        "starts": dec["start"].to_numpy(int),
        "ends": dec["end"].to_numpy(int),
        "transform": transform,
        "stage1_meta": stage1_meta,
        "industries": list(INDUSTRIES),
    }
    panel["signature"] = panel_signature(panel)
    return panel


def panel_signature(panel) -> str:
    h = hashlib.sha256()
    for key in ("market_obs", "treatment_obs", "conventional_h1",
                "current_probabilities_daily", "starts", "ends"):
        h.update(np.ascontiguousarray(panel[key]).tobytes())
    h.update(np.ascontiguousarray(panel["returns"]).tobytes())
    h.update(np.ascontiguousarray(panel["rf"]).tobytes())
    h.update(json.dumps(panel["stage1_meta"], sort_keys=True).encode())
    return h.hexdigest()
