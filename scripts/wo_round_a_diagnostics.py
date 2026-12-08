"""Work order 2026-08-31, ROUND A compute diagnostics.

Development-only. Never reads any date after 2018-12-31. Never imports torch.
Runs no RL. Writes a self-contained markdown report to the repository root.

Usage
-----
    python scripts/wo_round_a_diagnostics.py
    python scripts/wo_round_a_diagnostics.py --with-download    # adds A.5.3

--with-download fetches the 30- and 49-industry daily VW files from the Kenneth
French Data Library into a scratch directory OUTSIDE the pipeline
(outputs/four_cell_v2/wo_round_a/scratch/). No config is changed, no pipeline
artifact is written, and nothing downloaded is registered in any manifest.

Every section is independently guarded: a failure in one section is recorded in
the report and the remaining sections still run.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, r2_score

from src.four_cell_v2_diagnostic import (
    INDUSTRIES, MACRO_COLUMNS,
    load_diagnostic_config, load_development_data, load_causal_macro,
    build_common_market_features, build_stage1_features,
    fit_train_transform, decision_calendar, shrinkage_covariance, long_only_gmv,
    predictive_term_structure,
)
from src.regime_engines import TVTPGaussianHMM

TRAIN_END = pd.Timestamp("2013-12-31")
HARD_MAX = pd.Timestamp("2018-12-31")
TREATMENT_COLUMNS = [f"p_{lab}_{st}" for lab in ("current", "h1", "h2")
                     for st in ("low", "intermediate", "high")]

REPORT: list[str] = []
TIMINGS: dict[str, float] = {}


def emit(line: str = "") -> None:
    REPORT.append(line)


def table(df: pd.DataFrame, floatfmt: str = "{:.6f}") -> None:
    """Append a dataframe as a markdown table."""
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "n/a" if pd.isna(v) else floatfmt.format(v))
    emit("| " + " | ".join([str(d.index.name or "")] + [str(c) for c in d.columns]) + " |")
    emit("|" + "---|" * (len(d.columns) + 1))
    for idx, row in d.iterrows():
        emit("| " + " | ".join([str(idx)] + [str(v) for v in row.tolist()]) + " |")
    emit()


def section(number: str, title: str):
    """Decorator-style guard: returns a runner that traps and records failures."""
    def run(fn, *args, **kwargs):
        emit(f"## {number} — {title}")
        emit()
        t0 = time.perf_counter()
        try:
            fn(*args, **kwargs)
            TIMINGS[number] = time.perf_counter() - t0
            emit(f"*Section runtime: {TIMINGS[number]:.2f} s*")
        except Exception:
            TIMINGS[number] = time.perf_counter() - t0
            emit(f"**SECTION FAILED after {TIMINGS[number]:.2f} s.** Traceback:")
            emit("```")
            emit(traceback.format_exc().strip())
            emit("```")
        emit()
        print(f"  [{number}] done in {TIMINGS.get(number, 0):.2f}s", flush=True)
    return run


# ----------------------------------------------------------------------------
# Shared data construction
# ----------------------------------------------------------------------------

def build_context() -> dict:
    cfg = load_diagnostic_config()
    art = ROOT / cfg["paths"]["artifact_root"]
    d = load_development_data()
    vw = pd.concat([d["vw_train"], d["vw_validation"]])
    factors = pd.concat([d["factors_train"], d["factors_validation"]])
    market = factors["market_total_return"]
    rf = factors["risk_free_return"]
    if vw.index.max() > HARD_MAX:
        raise AssertionError("VW panel exceeds the hard development cutoff")

    features = build_common_market_features(vw, market)
    macro, macro_meta = load_causal_macro(vw.index)

    posteriors = {}
    for det in ("daily", "weekly"):
        p = pd.read_parquet(art / f"ff_market__{det}_posterior_term_structure.parquet")
        if p.index.max() > HARD_MAX:
            raise AssertionError(f"{det} posterior exceeds cutoff")
        posteriors[det] = p

    return {"cfg": cfg, "art": art, "vw": vw, "factors": factors, "market": market,
            "rf": rf, "features": features, "macro": macro, "macro_meta": macro_meta,
            "posteriors": posteriors}


def split_masks(index: pd.DatetimeIndex):
    tr = index <= TRAIN_END
    return tr, ~tr


def scaled_design(frame: pd.DataFrame):
    """Winsorize+standardize on training only, project convention."""
    tr, _ = split_masks(frame.index)
    transform = fit_train_transform(frame.loc[tr].dropna())
    return transform.apply(frame)


# ----------------------------------------------------------------------------
# A.2 / A.4 probe machinery
# ----------------------------------------------------------------------------

RIDGE_KW = dict(alpha=1.0)
GBM_REG_KW = dict(random_state=0)          # sklearn defaults, untuned
GBM_CLF_KW = dict(random_state=0)
LOGIT_KW = dict(C=1.0, solver="lbfgs", max_iter=2000, random_state=0)


def probe_r2(X: pd.DataFrame, Y: pd.DataFrame, label: str) -> pd.DataFrame:
    """Validation R^2 per target column, ridge and GBM."""
    tr, va = split_masks(X.index)
    ok = X.notna().all(axis=1) & Y.notna().all(axis=1)
    Xtr, Ytr = X[tr & ok], Y[tr & ok]
    Xva, Yva = X[va & ok], Y[va & ok]
    rows = []
    for col in Y.columns:
        ridge = Ridge(**RIDGE_KW).fit(Xtr, Ytr[col])
        gbm = HistGradientBoostingRegressor(**GBM_REG_KW).fit(Xtr, Ytr[col])
        rows.append({"channel": col,
                     f"{label}_ridge_val_r2": r2_score(Yva[col], ridge.predict(Xva)),
                     f"{label}_gbm_val_r2": r2_score(Yva[col], gbm.predict(Xva))})
    out = pd.DataFrame(rows).set_index("channel")
    out.index.name = "channel"
    return out


def run_a2(ctx):
    f1 = ctx["features"]["F1"]
    post = ctx["posteriors"]["weekly"]
    emit("Probe design: ridge `alpha=1.0`; `HistGradientBoostingRegressor` at scikit-learn "
         "defaults (`max_leaf_nodes=31`, `max_depth=None`, `learning_rate=0.1`, "
         "`max_iter=100`), `random_state=0`. Neither is tuned. Fitted on the training "
         "partition (<= 2013-12-31), scored on validation (2014-01-02 .. 2018-12-31).")
    emit()
    emit("> **Scope caveat, load-bearing.** The work order specifies the probe input as \"the F1 "
         "base observation (the 30 non-treatment dimensions)\". Only **17** of those 30 exist as "
         "data: the 12 previous sleeve weights and the previous total exposure are *runtime policy "
         "state* produced by an RL rollout, and no v2 RL run exists. The probe therefore uses the "
         "17 market dimensions only. Those 13 omitted channels are the agent's own prior action, "
         "not market information, so their absence is unlikely to understate recoverability of a "
         "market-derived signal — but this is a caveat, not a proof, and the analysis chat should "
         "record it as such.")
    emit()

    X = scaled_design(f1).reindex(post.index)
    Y = post[TREATMENT_COLUMNS]
    res = probe_r2(X, Y, "f1")
    emit("### (a) and (c) — recovering each treatment channel from F1 base (17 market dims)")
    emit()
    table(res)

    grp = res.copy()
    grp["horizon"] = [c.split("_")[1] for c in grp.index]
    summary = grp.groupby("horizon").mean(numeric_only=True)
    summary.index.name = "horizon"
    emit("**Mean validation R-squared by horizon block** (the decisive read: high on `current` is "
         "expected and benign; high on `h1`/`h2` is the fatal case):")
    emit()
    table(summary)

    emit("### (b) — classifying the argmax state from F1 base")
    emit()
    tr, va = split_masks(X.index)
    state = Y.to_numpy().reshape(len(Y), 3, 3)[:, 0, :].argmax(axis=1)
    state = pd.Series(state, index=Y.index)
    ok = X.notna().all(axis=1)
    Xtr, ytr = X[tr & ok], state[tr & ok]
    Xva, yva = X[va & ok], state[va & ok]
    base_rate = yva.value_counts(normalize=True).max()
    rows = []
    for name, model in (("logistic_l2_C1", LogisticRegression(**LOGIT_KW)),
                        ("hist_gbm_default", HistGradientBoostingClassifier(**GBM_CLF_KW))):
        m = model.fit(Xtr, ytr)
        pred = m.predict(Xva)
        proba = m.predict_proba(Xva)
        stress = (yva == 2).astype(int)
        auc = roc_auc_score(stress, proba[:, list(m.classes_).index(2)]) if stress.nunique() == 2 else np.nan
        rows.append({"model": name, "val_accuracy": accuracy_score(yva, pred),
                     "val_macro_f1": f1_score(yva, pred, average="macro"),
                     "val_auc_stress_vs_rest": auc, "majority_base_rate": base_rate})
    table(pd.DataFrame(rows).set_index("model"))
    emit(f"Validation state counts: {yva.value_counts().sort_index().to_dict()} "
         f"(0 = low, 1 = intermediate, 2 = high).")


def run_a3(ctx):
    post = ctx["posteriors"]["weekly"]
    _, va = split_masks(post.index)
    block = post.loc[va, TREATMENT_COLUMNS]
    emit("### 9x9 correlation matrix of the treatment channels, validation")
    emit()
    table(block.corr(), "{:.4f}")

    emit("### Horizon displacement")
    emit()
    cur = block[[c for c in TREATMENT_COLUMNS if "_current_" in c]].to_numpy()
    h1 = block[[c for c in TREATMENT_COLUMNS if "_h1_" in c]].to_numpy()
    h2 = block[[c for c in TREATMENT_COLUMNS if "_h2_" in c]].to_numpy()
    argmax_state = cur.argmax(axis=1)
    rows = [{"comparison": "mean |p_h1 - p_current| (L1 over 3 states)", "overall": np.abs(h1 - cur).sum(axis=1).mean()},
            {"comparison": "mean |p_h2 - p_current| (L1 over 3 states)", "overall": np.abs(h2 - cur).sum(axis=1).mean()},
            {"comparison": "mean |p_h2 - p_h1| (L1 over 3 states)", "overall": np.abs(h2 - h1).sum(axis=1).mean()}]
    disp = pd.DataFrame(rows).set_index("comparison")
    for s in range(3):
        m = argmax_state == s
        disp[f"state_{s}"] = [np.abs(h1 - cur).sum(axis=1)[m].mean(),
                              np.abs(h2 - cur).sum(axis=1)[m].mean(),
                              np.abs(h2 - h1).sum(axis=1)[m].mean()]
    table(disp)
    emit(f"Validation observations by argmax state: "
         f"{pd.Series(argmax_state).value_counts().sort_index().to_dict()}")
    emit()

    emit("### PCA on the 9-column block (validation, columns standardized)")
    emit()
    Z = (block - block.mean()) / block.std(ddof=0).replace(0, 1)
    eig = np.linalg.eigvalsh(np.cov(Z.to_numpy(), rowvar=False, ddof=1))[::-1]
    share = eig / eig.sum()
    pca = pd.DataFrame({"eigenvalue": eig, "variance_share": share,
                        "cumulative_share": np.cumsum(share)},
                       index=[f"PC{i+1}" for i in range(len(eig))])
    pca.index.name = "component"
    table(pca)
    emit(f"**Cumulative variance explained: PC1 {share[0]:.4f}, PC1-2 {share[:2].sum():.4f}, "
         f"PC1-3 {share[:3].sum():.4f}.** If PC1-3 is close to 1.0 the nine columns carry "
         "approximately three degrees of freedom.")


def run_a4(ctx):
    post = ctx["posteriors"]["weekly"]
    macro = ctx["macro"].reindex(post.index)
    f1 = scaled_design(ctx["features"]["F1"]).reindex(post.index)
    Y = post[TREATMENT_COLUMNS]

    macro_scaled = scaled_design(ctx["macro"]).reindex(post.index)
    emit(f"Macro series used (lagged, causal): `{'`, `'.join(MACRO_COLUMNS)}`. Same fixed probe "
         "protocol as A.2.")
    emit()

    r_macro = probe_r2(macro_scaled, Y, "macro_only")
    r_both = probe_r2(pd.concat([f1, macro_scaled], axis=1), Y, "f1_plus_macro")
    r_f1 = probe_r2(f1, Y, "f1")

    combined = r_f1.join(r_macro).join(r_both)
    combined["incremental_ridge_macro_over_f1"] = (
        combined["f1_plus_macro_ridge_val_r2"] - combined["f1_ridge_val_r2"])
    combined["incremental_gbm_macro_over_f1"] = (
        combined["f1_plus_macro_gbm_val_r2"] - combined["f1_gbm_val_r2"])
    table(combined)
    emit("Reported only. Interpretation is the analysis chat's.")


# ----------------------------------------------------------------------------
# A.5 vehicle capacity
# ----------------------------------------------------------------------------

def dispersion_stats(daily: pd.DataFrame, label: str) -> dict:
    """Weekly-aggregated cross-sectional dispersion statistics."""
    iso = daily.index.isocalendar()
    gid = pd.Series(list(zip(iso.year, iso.week)), index=daily.index)
    weekly = (1 + daily).groupby(gid).prod() - 1
    cs_sd = weekly.std(axis=1, ddof=1)
    spread = weekly.max(axis=1) - weekly.min(axis=1)
    corr = daily.corr()
    avg_pair = corr.to_numpy()[np.triu_indices(len(corr), 1)].mean()
    cov = np.cov(daily.to_numpy(), rowvar=False, ddof=1)
    eig = np.linalg.eigvalsh(cov)[::-1]
    return {"universe": label, "n_assets": daily.shape[1], "n_days": len(daily),
            "n_weeks": len(weekly),
            "mean_weekly_cross_sectional_sd": float(cs_sd.mean()),
            "median_weekly_cross_sectional_sd": float(cs_sd.median()),
            "mean_weekly_best_minus_worst": float(spread.mean()),
            "avg_pairwise_daily_correlation": float(avg_pair),
            "pc1_variance_share_daily": float(eig[0] / eig.sum())}


def run_a51(ctx):
    vw = ctx["vw"]
    _, va = split_masks(vw.index)
    emit("Computed on the **validation** window (2014-01-02 .. 2018-12-31), and also on the "
         "full development span for reference. Weekly returns are ISO-week compounded from daily.")
    emit()
    rows = [dispersion_stats(vw.loc[va], "12 industries VW, validation"),
            dispersion_stats(vw, "12 industries VW, train+validation")]
    table(pd.DataFrame(rows).set_index("universe"))


def _holding_periods(dates: pd.DatetimeIndex, decisions: pd.DatetimeIndex):
    """Yield (decision_date, signal_date, slice of dates held) for each decision."""
    pos = {d: i for i, d in enumerate(dates)}
    dec = [d for d in decisions if d in pos and pos[d] > 0]
    for j, d in enumerate(dec):
        start = pos[d]
        end = pos[dec[j + 1]] if j + 1 < len(dec) else len(dates)
        yield d, dates[start - 1], dates[start:end]


def _path_metrics(returns: pd.Series, rf: pd.Series, label: str) -> dict:
    r = returns.to_numpy(float)
    wealth = np.cumprod(1 + r)
    excess = r - rf.reindex(returns.index).to_numpy(float)
    ann = 252
    return {"strategy": label, "n_days": len(r),
            "terminal_wealth": float(wealth[-1]),
            "cagr": float(wealth[-1] ** (ann / len(r)) - 1),
            "ann_vol": float(r.std(ddof=1) * np.sqrt(ann)),
            "sharpe_excess_of_zero": float(r.mean() / r.std(ddof=1) * np.sqrt(ann)),
            "sharpe_excess_of_rf": float(excess.mean() / excess.std(ddof=1) * np.sqrt(ann)),
            "max_drawdown": float(np.min(wealth / np.maximum.accumulate(wealth) - 1))}


def _simulate(vw, rf, decisions, weight_fn, cost_rate, label):
    """Generic long-only simulator sharing C0's calendar, lag and cost convention."""
    dates = vw.index
    w_prev, e_prev = np.full(12, 1 / 12), 0.0
    rets, turn = [], []
    held = {}
    for d, signal, window in _holding_periods(dates, decisions):
        w, e = weight_fn(d, signal, window)
        if w is None:
            w, e = w_prev, e_prev
            t = 0.0
        else:
            t = float(np.abs(e * w - e_prev * w_prev).sum())
        for k, day in enumerate(window):
            gross = e * float(w @ vw.loc[day].to_numpy()) + (1 - e) * float(rf.loc[day])
            held[day] = gross - (cost_rate * t if k == 0 else 0.0)
        turn.append((d, t))
        w_prev, e_prev = w, e
    series = pd.Series(held).sort_index()
    _, va = split_masks(series.index)
    out = _path_metrics(series.loc[va], rf, label)
    n_years = len(series.loc[va]) / 252
    # Turnover must be summed over the EVALUATED slice only. Before 2026-08-31 this summed
    # the whole panel and divided by validation years, inflating every figure by ~5.6x.
    evaluated = [t for d, t in turn if d > TRAIN_END]
    out["ann_two_way_turnover"] = float(np.sum(evaluated) / max(n_years, 1e-9)) if evaluated else 0.0
    return out, series


def run_a52(ctx):
    cfg, vw, rf = ctx["cfg"], ctx["vw"], ctx["rf"]
    target = cfg["portfolio"]["annual_volatility_target"]
    cost = cfg["portfolio"]["transaction_cost_rate"]
    decisions = decision_calendar(vw.index, "weekly")
    emit("All ceilings share C0's universe, weekly decision calendar, one-trading-day execution "
         "lag, long-only constraint, cash at the risk-free rate, and 10 bp cost on two-way "
         "turnover. Each is an **upper bound, not a strategy**.")
    emit()

    results = []

    def gmv_realized(d, signal, window):
        fwd = vw.loc[window]
        if len(fwd) < 2:
            return None, None
        cov = LedoitWolf().fit(fwd.to_numpy()).covariance_
        cov = (cov + cov.T) / 2
        w = long_only_gmv(cov)
        ann = float(np.sqrt(252 * w @ cov @ w))
        return w, float(np.clip(target / max(ann, 1e-12), 0, 1))

    def best_single(d, signal, window):
        comp = (1 + vw.loc[window]).prod() - 1
        w = np.zeros(12)
        w[int(np.argmax(comp.to_numpy()))] = 1.0
        return w, 1.0

    def exposure_timing(d, signal, window):
        w = np.full(12, 1 / 12)
        fwd = float((1 + (vw.loc[window] @ w)).prod() - 1)
        return w, (1.0 if fwd > 0 else 0.0)

    for label, fn in (("(1) ex-post GMV on realized next-period covariance", gmv_realized),
                      ("(2) ex-post best single industry", best_single),
                      ("(3) ex-post optimal exposure timing, 1/12 weights", exposure_timing)):
        for cr, tag in ((cost, "net"), (0.0, "gross")):
            m, _ = _simulate(vw, rf, decisions, fn, cr, f"{label} [{tag}]")
            results.append(m)

    # ---- (4) state-conditional oracle, and the C0 reference on the same simulator ----
    emit("### State path for the oracle")
    emit()
    market = ctx["market"]
    feats, realized_var = build_stage1_features(market, vw, "weekly")
    macro_f = ctx["macro"].reindex(feats.index, method="ffill")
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
        raise RuntimeError("all TVTP restarts failed during the oracle refit")
    model, best_seed = best[1], best[2]
    filt = model.filtered(X, Z)
    state_rv = np.array([(filt[tr, k] * realized_var.loc[tr]).sum() / filt[tr, k].sum()
                         for k in range(3)])
    order = np.argsort(state_rv)
    smoothed = model.predict_proba(X, Z)[:, order]
    hard = pd.Series(smoothed.argmax(axis=1), index=feats.index)
    emit(f"Refit reproduces the frozen protocol: restarts {cfg['stage1']['restarts']}, best seed "
         f"{best_seed}, training log-likelihood {best[0]:.4f}. States ordered by "
         f"training responsibility-weighted realized variance {np.sort(state_rv).round(8).tolist()}. "
         "The oracle uses the **smoothed** (full-sample forward-backward) path, which is "
         "future-peeking by construction — that is the point.")
    emit()
    emit(f"Smoothed state occupancy, validation: "
         f"{hard[hard.index > TRAIN_END].value_counts().sort_index().to_dict()}")
    emit()

    hard_daily = hard.reindex(vw.index, method="ffill")
    state_w, state_e = {}, {}
    for s in range(3):
        days = vw.index[(hard_daily == s) & (vw.index <= TRAIN_END)]
        if len(days) < 30:
            continue
        cov = LedoitWolf().fit(vw.loc[days].to_numpy()).covariance_
        cov = (cov + cov.T) / 2
        w = long_only_gmv(cov)
        ann = float(np.sqrt(252 * w @ cov @ w))
        state_w[s], state_e[s] = w, float(np.clip(target / max(ann, 1e-12), 0, 1))
    emit("In-state fixed policies, fitted on **training days only** under C0's optimizer class "
         "(long-only GMV on the in-state Ledoit-Wolf covariance, exposure from the 10% target):")
    emit()
    pol = pd.DataFrame({"train_days": [int(((hard_daily == s) & (vw.index <= TRAIN_END)).sum()) for s in sorted(state_w)],
                        "exposure": [state_e[s] for s in sorted(state_w)],
                        "max_weight": [float(state_w[s].max()) for s in sorted(state_w)],
                        "n_weights_above_1pct": [int((state_w[s] > 0.01).sum()) for s in sorted(state_w)]},
                       index=[f"state_{s}" for s in sorted(state_w)])
    pol.index.name = "state"
    table(pol)

    def oracle(d, signal, window):
        v = hard_daily.loc[d]
        if pd.isna(v):
            return None, None
        s = int(v)
        if s not in state_w:
            return None, None
        return state_w[s], state_e[s]

    def c0_reference(d, signal, window):
        return c0_w, c0_e

    cov_all = LedoitWolf().fit(vw.loc[vw.index <= TRAIN_END].to_numpy()).covariance_
    cov_all = (cov_all + cov_all.T) / 2
    c0_w = long_only_gmv(cov_all)
    c0_e = float(np.clip(target / max(float(np.sqrt(252 * c0_w @ cov_all @ c0_w)), 1e-12), 0, 1))

    for cr, tag in ((cost, "net"), (0.0, "gross")):
        m, _ = _simulate(vw, rf, decisions, oracle, cr, f"(4) state-conditional oracle [{tag}]")
        results.append(m)
        m2, _ = _simulate(vw, rf, decisions, c0_reference, cr,
                          f"(ref) static-covariance GMV, no regime [{tag}]")
        results.append(m2)

    emit("### Ceilings")
    emit()
    res = pd.DataFrame(results).set_index("strategy")
    table(res)

    net = res[res.index.str.contains(r"\[net\]")]
    try:
        oracle_row = net[net.index.str.startswith("(4)")].iloc[0]
        ref_row = net[net.index.str.startswith("(ref)")].iloc[0]
        emit("### The number that matters most")
        emit()
        emit(f"- State-conditional oracle, net annualized mean return proxy (CAGR): "
             f"**{oracle_row['cagr']:.6f}**")
        emit(f"- Matched no-regime reference on the same simulator (CAGR): "
             f"**{ref_row['cagr']:.6f}**")
        emit(f"- **Oracle advantage, net, in annualized return: "
             f"{oracle_row['cagr'] - ref_row['cagr']:+.6f} "
             f"({(oracle_row['cagr'] - ref_row['cagr']) * 100:+.4f} percentage points)**")
        emit(f"- Sharpe (excess of RF): oracle {oracle_row['sharpe_excess_of_rf']:.4f} vs "
             f"reference {ref_row['sharpe_excess_of_rf']:.4f}")
        emit()
        emit("> The reference row is a no-regime static-covariance GMV run through *this* "
             "simulator, not the published C0. It is the like-for-like comparator. The published "
             "C0 number is reproduced independently in section A.6; any discrepancy between the "
             "two is itself reportable and is flagged there.")
    except Exception:
        emit("Could not isolate the oracle/reference rows; read them from the table above.")

    emit()
    emit("> **Ambiguity flagged, not resolved.** The work order says \"in-state optimal fixed "
         "weight vector and optimal fixed exposure\" without naming an objective. This "
         "implementation uses C0's own optimizer class (long-only GMV + 10% volatility target) so "
         "that oracle-minus-reference isolates *regime knowledge* rather than a change of "
         "objective. An in-state mean-variance or Sharpe-maximizing oracle would give a strictly "
         "larger ceiling. The analysis chat should say which it wants before this number is used "
         "as a stop/go gate.")


FRENCH_URLS = {
    "30": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/30_Industry_Portfolios_daily_CSV.zip",
    "49": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip",
}


def _parse_french_vw_daily(raw: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected one CSV member, found {names}")
        text = zf.read(names[0]).decode("latin-1")
    lines = text.splitlines()
    starts = [i for i, ln in enumerate(lines)
              if "Average Value Weighted Returns -- Daily" in ln]
    if len(starts) != 1:
        raise ValueError(f"expected exactly one VW daily section, found {len(starts)}")
    i = starts[0] + 1
    while i < len(lines) and not lines[i].strip().startswith(","):
        i += 1
    header = [c.strip() for c in lines[i].split(",")][1:]
    rows, dates = [], []
    for ln in lines[i + 1:]:
        s = ln.strip()
        if not s:
            break
        parts = s.split(",")
        if not (parts[0].strip().isdigit() and len(parts[0].strip()) == 8):
            break
        dates.append(pd.Timestamp(parts[0].strip()))
        rows.append([float(v) for v in parts[1:]])
    df = pd.DataFrame(rows, index=pd.DatetimeIndex(dates), columns=header)
    df = df.replace([-99.99, -999.0], np.nan) / 100.0
    return df


def run_a53(ctx, enabled: bool):
    if not enabled:
        emit("**NOT RUN.** This section requires downloading two files from the Kenneth French "
             "Data Library. Re-run with `--with-download` to execute it. The 12-industry row "
             "from A.5.1 is reproduced there for comparison.")
        return
    import urllib.request
    import hashlib
    scratch = ROOT / "outputs" / "four_cell_v2" / "wo_round_a" / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    emit("Read-only comparison. Files are written to "
         "`outputs/four_cell_v2/wo_round_a/scratch/`, **outside** the pipeline; no config, "
         "manifest, or pipeline artifact is touched. This is a diagnostic, not a proposal to "
         "change the vehicle.")
    emit()
    vw12 = ctx["vw"]
    _, va12 = split_masks(vw12.index)
    rows = [dispersion_stats(vw12.loc[va12], "12 industries VW (pipeline)")]
    meta = []
    for key, url in FRENCH_URLS.items():
        dest = scratch / f"{key}_Industry_Portfolios_daily_CSV.zip"
        if not dest.exists():
            with urllib.request.urlopen(url, timeout=120) as r:
                dest.write_bytes(r.read())
        raw = dest.read_bytes()
        meta.append({"universe": f"{key} industries", "url": url, "bytes": len(raw),
                     "sha256": hashlib.sha256(raw).hexdigest()})
        df = _parse_french_vw_daily(raw)
        df = df.loc[(df.index >= vw12.index.min()) & (df.index <= HARD_MAX)]
        df = df.dropna(axis=0, how="any")
        sub = df.loc[df.index > TRAIN_END]
        rows.append(dispersion_stats(sub, f"{key} industries VW"))
    emit("Downloaded archives:")
    emit()
    table(pd.DataFrame(meta).set_index("universe"), "{:.0f}")
    emit("Dispersion, validation window, complete-row dates only:")
    emit()
    table(pd.DataFrame(rows).set_index("universe"))


# ----------------------------------------------------------------------------
# A.6 C1 cost decomposition
# ----------------------------------------------------------------------------

def run_pair_costed(detector, action, vw, rf, posterior, cfg, cost_rate):
    """Faithful copy of scripts/run_four_cell_v2_conventional_diagnostic.run_pair with the
    transaction-cost rate exposed, plus turnover accounting."""
    train = vw.index <= TRAIN_END
    val = ~train
    current = posterior.iloc[:, :3].reindex(vw.index, method="ffill")
    h1 = posterior.iloc[:, 3:6].reindex(vw.index, method="ffill")
    h2 = posterior.iloc[:, 6:9].reindex(vw.index, method="ffill")
    responsibilities = current.loc[train].dropna()
    ret_train = vw.loc[responsibilities.index]
    covs = []
    for k in range(3):
        c, _ = shrinkage_covariance(ret_train.to_numpy(), responsibilities.iloc[:, k].to_numpy())
        covs.append(c)
    stationary = responsibilities.mean().to_numpy()
    stationary /= stationary.sum()
    market = vw.mean(axis=1)
    recent = np.sqrt(market.pow(2).rolling(21).mean() * 252)
    ref = float(recent.loc[train].dropna().mean())
    decisions = set(decision_calendar(vw.index, action))
    last_w = {"C0": np.full(12, 1 / 12), "C1": np.full(12, 1 / 12)}
    last_e = {"C0": 0.0, "C1": 0.0}
    out = {c: [] for c in ("C0", "C1")}
    costs = {c: [] for c in out}
    turnover = {c: [] for c in out}
    for i, date in enumerate(vw.index):
        if date in decisions and i > 0:
            signal = vw.index[i - 1]
            probs = {"C0": stationary,
                     "C1": (h1.loc[signal].to_numpy() if action == "weekly"
                            else 0.5 * (h1.loc[signal].to_numpy() + h2.loc[signal].to_numpy()))}
            for cell, p in probs.items():
                if np.isfinite(p).all() and np.isfinite(recent.loc[signal]):
                    p = np.clip(p, 0, None)
                    p /= p.sum()
                    scale = (float(recent.loc[signal]) / ref) ** 2
                    cov = sum(float(p[k]) * covs[k] for k in range(3)) * scale
                    w = long_only_gmv(cov)
                    annual = float(np.sqrt(252 * w @ cov @ w))
                    e = float(np.clip(cfg["portfolio"]["annual_volatility_target"] / max(annual, 1e-12), 0, 1))
                    t = float(np.abs(e * w - last_e[cell] * last_w[cell]).sum())
                    cost = cost_rate * t
                    last_w[cell], last_e[cell] = w, e
                else:
                    cost, t = 0.0, 0.0
                costs[cell].append((date, cost))
                turnover[cell].append((date, t))
        for cell in out:
            gross = last_e[cell] * float(last_w[cell] @ vw.loc[date].to_numpy()) + (1 - last_e[cell]) * float(rf.loc[date])
            todays = next((c for d, c in reversed(costs[cell]) if d == date), 0.0)
            out[cell].append(gross - todays)
    res = {}
    for cell in out:
        series = pd.Series(out[cell], index=vw.index).loc[val]
        vt = [t for d, t in turnover[cell] if d > TRAIN_END]
        m = _path_metrics(series, rf, cell)
        m["ann_two_way_turnover"] = float(np.sum(vt) / (len(series) / 252))
        m["total_transaction_cost"] = float(sum(c for d, c in costs[cell] if d > TRAIN_END))
        res[cell] = m
    return res


def run_a6(ctx):
    cfg, vw, rf = ctx["cfg"], ctx["vw"], ctx["rf"]
    cost = cfg["portfolio"]["transaction_cost_rate"]
    rows = []
    for detector in ("daily", "weekly"):
        post = ctx["posteriors"][detector]
        for action in ("weekly", "biweekly"):
            for cr, tag in ((cost, "net"), (0.0, "gross")):
                res = run_pair_costed(detector, action, vw, rf, post, cfg, cr)
                for cell, m in res.items():
                    m = dict(m)
                    m["combination"] = f"{detector}/{action}"
                    m["cell"] = cell
                    m["basis"] = tag
                    rows.append(m)
    df = pd.DataFrame(rows)
    df["key"] = df["combination"] + " " + df["cell"] + " [" + df["basis"] + "]"
    show = df.set_index("key")[["terminal_wealth", "cagr", "ann_vol", "sharpe_excess_of_zero",
                                "sharpe_excess_of_rf", "max_drawdown", "ann_two_way_turnover",
                                "total_transaction_cost"]]
    emit("Full recomputation, net and gross of the 10 bp transaction cost. Sharpe is reported "
         "both excess-of-zero (the project's historical convention) and excess-of-RF.")
    emit()
    table(show)

    emit("### The decisive contrast: does C1 beat C0 gross?")
    emit()
    piv = df.pivot_table(index=["combination", "basis"], columns="cell",
                         values="sharpe_excess_of_rf")
    piv["C1_minus_C0"] = piv["C1"] - piv["C0"]
    piv = piv.reset_index()
    piv.index = piv["combination"] + " [" + piv["basis"] + "]"
    piv.index.name = "combination"
    table(piv[["C0", "C1", "C1_minus_C0"]])

    pw = df.pivot_table(index=["combination", "basis"], columns="cell", values="terminal_wealth")
    pw["C1_minus_C0"] = pw["C1"] - pw["C0"]
    pw = pw.reset_index()
    pw.index = pw["combination"] + " [" + pw["basis"] + "]"
    pw.index.name = "combination"
    emit("Terminal wealth:")
    emit()
    table(pw[["C0", "C1", "C1_minus_C0"]])

    emit("### Cost drag in annualized return terms")
    emit()
    drag = df.pivot_table(index=["combination", "cell"], columns="basis", values="cagr")
    drag["cost_drag_ann"] = drag["gross"] - drag["net"]
    drag = drag.reset_index()
    drag.index = drag["combination"] + " " + drag["cell"]
    drag.index.name = "combination/cell"
    table(drag[["gross", "net", "cost_drag_ann"]])

    emit("> **Self-check against the published run.** The published net numbers "
         "(`artifacts/four_cell_v2/diagnostics/conventional_results.json`) are C0 Sharpe 0.5718 / "
         "C1 0.4295 for daily/weekly and C0 0.6499 / C1 0.5449 for weekly/biweekly, on the "
         "excess-of-zero convention. Compare those to the `sharpe_excess_of_zero` [net] rows "
         "above. Any mismatch means this reimplementation has drifted from the original and the "
         "whole section must be discarded, not reconciled.")


# ----------------------------------------------------------------------------
# A.7 manifest gap
# ----------------------------------------------------------------------------

def run_a7(ctx):
    emit("### Manifest completeness for `artifacts/four_cell_v2/`")
    emit()
    rows = []
    for name, man in (("data", ROOT / "artifacts/four_cell_v2/data/data_manifest_v1.json"),
                      ("diagnostics", ROOT / "artifacts/four_cell_v2/diagnostics/diagnostic_manifest.json")):
        if not man.exists():
            rows.append({"scope": name, "manifest": str(man.relative_to(ROOT)),
                         "status": "MISSING", "files_listed": 0, "files_on_disk": 0,
                         "unlisted": "n/a", "hash_mismatches": "n/a"})
            continue
        payload = json.loads(man.read_text(encoding="utf-8"))
        listed = set(payload.get("files", {}).keys())
        on_disk = {str(p.relative_to(ROOT)).replace("\\", "/")
                   for p in man.parent.iterdir() if p.is_file()}
        import hashlib
        mismatches = []
        for rel, meta in payload.get("files", {}).items():
            p = ROOT / rel
            if not p.exists():
                mismatches.append(f"{rel}: absent")
                continue
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            if h != meta.get("sha256"):
                mismatches.append(f"{rel}: hash differs")
        rows.append({"scope": name, "manifest": str(man.relative_to(ROOT)), "status": "present",
                     "files_listed": len(listed), "files_on_disk": len(on_disk),
                     "unlisted": "; ".join(sorted(on_disk - listed)) or "none",
                     "hash_mismatches": "; ".join(mismatches) or "none"})
    table(pd.DataFrame(rows).set_index("scope"), "{:.0f}")


# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-download", action="store_true",
                    help="enable A.5.3 (downloads the 30- and 49-industry French files)")
    ap.add_argument("--out", default=str(ROOT / "ROUND_A_compute_results.md"))
    args = ap.parse_args()

    started = time.perf_counter()
    print("Building context...", flush=True)
    ctx = build_context()
    print("Context ready.", flush=True)

    emit("# ROUND A — compute results")
    emit()
    emit("Generated by `scripts/wo_round_a_diagnostics.py`. Development-only: no date after "
         "2018-12-31 is read, no RL is run, torch is never imported.")
    emit()
    emit(f"- Repository root: `{ROOT}`")
    emit(f"- VW panel span: {ctx['vw'].index.min().date()} .. {ctx['vw'].index.max().date()} "
         f"({len(ctx['vw'])} rows)")
    emit(f"- Training rows: {int((ctx['vw'].index <= TRAIN_END).sum())}; "
         f"validation rows: {int((ctx['vw'].index > TRAIN_END).sum())}")
    emit(f"- Weekly posterior rows: {len(ctx['posteriors']['weekly'])}; "
         f"daily posterior rows: {len(ctx['posteriors']['daily'])}")
    emit(f"- numpy {np.__version__}, pandas {pd.__version__}")
    import sklearn
    emit(f"- scikit-learn {sklearn.__version__}")
    emit(f"- A.5.3 download enabled: {args.with_download}")
    emit()

    section("A.2", "Redundancy probe")(run_a2, ctx)
    section("A.3", "Term-structure degeneracy")(run_a3, ctx)
    section("A.4", "Macro-relay quantification")(run_a4, ctx)
    section("A.5.1", "Dispersion statistics")(run_a51, ctx)
    section("A.5.2", "Perfect-foresight ceilings")(run_a52, ctx)
    section("A.5.3", "Alternative French cross-sections")(run_a53, ctx, args.with_download)
    section("A.6", "C1 cost decomposition")(run_a6, ctx)
    section("A.7", "Manifest gap check")(run_a7, ctx)

    total = time.perf_counter() - started
    emit("## Runtime summary")
    emit()
    emit("| section | seconds |")
    emit("|---|---|")
    for k, v in TIMINGS.items():
        emit(f"| {k} | {v:.2f} |")
    emit(f"| **total** | **{total:.2f}** |")
    emit()

    out = Path(args.out)
    out.write_text("\n".join(REPORT), encoding="utf-8")
    print(f"\nWrote {out}  ({total:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
