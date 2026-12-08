"""Work order 2026-08-31, ROUND B compute diagnostics.

Development-only. Never reads any date after 2018-12-31. Never imports torch.
Runs no RL. Writes ROUND_B_compute_results.md to the repository root.

Usage
-----
    python scripts/wo_round_b_diagnostics.py

Sections: B.1 corrected oracle, B.2 macro-in-emissions, B.3 long horizons,
B.4 overlap-controlled probe, B.5 applied calibration, B.6 unpenalized TVTP,
B.7 conventional one-factor-at-a-time, B.8 primary-metric ranking.

Every section is independently guarded. A failure is recorded with its traceback
and the remaining sections still run.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score, r2_score

from src.four_cell_v2_diagnostic import (
    INDUSTRIES, MACRO_COLUMNS,
    load_diagnostic_config, load_development_data, load_causal_macro,
    build_common_market_features, build_stage1_features,
    fit_train_transform, decision_calendar, shrinkage_covariance, long_only_gmv,
    predictive_term_structure,
)
from src.regime_engines import TVTPGaussianHMM

# Reuse the Round A helpers verbatim so the two rounds cannot drift apart.
from wo_round_a_diagnostics import (
    _path_metrics, _simulate, probe_r2, scaled_design, split_masks,
    TRAIN_END, HARD_MAX,
)

REPORT: list[str] = []
TIMINGS: dict[str, float] = {}
STATES = ("low", "intermediate", "high")
RIDGE_KW = dict(alpha=1.0)
LOGIT_KW = dict(C=1.0, solver="lbfgs", max_iter=2000, random_state=0)


def emit(line: str = "") -> None:
    REPORT.append(line)


def table(df: pd.DataFrame, floatfmt: str = "{:.6f}") -> None:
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
    def run(fn, *args, **kwargs):
        emit(f"## {number} — {title}")
        emit()
        t0 = time.perf_counter()
        try:
            out = fn(*args, **kwargs)
            TIMINGS[number] = time.perf_counter() - t0
            emit(f"*Section runtime: {TIMINGS[number]:.2f} s*")
            emit()
            print(f"  [{number}] done in {TIMINGS[number]:.2f}s", flush=True)
            return out
        except Exception:
            TIMINGS[number] = time.perf_counter() - t0
            emit(f"**SECTION FAILED after {TIMINGS[number]:.2f} s.** Traceback:")
            emit("```")
            emit(traceback.format_exc().strip())
            emit("```")
            emit()
            print(f"  [{number}] FAILED in {TIMINGS[number]:.2f}s", flush=True)
            return None
    return run


# ============================================================================
# Stage-1 fitting, generalized over emission set / penalty / homogeneity
# ============================================================================

def stage1_fit(market, vw, macro, cfg, horizons, macro_in_emissions=False,
               beta_l2=None, homogeneous=False, frequency="weekly"):
    feats, realized_var = build_stage1_features(market, vw, frequency)
    macro_f = macro.reindex(feats.index, method="ffill")
    keep = macro_f.notna().all(axis=1)
    feats, realized_var, macro_f = feats.loc[keep], realized_var.loc[keep], macro_f.loc[keep]
    if macro_in_emissions:
        feats = feats.join(macro_f)
    tr = feats.index <= TRAIN_END
    xt = fit_train_transform(feats.loc[tr])
    zt = fit_train_transform(macro_f.loc[tr])
    X = xt.apply(feats).to_numpy()
    Z = zt.apply(macro_f).to_numpy()
    Zfit = np.zeros_like(Z) if homogeneous else Z
    bl2 = cfg["stage1"]["beta_l2"] if beta_l2 is None else beta_l2
    best, restarts = None, []
    for seed in cfg["stage1"]["restarts"]:
        try:
            m = TVTPGaussianHMM(3, n_iter=cfg["stage1"]["max_em_iterations"],
                                random_state=seed, beta_l2=bl2)
            m.fit(X[tr], Zfit[tr])
            restarts.append({"seed": seed, "loglik": float(m.loglik_)})
            if np.isfinite(m.loglik_) and (best is None or m.loglik_ > best[0]):
                best = (m.loglik_, m, seed)
        except Exception as exc:
            restarts.append({"seed": seed, "loglik": None, "error": f"{type(exc).__name__}: {exc}"})
    if best is None:
        raise RuntimeError(f"all restarts failed: {restarts}")
    model = best[1]
    filt = model.filtered(X, Zfit)
    state_rv = np.array([(filt[tr, k] * realized_var.loc[tr]).sum() / filt[tr, k].sum()
                         for k in range(3)])
    order = np.argsort(state_rv)
    filt_o = filt[:, order]
    smoothed_o = model.predict_proba(X, Zfit)[:, order]
    terms = np.stack([predictive_term_structure(model, filt[i], Zfit[i], tuple(horizons))[:, order]
                      for i in range(len(feats))])
    return {"model": model, "X": X, "Z": Z, "Zfit": Zfit, "index": feats.index,
            "is_train": np.asarray(tr), "filtered": filt_o, "smoothed": smoothed_o,
            "terms": terms, "order": order, "realized_var": realized_var,
            "state_rv_ordered": np.sort(state_rv), "loglik": best[0], "best_seed": best[2],
            "restarts": restarts, "horizons": list(horizons), "n_emissions": X.shape[1]}


def horizon_frame(fit, h_index: int, label: str) -> pd.DataFrame:
    return pd.DataFrame(fit["terms"][:, h_index, :], index=fit["index"],
                        columns=[f"p_{label}_{s}" for s in STATES])


def treatment_block(fit, labels: list[str]) -> pd.DataFrame:
    """labels like ['current','h1','h2'] mapped onto the fitted horizon order."""
    names = ["current"] + [f"h{h}" for h in fit["horizons"]]
    frames = []
    for lab in labels:
        frames.append(horizon_frame(fit, names.index(lab), lab))
    return pd.concat(frames, axis=1)


def state_diagnostics(fit) -> dict:
    va = ~fit["is_train"]
    s = fit["filtered"][va].argmax(axis=1)
    counts = np.bincount(s, minlength=3)
    occ = counts / counts.sum()
    change = np.r_[True, s[1:] != s[:-1], True]
    durations = np.diff(np.flatnonzero(change))
    rv = fit["state_rv_ordered"]
    ratios = [rv[1] / rv[0], rv[2] / rv[1]]
    return {"occupancy_min": float(occ.min()), "occupancy": occ.round(4).tolist(),
            "mean_sojourn": float(durations.mean()), "min_sojourn_ok": bool(durations.mean() >= 3),
            "separation_min": float(min(ratios)), "separation_ratios": [round(r, 4) for r in ratios]}


# ============================================================================
# Event target and probes
# ============================================================================

def build_event_targets(fit, vw, cfg):
    """Next-period stress on the equal-weighted 12-industry book, weekly."""
    book = vw.mean(axis=1)
    iso = book.index.isocalendar()
    gid = pd.Series(list(zip(iso.year, iso.week)), index=book.index)
    rv = book.pow(2).groupby(gid).sum()
    week_end = book.index.to_series().groupby(gid).last()
    rv = pd.Series(rv.to_numpy(), index=pd.DatetimeIndex(week_end.reindex(rv.index).to_numpy()))
    rv = rv.sort_index().reindex(fit["index"])
    thresh = float(rv[fit["index"] <= TRAIN_END].quantile(cfg["stage1"]["high_vol_training_quantile"]))
    nxt = rv.shift(-1)
    y = (nxt > thresh).astype(float)
    y[nxt.isna()] = np.nan
    return y, rv, thresh


def logloss_probe(base: pd.DataFrame, channels: pd.DataFrame | None, y: pd.Series):
    """Validation log-loss for base alone and base+channels. Ridge here = L2 logistic."""
    X = base if channels is None else pd.concat([base, channels], axis=1)
    ok = X.notna().all(axis=1) & y.notna()
    tr, va = split_masks(X.index)
    Xtr, ytr = X[tr & ok], y[tr & ok]
    Xva, yva = X[va & ok], y[va & ok]
    out = {}
    for name, model in (("ridge", LogisticRegression(**LOGIT_KW)),
                        ("gbm", HistGradientBoostingClassifier(random_state=0))):
        m = model.fit(Xtr, ytr)
        p = m.predict_proba(Xva)[:, 1]
        out[f"{name}_val_log_loss"] = float(log_loss(yva, p, labels=[0.0, 1.0]))
        out[f"{name}_val_brier"] = float(brier_score_loss(yva, p))
    out["n_val"] = int(len(yva))
    return out


def event_forecast_metrics(fit, h_index: int, y_event: pd.Series):
    """Predicted event probability via training responsibility-weighted event rates."""
    tr, va = fit["is_train"], ~fit["is_train"]
    ok = y_event.notna().to_numpy()
    trv = tr & ok
    q = np.array([(fit["filtered"][trv, k] * y_event.to_numpy()[trv]).sum() /
                  max(fit["filtered"][trv, k].sum(), 1e-12) for k in range(3)])
    pred = fit["terms"][:, h_index, :] @ q
    m = va & ok
    yv = y_event.to_numpy()[m]
    pv = np.clip(pred[m], 1e-8, 1 - 1e-8)
    logits = np.log(pv / (1 - pv))
    design = np.c_[np.ones(len(logits)), logits]
    cal = minimize(lambda b: float(np.sum(np.logaddexp(0, design @ b) - yv * (design @ b))),
                   np.array([0.0, 1.0]), method="BFGS")
    return {"brier": float(brier_score_loss(yv, pv)),
            "log_loss": float(log_loss(yv, pv, labels=[0.0, 1.0])),
            "auc": float(roc_auc_score(yv, pv)) if len(np.unique(yv)) == 2 else np.nan,
            "reliability_intercept": float(cal.x[0]), "reliability_slope": float(cal.x[1])}


def block_pca_shares(block: pd.DataFrame) -> list[float]:
    _, va = split_masks(block.index)
    B = block.loc[va]
    Z = (B - B.mean()) / B.std(ddof=0).replace(0, 1)
    eig = np.linalg.eigvalsh(np.cov(Z.to_numpy(), rowvar=False, ddof=1))[::-1]
    return (eig / eig.sum()).tolist()


def l1_displacement(block_cur: pd.DataFrame, block_h: pd.DataFrame):
    return np.abs(block_h.to_numpy() - block_cur.to_numpy()).sum(axis=1)


# ============================================================================
# Portfolio optimizers
# ============================================================================

def _solve(objective, n, cap):
    res = minimize(objective, np.full(n, 1 / n), method="SLSQP",
                   bounds=[(0.0, cap)] * n,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   options={"ftol": 1e-12, "maxiter": 1000})
    if not res.success:
        raise RuntimeError(f"optimizer failed: {res.message}")
    w = np.clip(res.x, 0, cap)
    return w / w.sum()


def gmv_capped(cov, cap=1.0):
    if cap >= 1.0:
        return long_only_gmv(cov)
    c = np.asarray(cov, float)
    c = c / max(float(np.mean(np.diag(c))), 1e-18)
    return _solve(lambda w: float(w @ c @ w), len(c), cap)


def mean_variance(mu, cov, gamma=5.0, cap=1.0):
    mu = np.asarray(mu, float)
    c = np.asarray(cov, float)
    return _solve(lambda w: float(-(w @ mu) + 0.5 * gamma * (w @ c @ w)), len(c), cap)


def max_sharpe(mu, cov, rf=0.0, cap=1.0):
    mu = np.asarray(mu, float)
    c = np.asarray(cov, float)

    def neg_sharpe(w):
        v = float(np.sqrt(max(w @ c @ w, 1e-24)))
        return -float(w @ mu - rf) / v
    return _solve(neg_sharpe, len(c), cap)


def bayes_stein_mean(returns: np.ndarray, cov: np.ndarray):
    """Jorion (1986) Bayes-Stein shrinkage toward the minimum-variance mean. No free parameter."""
    x = np.asarray(returns, float)
    n, N = x.shape
    mu = x.mean(axis=0)
    inv = np.linalg.pinv(cov)
    ones = np.ones(N)
    mu0 = float(ones @ inv @ mu) / float(ones @ inv @ ones)
    d = mu - mu0 * ones
    quad = float(d @ inv @ d)
    w = (N + 2) / ((N + 2) + n * max(quad, 1e-18))
    w = float(np.clip(w, 0.0, 1.0))
    return (1 - w) * mu + w * mu0 * ones, w


# ============================================================================
# B.1 corrected oracle
# ============================================================================

def run_b1(ctx):
    cfg, vw, rf = ctx["cfg"], ctx["vw"], ctx["rf"]
    target = cfg["portfolio"]["annual_volatility_target"]
    cost = cfg["portfolio"]["transaction_cost_rate"]
    gamma = cfg["portfolio"]["risk_aversion_gamma"]
    decisions = decision_calendar(vw.index, "weekly")
    fit = ctx["fit_base"]

    hard = pd.Series(fit["smoothed"].argmax(axis=1), index=fit["index"])
    hard_daily = hard.reindex(vw.index, method="ffill")
    train_mask = vw.index <= TRAIN_END
    rf_train = float(rf.loc[train_mask].mean())

    emit("Smoothed full-sample state path from the frozen Stage-1 model; in-state policies fitted "
         "on **training only** and applied unchanged to validation. Identical calendar, "
         "one-trading-day lag, 10 bp cost, long-only simplex, exposure in [0,1].")
    emit()
    emit(f"Refit: restarts {cfg['stage1']['restarts']}, best seed {fit['best_seed']}, training "
         f"log-likelihood {fit['loglik']:.4f}, state-ordered training realized variance "
         f"{np.round(fit['state_rv_ordered'], 10).tolist()}.")
    emit()
    emit(f"Smoothed validation occupancy: "
         f"{hard[hard.index > TRAIN_END].value_counts().sort_index().to_dict()}")
    emit()

    # ---- in-state and unconditional moment estimation, training only ----
    state_days = {s: vw.index[(hard_daily == s) & train_mask] for s in range(3)}
    moments = {}
    for s, days in state_days.items():
        if len(days) < 30:
            continue
        r = vw.loc[days].to_numpy()
        cov = LedoitWolf().fit(r).covariance_
        cov = (cov + cov.T) / 2
        mu_bs, wshrink = bayes_stein_mean(r, cov)
        moments[s] = {"n": len(days), "cov": cov, "mu_raw": r.mean(axis=0),
                      "mu_bs": mu_bs, "shrink_weight": wshrink}
    r_all = vw.loc[train_mask].to_numpy()
    cov_all = LedoitWolf().fit(r_all).covariance_
    cov_all = (cov_all + cov_all.T) / 2
    mu_all_bs, wshrink_all = bayes_stein_mean(r_all, cov_all)
    uncond = {"n": len(r_all), "cov": cov_all, "mu_raw": r_all.mean(axis=0),
              "mu_bs": mu_all_bs, "shrink_weight": wshrink_all}

    # ---- in-state mean vectors, with dispersion test ----
    emit("### In-state mean daily returns fitted on training (decimal)")
    emit()
    mtab = pd.DataFrame({f"state_{s}_raw": moments[s]["mu_raw"] for s in sorted(moments)},
                        index=INDUSTRIES)
    for s in sorted(moments):
        mtab[f"state_{s}_bayes_stein"] = moments[s]["mu_bs"]
    mtab["unconditional_raw"] = uncond["mu_raw"]
    mtab.index.name = "industry"
    table(mtab, "{:.8f}")
    emit(f"Bayes–Stein shrinkage weight toward the minimum-variance mean (1.0 = complete "
         f"shrinkage, no regime information survives in the means): "
         + ", ".join(f"state {s} = {moments[s]['shrink_weight']:.4f}" for s in sorted(moments))
         + f", unconditional = {wshrink_all:.4f}.")
    emit()

    book = vw.mean(axis=1)
    rows = []
    for s in sorted(moments):
        b = book.loc[state_days[s]]
        rows.append({"state": f"state_{s}", "n_days": len(b), "mean_daily": float(b.mean()),
                     "std_error": float(b.std(ddof=1) / np.sqrt(len(b))),
                     "annualized_mean": float(b.mean() * 252)})
    bt = pd.DataFrame(rows).set_index("state")
    emit("Equal-weighted book mean return by state, training:")
    emit()
    table(bt, "{:.8f}")
    try:
        from scipy.stats import f_oneway, kruskal
        groups = [book.loc[state_days[s]].to_numpy() for s in sorted(moments)]
        F, pF = f_oneway(*groups)
        H, pH = kruskal(*groups)
        emit(f"One-way ANOVA on the book's daily return across states: F = {F:.4f}, p = {pF:.4f}. "
             f"Kruskal–Wallis: H = {H:.4f}, p = {pH:.4f}.")
    except Exception as exc:
        emit(f"Dispersion test unavailable: {type(exc).__name__}: {exc}")
    emit()

    # ---- policy builders ----
    def policy_gmv(m):
        w = long_only_gmv(m["cov"])
        ann = float(np.sqrt(252 * w @ m["cov"] @ w))
        return w, float(np.clip(target / max(ann, 1e-12), 0, 1))

    def policy_mv(m):
        w = mean_variance(m["mu_bs"], m["cov"], gamma=gamma)
        var = float(w @ m["cov"] @ w)
        e = (float(w @ m["mu_bs"]) - rf_train) / max(gamma * var, 1e-18)
        return w, float(np.clip(e, 0, 1))

    def policy_sharpe(m):
        w = max_sharpe(m["mu_bs"], m["cov"], rf=rf_train)
        e = 1.0 if float(w @ m["mu_bs"]) > rf_train else 0.0
        return w, e

    variants = {"O1_gmv_voltarget": policy_gmv,
                "O2_mean_variance_gamma5": policy_mv,
                "O3_max_sharpe": policy_sharpe}

    results, policy_rows = [], []
    for name, builder in variants.items():
        try:
            pol = {s: builder(moments[s]) for s in sorted(moments)}
        except Exception as exc:
            emit(f"**{name}: in-state policy construction failed** — "
                 f"{type(exc).__name__}: {exc}")
            continue
        ref_w, ref_e = builder(uncond)
        for s in sorted(pol):
            w, e = pol[s]
            policy_rows.append({"variant": name, "state": s, "train_days": moments[s]["n"],
                                "exposure": e, "max_weight": float(w.max()),
                                "n_weights_above_1pct": int((w > 0.01).sum())})
        policy_rows.append({"variant": name, "state": "reference", "train_days": uncond["n"],
                            "exposure": ref_e, "max_weight": float(ref_w.max()),
                            "n_weights_above_1pct": int((ref_w > 0.01).sum())})

        def oracle_fn(d, signal, window, _pol=pol):
            v = hard_daily.loc[d]
            if pd.isna(v) or int(v) not in _pol:
                return None, None
            return _pol[int(v)]

        def ref_fn(d, signal, window, _w=ref_w, _e=ref_e):
            return _w, _e

        for cr, tag in ((cost, "net"), (0.0, "gross")):
            m1, _ = _simulate(vw, rf, decisions, oracle_fn, cr, f"{name} oracle [{tag}]")
            m2, _ = _simulate(vw, rf, decisions, ref_fn, cr, f"{name} reference [{tag}]")
            m1["variant"], m1["role"], m1["basis"] = name, "oracle", tag
            m2["variant"], m2["role"], m2["basis"] = name, "reference", tag
            results.append(m1)
            results.append(m2)

    emit("### In-state policy table")
    emit()
    table(pd.DataFrame(policy_rows).set_index("variant"))

    emit("### Full results")
    emit()
    res = pd.DataFrame(results)
    show = res.set_index("strategy")[["terminal_wealth", "cagr", "ann_vol",
                                      "sharpe_excess_of_rf", "max_drawdown",
                                      "ann_two_way_turnover"]]
    table(show)

    emit("### Oracle minus reference — the headline")
    emit()
    rows = []
    for name in variants:
        sub = res[res["variant"] == name]
        for tag in ("gross", "net"):
            o = sub[(sub["role"] == "oracle") & (sub["basis"] == tag)]
            r = sub[(sub["role"] == "reference") & (sub["basis"] == tag)]
            if len(o) and len(r):
                rows.append({"variant": name, "basis": tag,
                             "oracle_cagr": float(o["cagr"].iloc[0]),
                             "reference_cagr": float(r["cagr"].iloc[0]),
                             "advantage_ann_return": float(o["cagr"].iloc[0] - r["cagr"].iloc[0]),
                             "advantage_pp": float((o["cagr"].iloc[0] - r["cagr"].iloc[0]) * 100),
                             "oracle_sharpe": float(o["sharpe_excess_of_rf"].iloc[0]),
                             "reference_sharpe": float(r["sharpe_excess_of_rf"].iloc[0])})
    adv = pd.DataFrame(rows)
    adv.index = adv["variant"] + " [" + adv["basis"] + "]"
    adv.index.name = "variant"
    table(adv[["oracle_cagr", "reference_cagr", "advantage_ann_return", "advantage_pp",
               "oracle_sharpe", "reference_sharpe"]])

    emit("> **Reading rule.** Each oracle is compared only against its own matched reference — "
         "same objective, same estimator, unconditional rather than state-conditional — so "
         "oracle-minus-reference isolates regime knowledge and nothing else. Cross-variant "
         "comparison of the *levels* is not meaningful because the objectives differ.")
    emit()
    emit("> **O3 exposure reading, flagged.** The work order specifies \"exposure free in [0,1]\" "
         "without an objective. Adding cash does not change a Sharpe ratio, so the free optimum "
         "is bang-bang: exposure 1 when the in-state expected excess return is positive, 0 "
         "otherwise. That is what is implemented. A different reading would change O3's level but "
         "not the oracle-minus-reference sign.")


# ============================================================================
# B.2 / B.3 / B.4 / B.5 / B.8
# ============================================================================

def describe_block(name, block, base, y_event, fit, horizon_names):
    """Common battery: probe R^2 by horizon, PCA, primary metric."""
    probe = probe_r2(base.reindex(block.index), block, "f1")
    probe["horizon"] = [c.split("_")[1] for c in probe.index]
    byh = probe.groupby("horizon").mean(numeric_only=True)
    shares = block_pca_shares(block)
    ll_base = logloss_probe(base.reindex(block.index), None, y_event.reindex(block.index))
    ll_both = logloss_probe(base.reindex(block.index), block, y_event.reindex(block.index))
    return {"name": name, "width": block.shape[1],
            "probe_by_horizon": byh, "pca_shares": shares,
            "pc1_2": float(np.sum(shares[:2])), "pc1_3": float(np.sum(shares[:3])),
            "ridge_ll_base": ll_base["ridge_val_log_loss"],
            "ridge_ll_both": ll_both["ridge_val_log_loss"],
            "ridge_ll_reduction": ll_base["ridge_val_log_loss"] - ll_both["ridge_val_log_loss"],
            "gbm_ll_base": ll_base["gbm_val_log_loss"],
            "gbm_ll_both": ll_both["gbm_val_log_loss"],
            "gbm_ll_reduction": ll_base["gbm_val_log_loss"] - ll_both["gbm_val_log_loss"],
            "n_val": ll_base["n_val"]}


def run_b2(ctx):
    cfg, vw = ctx["cfg"], ctx["vw"]
    fit = ctx["fit_macro"]
    base = ctx["f1_scaled"]
    y_event = ctx["y_event"]
    emit("Stage 1 refitted on `ff_market` weekly, three states, with the three lagged macro "
         "covariates added to the **emission** vector and retained in the transitions. Same "
         "training-only scaling, same restarts, same ordering by training "
         "responsibility-weighted realized variance.")
    emit()
    emit(f"Emission dimension: {ctx['fit_base']['n_emissions']} (baseline) → "
         f"{fit['n_emissions']} (macro-in-emissions). Best seed {fit['best_seed']}, "
         f"training log-likelihood {fit['loglik']:.4f} "
         f"(baseline {ctx['fit_base']['loglik']:.4f} — **not comparable**, different emission "
         "dimension means a different likelihood scale).")
    emit()

    block = treatment_block(fit, ["current", "h1", "h2"])
    d = describe_block("macro-emission T1", block, base, y_event, fit, ["current", "h1", "h2"])
    emit("### Redundancy probe on the new nine channels")
    emit()
    table(d["probe_by_horizon"])
    emit(f"PCA variance shares: PC1 {d['pca_shares'][0]:.4f}, PC1–2 {d['pc1_2']:.4f}, "
         f"PC1–3 {d['pc1_3']:.4f}.")
    emit()

    emit("### Correlation summary of the nine channels (validation)")
    emit()
    _, va = split_masks(block.index)
    corr = block.loc[va].corr().to_numpy()
    off = corr[np.triu_indices_from(corr, 1)]
    emit(f"Maximum off-diagonal |correlation| {np.abs(off).max():.4f}; "
         f"mean |correlation| {np.abs(off).mean():.4f}; "
         f"count above 0.99: {int((np.abs(off) > 0.99).sum())} of {len(off)} pairs.")
    emit()

    emit("### State validity")
    emit()
    for label, f in (("baseline", ctx["fit_base"]), ("macro-in-emissions", fit)):
        sd = state_diagnostics(f)
        emit(f"- **{label}**: occupancy {sd['occupancy']} (min {sd['occupancy_min']:.4f}), "
             f"mean sojourn {sd['mean_sojourn']:.2f} decision periods, adjacent "
             f"expected-variance separation ratios {sd['separation_ratios']} "
             f"(min {sd['separation_min']:.4f}).")
    emit()

    emit("> **Interpretive consequence, for the paper.** With macro in both the emissions and the "
         "transitions, and macro absent from the Stage-2 observation, the treatment becomes the "
         "sole route by which macroeconomic information reaches the agent. H2 then measures the "
         "value of a regime model as a *macro-plus-market compression pipeline*, not the value of "
         "latent state structure alone. That is a legitimate claim and arguably a more interesting "
         "one, but it is a different claim from the one `RL v7.docx` makes, and the abstract, "
         "introduction and hypothesis statement would all need rewriting to match it.")
    return d


def run_b3(ctx):
    base, y_event = ctx["f1_scaled"], ctx["y_event"]
    out = {}
    emit("Predictive probabilities emitted at h1, h2, h4 and h8 completed weeks, for both the "
         "baseline and the macro-emission Stage-1 models.")
    emit()
    for model_label, fit in (("baseline", ctx["fit_base_long"]),
                             ("macro-emission", ctx["fit_macro_long"])):
        emit(f"### {model_label} model")
        emit()
        cur = horizon_frame(fit, 0, "current")
        _, va = split_masks(cur.index)
        argmax_state = cur.loc[va].to_numpy().argmax(axis=1)
        rows = []
        for i, h in enumerate(fit["horizons"], start=1):
            hf = horizon_frame(fit, i, f"h{h}")
            disp = l1_displacement(cur.loc[va], hf.loc[va])
            ev = event_forecast_metrics(fit, i, y_event.reindex(fit["index"]))
            pr = probe_r2(base.reindex(hf.index), hf, "f1")
            row = {"horizon": f"h{h}",
                   "mean_L1_from_current": float(disp.mean()),
                   "L1_state0": float(disp[argmax_state == 0].mean()),
                   "L1_state1": float(disp[argmax_state == 1].mean()),
                   "L1_state2": float(disp[argmax_state == 2].mean()),
                   "probe_ridge_r2": float(pr.iloc[:, 0].mean()),
                   "probe_gbm_r2": float(pr.iloc[:, 1].mean()),
                   "event_brier": ev["brier"], "event_log_loss": ev["log_loss"],
                   "reliability_slope": ev["reliability_slope"]}
            rows.append(row)
        t = pd.DataFrame(rows).set_index("horizon")
        table(t)
        out[model_label] = t

        emit("Candidate treatment blocks:")
        emit()
        blocks = {"T1": ["current", "h1", "h2"],
                  "T2": ["current", "h4", "h8"],
                  "T3": ["current", "h8"]}
        brows = []
        for bname, labels in blocks.items():
            try:
                blk = treatment_block(fit, labels)
            except ValueError:
                continue
            d = describe_block(f"{model_label} {bname}", blk, base, y_event, fit, labels)
            out[f"{model_label}|{bname}"] = d
            brows.append({"block": bname, "width": d["width"],
                          "pc1_2": d["pc1_2"], "pc1_3": d["pc1_3"],
                          "mean_probe_gbm_r2": float(d["probe_by_horizon"].iloc[:, 1].mean()),
                          "ridge_ll_reduction": d["ridge_ll_reduction"],
                          "gbm_ll_reduction": d["gbm_ll_reduction"]})
        table(pd.DataFrame(brows).set_index("block"))
    return out


def run_b4(ctx):
    f1 = ctx["f1_raw"]
    drop = ["market_vol21", "market_vol63", "avg_corr_63", "pc1_share_63"]
    present = [c for c in drop if c in f1.columns]
    reduced = scaled_design(f1.drop(columns=present))
    block = treatment_block(ctx["fit_base"], ["current", "h1", "h2"])
    emit(f"F1 reduced by the four columns that also appear in the Stage-1 emission set: "
         f"`{'`, `'.join(present)}`. Remaining base width {reduced.shape[1]} "
         f"(12 industry `vol21` plus `market_drawdown`).")
    emit()
    full = probe_r2(ctx["f1_scaled"].reindex(block.index), block, "full")
    red = probe_r2(reduced.reindex(block.index), block, "reduced")
    both = full.join(red)
    both["horizon"] = [c.split("_")[1] for c in both.index]
    byh = both.groupby("horizon").mean(numeric_only=True)
    byh["ridge_delta"] = byh["reduced_ridge_val_r2"] - byh["full_ridge_val_r2"]
    byh["gbm_delta"] = byh["reduced_gbm_val_r2"] - byh["full_gbm_val_r2"]
    table(byh)

    tr, va = split_masks(block.index)
    state = pd.Series(block.iloc[:, :3].to_numpy().argmax(axis=1), index=block.index)
    rows = []
    for label, X in (("full F1 (17 dims)", ctx["f1_scaled"].reindex(block.index)),
                     ("reduced F1 (13 dims)", reduced.reindex(block.index))):
        ok = X.notna().all(axis=1)
        m = HistGradientBoostingClassifier(random_state=0).fit(X[tr & ok], state[tr & ok])
        proba = m.predict_proba(X[va & ok])
        stress = (state[va & ok] == 2).astype(int)
        auc = roc_auc_score(stress, proba[:, list(m.classes_).index(2)]) if stress.nunique() == 2 else np.nan
        rows.append({"base": label, "val_accuracy": m.score(X[va & ok], state[va & ok]),
                     "val_auc_stress_vs_rest": auc})
    table(pd.DataFrame(rows).set_index("base"))
    emit("> **Diagnostic only.** These four features stay in F1 for production. Removing them "
         "would cripple R0 and reintroduce exactly the withheld-information confound the design "
         "exists to avoid. The purpose is to know how much of the Round A redundancy is "
         "arithmetic overlap rather than an economic finding.")


def vector_scale_fit(p_train: np.ndarray, labels: np.ndarray):
    """Multinomial vector scaling: per-state temperature a_k and intercept b_k."""
    lp = np.log(np.clip(p_train, 1e-12, 1.0))
    Y = np.eye(3)[labels.astype(int)]

    def nll(theta):
        a, b = theta[:3], theta[3:]
        z = lp * a + b
        z = z - z.max(axis=1, keepdims=True)
        return float(-np.sum(Y * (z - np.log(np.exp(z).sum(axis=1, keepdims=True)))))
    res = minimize(nll, np.r_[np.ones(3), np.zeros(3)], method="L-BFGS-B",
                   options={"maxiter": 500})
    return res.x


def vector_scale_apply(p: np.ndarray, theta: np.ndarray) -> np.ndarray:
    a, b = theta[:3], theta[3:]
    z = np.log(np.clip(p, 1e-12, 1.0)) * a + b
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def run_b5(ctx):
    base, y_event = ctx["f1_scaled"], ctx["y_event"]
    emit("Multinomial vector scaling (per-state temperature `a_k` and intercept `b_k`) fitted on "
         "**training only**, applied causally to validation. Training labels are the argmax of the "
         "smoothed training posterior — the best in-sample estimate of the latent state. One map "
         "is fitted per emitted horizon.")
    emit()
    emit("> **Flagged.** The latent state has no observable label, so a multinomial calibration "
         "must be fitted against *something*. Using the smoothed training posterior is "
         "self-consistency calibration, not calibration against ground truth. The observable "
         "check is the event Brier column, which uses realized stress and is not self-referential.")
    emit()
    rows = []
    for model_label, fit in (("T1 control (baseline)", ctx["fit_base_long"]),
                             ("macro-emission", ctx["fit_macro_long"])):
        tr = fit["is_train"]
        labels = fit["smoothed"][tr].argmax(axis=1)
        names = ["current"] + [f"h{h}" for h in fit["horizons"]]
        for i, nm in enumerate(names):
            p = fit["terms"][:, i, :]
            theta = vector_scale_fit(p[tr], labels)
            q = vector_scale_apply(p, theta)
            for tag, arr in (("before", p), ("after", q)):
                va = ~tr
                ent = -(arr * np.log(np.clip(arr, 1e-15, 1))).sum(axis=1) / np.log(3)
                shadow = dict(fit)
                shadow["terms"] = fit["terms"].copy()
                shadow["terms"][:, i, :] = arr
                ev = event_forecast_metrics(shadow, i, y_event.reindex(fit["index"]))
                blk = pd.DataFrame(arr, index=fit["index"],
                                   columns=[f"p_{nm}_{s}" for s in STATES])
                pr = probe_r2(base.reindex(blk.index), blk, "f1")
                rows.append({"model": model_label, "horizon": nm, "state": tag,
                             "reliability_slope": ev["reliability_slope"],
                             "reliability_intercept": ev["reliability_intercept"],
                             "mean_normalized_entropy": float(ent[va].mean()),
                             "frac_max_ge_0.999": float((arr[va].max(axis=1) >= 0.999).mean()),
                             "probe_gbm_r2": float(pr.iloc[:, 1].mean()),
                             "event_brier": ev["brier"]})
    t = pd.DataFrame(rows)
    t.index = t["model"] + " " + t["horizon"] + " [" + t["state"] + "]"
    t.index.name = "model/horizon"
    table(t[["reliability_slope", "reliability_intercept", "mean_normalized_entropy",
             "frac_max_ge_0.999", "probe_gbm_r2", "event_brier"]])
    emit("Adoption rule from the work order: calibration is a strict improvement if it lowers "
         "forward-channel probe R² **without** raising event Brier. Compare the `[before]` and "
         "`[after]` rows pairwise.")


def run_b6(ctx):
    cfg, vw, market, macro = ctx["cfg"], ctx["vw"], ctx["market"], ctx["macro"]
    emit("Transition block refitted **unpenalized** (`beta_l2 = 0`) on training, against a "
         "homogeneous-transition restriction fitted the same way. The restriction is imposed by "
         "supplying a zero covariate matrix, which makes the transition logits constant.")
    emit()
    full = stage1_fit(market, vw, macro, cfg, [1, 2], beta_l2=0.0, homogeneous=False)
    rest = stage1_fit(market, vw, macro, cfg, [1, 2], beta_l2=0.0, homogeneous=True)
    k = 3
    p = len(MACRO_COLUMNS)
    df = k * (k - 1) * p
    lr = 2.0 * (full["loglik"] - rest["loglik"])
    from scipy.stats import chi2
    pval = float(chi2.sf(lr, df)) if lr > 0 else 1.0
    emit(f"- Unpenalized TVTP training log-likelihood: **{full['loglik']:.4f}** (best seed {full['best_seed']})")
    emit(f"- Homogeneous restriction training log-likelihood: **{rest['loglik']:.4f}** (best seed {rest['best_seed']})")
    emit(f"- Likelihood-ratio statistic: **{lr:.4f}** on **{df}** degrees of freedom")
    emit(f"- p-value: **{pval:.6g}**")
    emit()
    if lr < 0:
        emit("> **Warning.** The restricted model attained a higher likelihood than the "
             "unrestricted one. That is an EM local-optimum artifact, not a valid test result. "
             "The LR statistic above must not be reported.")
        emit()

    emit("### Fitted transition coefficients, unpenalized")
    emit()
    m = full["model"]
    rows = []
    for i in range(k):
        for j in range(k):
            for q, cov_name in enumerate(MACRO_COLUMNS):
                rows.append({"from_state": i, "to_state": j, "covariate": cov_name,
                             "coefficient": float(m.b[i, j, q])})
    ctab = pd.DataFrame(rows)
    ctab.index = ("i" + ctab["from_state"].astype(str) + "->j" + ctab["to_state"].astype(str)
                  + " " + ctab["covariate"])
    ctab.index.name = "transition/covariate"
    table(ctab[["coefficient"]], "{:.6f}")
    emit("Class 0 is the softmax reference, so the `to_state = 0` rows are identically zero by "
         "construction and carry no information.")
    emit()
    emit("> **Standard errors are not reported.** The transition block is estimated inside EM by "
         "a weighted multinomial logit on soft transition counts. An inverse-Hessian standard "
         "error from that M-step would be conditional on the E-step responsibilities and would "
         "understate uncertainty about the latent path, so it would be misleading rather than "
         "conservative. The likelihood-ratio test above is the defensible inferential statement, "
         "because both models are fitted to convergence by EM on the same data with the same "
         "emission specification. If the analysis chat wants coefficient-level inference, the "
         "correct route is a parametric bootstrap over simulated state paths, which is a "
         "materially larger job than this round's time box allows.")
    return {"lr": lr, "df": df, "p": pval, "full_ll": full["loglik"], "rest_ll": rest["loglik"]}


def run_b7(ctx):
    cfg, vw, rf = ctx["cfg"], ctx["vw"], ctx["rf"]
    target = cfg["portfolio"]["annual_volatility_target"]
    cost = cfg["portfolio"]["transaction_cost_rate"]
    decisions = decision_calendar(vw.index, "weekly")
    train = vw.index <= TRAIN_END
    market = vw.mean(axis=1)
    recent = np.sqrt(market.pow(2).rolling(21).mean() * 252)
    ref_vol = float(recent.loc[train].dropna().mean())
    cov_static = LedoitWolf().fit(vw.loc[train].to_numpy()).covariance_
    cov_static = (cov_static + cov_static.T) / 2

    emit("One-factor-at-a-time grid, validation only, everything not named held identical: same "
         "universe, weekly calendar, one-trading-day lag, 10 bp cost, long-only, cash at RF. "
         "State-mixture variants use the **weekly** detector (the provisional Stage-1 primary).")
    emit()

    post = ctx["posteriors"]["weekly"]
    current = post.iloc[:, :3].reindex(vw.index, method="ffill")
    h1 = post.iloc[:, 3:6].reindex(vw.index, method="ffill")
    resp = current.loc[train].dropna()
    ret_train = vw.loc[resp.index]
    covs = [shrinkage_covariance(ret_train.to_numpy(), resp.iloc[:, k].to_numpy())[0]
            for k in range(3)]

    def make(kind, overlay, cap):
        def fn(d, signal, window):
            if kind == "static":
                cov = cov_static
            else:
                src = current if kind == "current" else h1
                p = src.loc[signal].to_numpy()
                if not np.isfinite(p).all():
                    return None, None
                p = np.clip(p, 0, None)
                p = p / p.sum()
                cov = sum(float(p[k]) * covs[k] for k in range(3))
            if overlay:
                if not np.isfinite(recent.loc[signal]):
                    return None, None
                cov = cov * (float(recent.loc[signal]) / ref_vol) ** 2
            w = gmv_capped(cov, cap)
            if not overlay:
                return w, 1.0
            ann = float(np.sqrt(252 * w @ cov @ w))
            return w, float(np.clip(target / max(ann, 1e-12), 0, 1))
        return fn

    grid = {"V1 static / no overlay / uncapped": ("static", False, 1.0),
            "V2 static / 10% target / uncapped": ("static", True, 1.0),
            "V3 static / 10% target / cap 20%": ("static", True, 0.20),
            "V4 mixture p_current / 10% target / uncapped": ("current", True, 1.0),
            "V5 mixture h1 (current C1) / 10% target / uncapped": ("h1", True, 1.0),
            "V6 mixture h1 / 10% target / cap 20%": ("h1", True, 0.20)}

    rows, wrows = [], []
    for label, (kind, overlay, cap) in grid.items():
        fn = make(kind, overlay, cap)
        for cr, tag in ((cost, "net"), (0.0, "gross")):
            m, series = _simulate(vw, rf, decisions, fn, cr, f"{label} [{tag}]")
            r = series.loc[series.index > TRAIN_END].to_numpy()
            m["cvar_05"] = float(np.mean(r[r <= np.quantile(r, 0.05)]))
            rows.append(m)
        # weight distribution, recomputed on validation decision dates only
        mx = []
        for d in decisions:
            if d <= TRAIN_END or d not in vw.index:
                continue
            i = vw.index.get_loc(d)
            if i == 0:
                continue
            w, e = fn(d, vw.index[i - 1], None)
            if w is not None:
                mx.append(w.max())
        if mx:
            wrows.append({"variant": label, "median_max_weight": float(np.median(mx)),
                          "p95_max_weight": float(np.quantile(mx, 0.95)),
                          "max_max_weight": float(np.max(mx)),
                          "n_decisions": len(mx)})

    res = pd.DataFrame(rows).set_index("strategy")
    table(res[["terminal_wealth", "cagr", "ann_vol", "sharpe_excess_of_rf", "max_drawdown",
               "cvar_05", "ann_two_way_turnover"]])

    emit("### Maximum-weight distribution on validation decisions")
    emit()
    table(pd.DataFrame(wrows).set_index("variant"))

    emit("### The four isolating contrasts (net, Sharpe excess of RF)")
    emit()
    def sharpe(label, tag="net"):
        key = f"{label} [{tag}]"
        return float(res.loc[key, "sharpe_excess_of_rf"]) if key in res.index else np.nan
    names = list(grid)
    pairs = [("V1→V2  isolates the volatility overlay", names[0], names[1]),
             ("V2→V3  isolates the concentration cap", names[1], names[2]),
             ("V2→V5  isolates regime conditioning", names[1], names[4]),
             ("V3→V6  regime conditioning once capped", names[2], names[5]),
             ("V4→V5  isolates current vs h1 posterior", names[3], names[4])]
    crows = []
    for desc, a, b in pairs:
        for tag in ("gross", "net"):
            crows.append({"contrast": f"{desc} [{tag}]", "from": sharpe(a, tag),
                          "to": sharpe(b, tag), "delta": sharpe(b, tag) - sharpe(a, tag)})
    table(pd.DataFrame(crows).set_index("contrast"))


def run_b8(ctx, b2, b3):
    emit("Ranking of every treatment candidate against the prespecified primary metric: the "
         "**reduction in validation log-loss** for the next-period stress indicator when the "
         "candidate's channels are added to F1 base. Larger is better; negative is disqualifying.")
    emit()
    rows = []
    if b2 is not None:
        rows.append(b2)
    if b3:
        for k, v in b3.items():
            if isinstance(v, dict) and "ridge_ll_reduction" in v:
                rows.append(v)
    if not rows:
        emit("No candidate results available — B.2 and B.3 both failed.")
        return
    t = pd.DataFrame([{"candidate": r["name"], "width": r["width"],
                       "ridge_ll_reduction": r["ridge_ll_reduction"],
                       "gbm_ll_reduction": r["gbm_ll_reduction"],
                       "ridge_ll_base": r["ridge_ll_base"], "ridge_ll_both": r["ridge_ll_both"],
                       "gbm_ll_base": r["gbm_ll_base"], "gbm_ll_both": r["gbm_ll_both"],
                       "pc1_2": r["pc1_2"], "pc1_3": r["pc1_3"],
                       "mean_gbm_probe_r2": float(r["probe_by_horizon"].iloc[:, 1].mean())}
                      for r in rows])
    t = t.sort_values("gbm_ll_reduction", ascending=False).set_index("candidate")
    table(t)
    emit("### Secondary gates")
    emit()
    grows = []
    for label, fit in (("baseline Stage 1", ctx["fit_base"]),
                       ("macro-in-emissions Stage 1", ctx["fit_macro"])):
        sd = state_diagnostics(fit)
        grows.append({"model": label, "min_occupancy": sd["occupancy_min"],
                      "occupancy_gate_5pct": "PASS" if sd["occupancy_min"] >= 0.05 else "FAIL",
                      "min_separation_ratio": sd["separation_min"],
                      "separation_gate_1.5": "PASS" if sd["separation_min"] >= 1.5 else "FAIL",
                      "mean_sojourn": sd["mean_sojourn"],
                      "sojourn_gate_3": "PASS" if sd["mean_sojourn"] >= 3 else "FAIL"})
    table(pd.DataFrame(grows).set_index("model"))
    emit("The fourth gate — post-calibration reliability slope in [0.8, 1.3] — is read from the "
         "B.5 table's `[after]` rows.")


# ============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "ROUND_B_compute_results.md"))
    args = ap.parse_args()
    started = time.perf_counter()

    print("Building context...", flush=True)
    cfg = load_diagnostic_config()
    art = ROOT / cfg["paths"]["artifact_root"]
    d = load_development_data()
    vw = pd.concat([d["vw_train"], d["vw_validation"]])
    factors = pd.concat([d["factors_train"], d["factors_validation"]])
    market, rf = factors["market_total_return"], factors["risk_free_return"]
    if vw.index.max() > HARD_MAX:
        raise AssertionError("panel exceeds the development cutoff")
    macro, _ = load_causal_macro(vw.index)
    f1_raw = build_common_market_features(vw, market)["F1"]
    f1_scaled = scaled_design(f1_raw)
    posteriors = {det: pd.read_parquet(art / f"ff_market__{det}_posterior_term_structure.parquet")
                  for det in ("daily", "weekly")}

    print("Fitting Stage-1 models (4 fits)...", flush=True)
    fit_base = stage1_fit(market, vw, macro, cfg, [1, 2])
    fit_base_long = stage1_fit(market, vw, macro, cfg, [1, 2, 4, 8])
    fit_macro = stage1_fit(market, vw, macro, cfg, [1, 2], macro_in_emissions=True)
    fit_macro_long = stage1_fit(market, vw, macro, cfg, [1, 2, 4, 8], macro_in_emissions=True)

    ctx = {"cfg": cfg, "vw": vw, "rf": rf, "market": market, "macro": macro,
           "f1_raw": f1_raw, "f1_scaled": f1_scaled, "posteriors": posteriors,
           "fit_base": fit_base, "fit_base_long": fit_base_long,
           "fit_macro": fit_macro, "fit_macro_long": fit_macro_long}
    y_event, rv_book, thresh = build_event_targets(fit_base, vw, cfg)
    ctx["y_event"] = y_event
    print("Context ready.", flush=True)

    emit("# ROUND B — compute results")
    emit()
    emit("Generated by `scripts/wo_round_b_diagnostics.py`. Development-only: no date after "
         "2018-12-31 is read, no RL is run, torch is never imported.")
    emit()
    emit(f"- Repository root: `{ROOT}`")
    emit(f"- VW panel: {vw.index.min().date()} .. {vw.index.max().date()} ({len(vw)} rows)")
    emit(f"- Stage-1 weekly observations: {len(fit_base['index'])} "
         f"({int(fit_base['is_train'].sum())} train / {int((~fit_base['is_train']).sum())} validation)")
    emit(f"- Primary-metric target: next-week stress on the equal-weighted 12-industry book, "
         f"training 80th-percentile realized-variance threshold = {thresh:.10f}")
    emit(f"- numpy {np.__version__}, pandas {pd.__version__}")
    import sklearn
    emit(f"- scikit-learn {sklearn.__version__}")
    emit()

    emit("## B.8 selection criterion, transcribed before any result")
    emit()
    emit("> **Primary metric — incremental predictive value over the agent's own features.** For "
         "each candidate treatment block, fit a fixed probe (ridge α = 1.0, and separately "
         "`HistGradientBoostingClassifier` at defaults, neither tuned) on the **training** "
         "partition to predict the **next-period** stress indicator (top-quintile realized "
         "volatility of the portfolio return, threshold fitted on training). Score on "
         "**validation**. Compute validation log-loss for (i) F1 base alone and (ii) F1 base plus "
         "the candidate's channels. **The primary metric is the reduction in validation log-loss "
         "from adding the channels.** Larger reduction is better. A candidate that increases "
         "validation log-loss is disqualified.")
    emit(">")
    emit("> **Secondary gates — all must pass:** every state occupied on at least 5% of validation "
         "decision periods; expected-variance separation ratio between adjacent states ≥ 1.5; no "
         "state with mean sojourn duration below 3 decision periods; post-calibration reliability "
         "slope in [0.8, 1.3].")
    emit(">")
    emit("> **Tie-break:** predictive Brier at the longest emitted horizon.")
    emit(">")
    emit("> **Forbidden as a selection input:** any portfolio performance metric, C1 − C0, "
         "anything derived from R0 or R1, and anything computed on data after 2018-12-31.")
    emit()
    emit("**Compliance statement.** No portfolio performance metric was used to rank any "
         "treatment candidate. B.1 and B.7 produce Sharpe ratios; those sections answer the "
         "oracle-ceiling and conventional-pair questions and are reported separately from the "
         "B.8 ranking, which uses only log-loss and the state-validity gates.")
    emit()

    section("B.1", "Corrected oracle ceiling")(run_b1, ctx)
    b2 = section("B.2", "Macro in the emissions")(run_b2, ctx)
    b3 = section("B.3", "Longer forecast horizons")(run_b3, ctx)
    section("B.4", "Overlap-controlled redundancy probe")(run_b4, ctx)
    section("B.5", "Calibration, applied")(run_b5, ctx)
    section("B.6", "TVTP significance without the L2 penalty")(run_b6, ctx)
    section("B.7", "Conventional one-factor-at-a-time")(run_b7, ctx)
    section("B.8", "Candidate ranking against the primary metric")(run_b8, ctx, b2, b3)

    total = time.perf_counter() - started
    emit("## Runtime summary")
    emit()
    emit("| section | seconds |")
    emit("|---|---|")
    for k, v in TIMINGS.items():
        emit(f"| {k} | {v:.2f} |")
    emit(f"| **total** | **{total:.2f}** |")
    emit()

    Path(args.out).write_text("\n".join(REPORT), encoding="utf-8")
    print(f"\nWrote {args.out}  ({total:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
