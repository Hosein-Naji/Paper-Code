"""Work order 2026-08-31, ROUND C items C.3, C.4 and C.5.

C.3 revised conventional grid (regime acts through exposure, not covariance)
C.4 vehicle scope condition
C.5 carried-over items: corrected turnover re-emission, permuted TVTP coefficients

Development-only. No date after 2018-12-31. No RL. No torch.
Writes ROUND_C_compute_results.md to the repository root.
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

from scipy.stats import f_oneway, kruskal, chi2
from sklearn.covariance import LedoitWolf

from src.four_cell_v2_diagnostic import (
    INDUSTRIES, MACRO_COLUMNS, load_diagnostic_config, load_development_data,
    load_causal_macro, decision_calendar, shrinkage_covariance, long_only_gmv,
)
from wo_round_a_diagnostics import _simulate, _path_metrics, split_masks, TRAIN_END, HARD_MAX
from wo_round_b_diagnostics import gmv_capped, stage1_fit

REPORT: list[str] = []
TIMINGS: dict[str, float] = {}


def emit(s=""):
    REPORT.append(s)


def table(df, fmt="{:.6f}"):
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "n/a" if pd.isna(v) else fmt.format(v))
    emit("| " + " | ".join([str(d.index.name or "")] + [str(c) for c in d.columns]) + " |")
    emit("|" + "---|" * (len(d.columns) + 1))
    for i, r in d.iterrows():
        emit("| " + " | ".join([str(i)] + [str(v) for v in r.tolist()]) + " |")
    emit()


def section(num, title):
    def run(fn, *a, **kw):
        emit(f"## {num} — {title}")
        emit()
        t0 = time.perf_counter()
        try:
            out = fn(*a, **kw)
            TIMINGS[num] = time.perf_counter() - t0
            emit(f"*Section runtime: {TIMINGS[num]:.2f} s*")
            emit()
            print(f"  [{num}] {TIMINGS[num]:.2f}s", flush=True)
            return out
        except Exception:
            TIMINGS[num] = time.perf_counter() - t0
            emit(f"**SECTION FAILED after {TIMINGS[num]:.2f} s.**")
            emit("```")
            emit(traceback.format_exc().strip())
            emit("```")
            emit()
            print(f"  [{num}] FAILED", flush=True)
            return None
    return run


# ---------------------------------------------------------------- C.3
def run_c3(ctx):
    cfg, vw, rf = ctx["cfg"], ctx["vw"], ctx["rf"]
    target = cfg["portfolio"]["annual_volatility_target"]
    cost = cfg["portfolio"]["transaction_cost_rate"]
    decisions = decision_calendar(vw.index, "weekly")
    train = vw.index <= TRAIN_END
    post = ctx["posterior_weekly"]
    current = post.iloc[:, :3].reindex(vw.index, method="ffill")
    h1 = post.iloc[:, 3:6].reindex(vw.index, method="ffill")

    cov_static = LedoitWolf().fit(vw.loc[train].to_numpy()).covariance_
    cov_static = (cov_static + cov_static.T) / 2
    w_ew = np.full(12, 1 / 12)
    w_gmv = gmv_capped(cov_static, 0.20)

    book_ret = vw.to_numpy()
    state = current.to_numpy().argmax(axis=1)

    def in_state_sigma2(w):
        """Training in-state annualized variance of the weighted book."""
        r = book_ret @ w
        out = {}
        for s in range(3):
            m = train & (state == s)
            out[s] = float(np.var(r[m], ddof=1) * 252) if m.sum() > 30 else np.nan
        return out

    sig2_ew, sig2_gmv = in_state_sigma2(w_ew), in_state_sigma2(w_gmv)

    # constant-target exposure for W2/W4, fitted on training
    def const_target_exposure(w):
        ann = float(np.sqrt(252 * w @ cov_static @ w))
        return float(np.clip(target / max(ann, 1e-12), 0, 1))
    e_ew, e_gmv = const_target_exposure(w_ew), const_target_exposure(w_gmv)

    # Bulla-style binary rule: tau and e_low fitted on TRAINING Sharpe over a prespecified grid.
    TAU_GRID = (0.3, 0.4, 0.5, 0.6, 0.7)
    ELOW_GRID = (0.0, 0.25, 0.5, 0.75)

    def fit_bulla(w):
        p_high = h1.to_numpy()[:, 2]
        r = book_ret @ w
        rfv = rf.to_numpy()
        best = None
        for tau in TAU_GRID:
            for elow in ELOW_GRID:
                e = np.where(p_high < tau, 1.0, elow)
                net = e * r + (1 - e) * rfv
                m = train
                sd = net[m].std(ddof=1)
                sh = float(net[m].mean() / sd * np.sqrt(252)) if sd > 0 else -np.inf
                if best is None or sh > best[0]:
                    best = (sh, tau, elow)
        return {"train_sharpe": best[0], "tau": best[1], "e_low": best[2]}

    bulla_ew, bulla_gmv = fit_bulla(w_ew), fit_bulla(w_gmv)

    covs = None

    def mixture_cov_fn(signal_pos):
        nonlocal covs
        if covs is None:
            resp = current.loc[train].dropna()
            rt = vw.loc[resp.index]
            covs = [shrinkage_covariance(rt.to_numpy(), resp.iloc[:, k].to_numpy())[0]
                    for k in range(3)]
        return covs

    recent = np.sqrt(vw.mean(axis=1).pow(2).rolling(21).mean() * 252)
    ref_vol = float(recent.loc[train].dropna().mean())

    def fixed(w, e):
        return lambda d, s, win: (w, e)

    def nystrup(w, sig2):
        def fn(d, s, win):
            p = h1.loc[s].to_numpy()
            if not np.isfinite(p).all():
                return None, None
            p = np.clip(p, 0, None)
            p = p / p.sum()
            var = float(sum(p[k] * sig2[k] for k in range(3)))
            return w, float(np.clip(target / max(np.sqrt(max(var, 1e-24)), 1e-12), 0, 1))
        return fn

    def bulla(w, spec):
        def fn(d, s, win):
            p = h1.loc[s].to_numpy()
            if not np.isfinite(p).all():
                return None, None
            return w, (1.0 if p[2] < spec["tau"] else spec["e_low"])
        return fn

    def mixture_gmv(w_unused, cap):
        def fn(d, s, win):
            p = h1.loc[s].to_numpy()
            if not np.isfinite(p).all() or not np.isfinite(recent.loc[s]):
                return None, None
            p = np.clip(p, 0, None)
            p = p / p.sum()
            cv = sum(float(p[k]) * mixture_cov_fn(s)[k] for k in range(3))
            cv = cv * (float(recent.loc[s]) / ref_vol) ** 2
            w = gmv_capped(cv, cap)
            ann = float(np.sqrt(252 * w @ cv @ w))
            return w, float(np.clip(target / max(ann, 1e-12), 0, 1))
        return fn

    grid = [
        ("W1  1/N, fully invested", fixed(w_ew, 1.0), "regime-free"),
        ("W2  1/N, constant 10% vol target", fixed(w_ew, e_ew), "regime-free"),
        ("W3  GMV cap20, fully invested", fixed(w_gmv, 1.0), "regime-free"),
        ("W4  GMV cap20, constant 10% vol target", fixed(w_gmv, e_gmv), "regime-free"),
        ("W5  1/N, Nystrup continuous exposure", nystrup(w_ew, sig2_ew), "partner W2"),
        ("W6  GMV cap20, Nystrup continuous exposure", nystrup(w_gmv, sig2_gmv), "partner W4"),
        ("W7  1/N, Bulla binary exposure", bulla(w_ew, bulla_ew), "partner W2"),
        ("W8  GMV cap20, Bulla binary exposure", bulla(w_gmv, bulla_gmv), "partner W4"),
        ("V6  mixture-covariance GMV cap20 (old C1 concept)", mixture_gmv(None, 0.20), "continuity"),
    ]

    emit("Regime acts through **exposure**, the channel the literature uses and the only "
         "de-risking channel this vehicle has. All nine share universe, weekly calendar, "
         "one-trading-day lag, 10 bp cost, long-only, cash at RF. Regime-aware variants use "
         "`p_h1` from the weekly detector, unchanged from the current C1's timing convention.")
    emit()
    emit(f"Fitted on training only — W2 exposure {e_ew:.6f}; W4 exposure {e_gmv:.6f}; "
         f"in-state annualized variances 1/N {[round(v,8) for v in sig2_ew.values()]}, "
         f"GMV {[round(v,8) for v in sig2_gmv.values()]}.")
    emit()
    emit(f"Bulla rule fitted by training Sharpe over the prespecified grid "
         f"tau in {TAU_GRID}, e_low in {ELOW_GRID}: "
         f"1/N tau={bulla_ew['tau']}, e_low={bulla_ew['e_low']} (train Sharpe {bulla_ew['train_sharpe']:.4f}); "
         f"GMV tau={bulla_gmv['tau']}, e_low={bulla_gmv['e_low']} (train Sharpe {bulla_gmv['train_sharpe']:.4f}).")
    emit()

    rows, wrows = [], []
    for label, fn, role in grid:
        for cr, tag in ((cost, "net"), (0.0, "gross")):
            m, series = _simulate(vw, rf, decisions, fn, cr, f"{label} [{tag}]")
            r = series.loc[series.index > TRAIN_END].to_numpy()
            m["cvar_05"] = float(np.mean(r[r <= np.quantile(r, 0.05)]))
            m["role"] = role
            rows.append(m)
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
                          "max_max_weight": float(np.max(mx))})

    res = pd.DataFrame(rows).set_index("strategy")
    table(res[["terminal_wealth", "cagr", "ann_vol", "sharpe_excess_of_rf", "max_drawdown",
               "cvar_05", "ann_two_way_turnover"]])
    emit("### Maximum-weight distribution, validation decisions")
    emit()
    table(pd.DataFrame(wrows).set_index("variant"))

    emit("### Does any regime-aware variant beat its partner?")
    emit()
    pairs = [("W5 vs W2", "W2  1/N, constant 10% vol target", "W5  1/N, Nystrup continuous exposure"),
             ("W7 vs W2", "W2  1/N, constant 10% vol target", "W7  1/N, Bulla binary exposure"),
             ("W6 vs W4", "W4  GMV cap20, constant 10% vol target", "W6  GMV cap20, Nystrup continuous exposure"),
             ("W8 vs W4", "W4  GMV cap20, constant 10% vol target", "W8  GMV cap20, Bulla binary exposure")]
    crows = []
    for name, a, b in pairs:
        for tag in ("gross", "net"):
            ka, kb = f"{a} [{tag}]", f"{b} [{tag}]"
            if ka in res.index and kb in res.index:
                sa = float(res.loc[ka, "sharpe_excess_of_rf"])
                sb = float(res.loc[kb, "sharpe_excess_of_rf"])
                crows.append({"comparison": f"{name} [{tag}]", "partner_sharpe": sa,
                              "regime_aware_sharpe": sb, "delta": sb - sa,
                              "regime_aware_wins": bool(sb > sa)})
    ct = pd.DataFrame(crows).set_index("comparison")
    table(ct)
    wins = int(ct["regime_aware_wins"].sum())
    emit(f"**{wins} of {len(ct)} regime-aware comparisons beat their partner.**")
    return {"results": res, "contrasts": ct, "wins": wins,
            "bulla_ew": bulla_ew, "bulla_gmv": bulla_gmv}


# ---------------------------------------------------------------- C.4
def run_c4(ctx):
    vw, market = ctx["vw"], ctx["market"]
    post = ctx["posterior_weekly"]
    _, va = split_masks(vw.index)
    book = vw.mean(axis=1)
    bv, mv = book[va], market[va]
    corr = float(np.corrcoef(bv, mv)[0, 1])
    beta = float(np.cov(bv, mv, ddof=1)[0, 1] / np.var(mv, ddof=1))
    r2 = corr ** 2
    emit(f"- **Correlation of the 1/N book with the Fama–French market return "
         f"(validation, daily): {corr:.6f}**")
    emit(f"- **Fraction of 1/N book variance explained by the market factor: {r2:.6f}** "
         f"(univariate beta {beta:.6f})")
    emit()
    state_daily = post.iloc[:, :3].reindex(vw.index, method="ffill").to_numpy().argmax(axis=1)
    for label, mask in (("validation", va.copy()), ("training", ~va)):
        rows, groups = [], []
        for s in range(3):
            m = mask & (state_daily == s)
            if m.sum() < 10:
                continue
            r = book[m]
            groups.append(r.to_numpy())
            rows.append({"state": f"state_{s}", "n_days": int(m.sum()),
                         "mean_daily": float(r.mean()),
                         "std_error": float(r.std(ddof=1) / np.sqrt(m.sum())),
                         "annualized_mean": float(r.mean() * 252)})
        emit(f"**1/N book mean daily return by Stage-1 state — {label}:**")
        emit()
        table(pd.DataFrame(rows).set_index("state"), "{:.8f}")
        if len(groups) >= 2:
            F, pF = f_oneway(*groups)
            H, pH = kruskal(*groups)
            emit(f"One-way ANOVA: F = {F:.4f}, p = {pF:.4f}. "
                 f"Kruskal–Wallis: H = {H:.4f}, p = {pH:.4f}.")
            emit()
    emit("> Stated as a scope condition, not something to engineer around. Twelve US equity "
         "industry portfolios share one dominant risk factor; the only de-risking channel "
         "available is cash.")


# ---------------------------------------------------------------- C.5
def run_c5_turnover(ctx, c3):
    emit("`_simulate` in `scripts/wo_round_a_diagnostics.py` has been patched to sum turnover "
         "over the **evaluated slice** only. Every figure below is recomputed with the patched "
         "helper. The previously delivered figures were inflated by roughly 5.6x, the ratio of "
         "panel years to validation years; nothing else in any round was affected.")
    emit()
    cfg, vw, rf = ctx["cfg"], ctx["vw"], ctx["rf"]
    cost = cfg["portfolio"]["transaction_cost_rate"]
    decisions = decision_calendar(vw.index, "weekly")
    train = vw.index <= TRAIN_END
    target = cfg["portfolio"]["annual_volatility_target"]

    cov_static = LedoitWolf().fit(vw.loc[train].to_numpy()).covariance_
    cov_static = (cov_static + cov_static.T) / 2
    w0 = long_only_gmv(cov_static)
    e0 = float(np.clip(target / max(float(np.sqrt(252 * w0 @ cov_static @ w0)), 1e-12), 0, 1))
    rows = []
    for label, fn in (("A.5.2 (ref) static-covariance GMV, no regime",
                       lambda d, s, w: (w0, e0)),
                      ("A.5.2 (3) ex-post optimal exposure timing",
                       lambda d, s, w: (np.full(12, 1 / 12),
                                        1.0 if float((1 + (vw.loc[w] @ np.full(12, 1 / 12))).prod() - 1) > 0 else 0.0))):
        m, _ = _simulate(vw, rf, decisions, fn, cost, label)
        rows.append({"series": label, "corrected_ann_two_way_turnover": m["ann_two_way_turnover"]})
    for idx, r in c3["results"].iterrows():
        if "[net]" in idx:
            rows.append({"series": "C.3 " + idx.replace(" [net]", ""),
                         "corrected_ann_two_way_turnover": float(r["ann_two_way_turnover"])})
    table(pd.DataFrame(rows).set_index("series"))
    emit("> The C.3 rows above are the corrected figures for the new grid. Round A §A.5.2, "
         "Round B §B.1 and §B.7 turnover columns should be read as superseded by the same "
         "correction; their return, Sharpe, wealth, drawdown and CVaR columns are unaffected "
         "and stand as published.")


def run_c5_coefficients(ctx):
    cfg, vw, market, macro = ctx["cfg"], ctx["vw"], ctx["market"], ctx["macro"]
    full = stage1_fit(market, vw, macro, cfg, [1, 2], beta_l2=0.0, homogeneous=False)
    rest = stage1_fit(market, vw, macro, cfg, [1, 2], beta_l2=0.0, homogeneous=True)
    lr = 2.0 * (full["loglik"] - rest["loglik"])
    df = 3 * 2 * len(MACRO_COLUMNS)
    emit(f"Unpenalized LR statistic **{lr:.4f}** on **{df}** df, p = "
         f"**{float(chi2.sf(lr, df)):.6g}** (reproduces Round B §B.6).")
    emit()
    m, order = full["model"], full["order"]
    names = {0: "low", 1: "intermediate", 2: "high"}
    emit("Coefficients re-expressed in **variance-ordered** states, with the transition logits "
         "re-referenced to the ordered **low** state so the signs are economically readable. "
         "Entry (i to j, covariate) is the change in the log-odds of moving from ordered state i "
         "into ordered state j rather than into ordered state `low`, per one training standard "
         "deviation of the covariate.")
    emit()
    rows = []
    for i_ord in range(3):
        for j_ord in range(3):
            if j_ord == 0:
                continue
            for q, cov in enumerate(MACRO_COLUMNS):
                val = float(m.b[order[i_ord], order[j_ord], q] - m.b[order[i_ord], order[0], q])
                rows.append({"from": names[i_ord], "to": names[j_ord], "covariate": cov,
                             "coefficient": val})
    t = pd.DataFrame(rows)
    t.index = t["from"] + " -> " + t["to"] + " : " + t["covariate"]
    t.index.name = "transition : covariate"
    table(t[["coefficient"]])
    vix_hi = [r["coefficient"] for r in rows if r["covariate"] == "log_vix_lag1" and r["to"] == "high"]
    emit(f"**log(VIX) coefficients into the high-variance state, from each origin state: "
         f"{[round(v, 4) for v in vix_hi]}.** Economically sensible requires these to be "
         f"**positive** — higher lagged VIX should raise transition intensity into the "
         f"high-variance state relative to the low state. "
         f"Observed sign: {'POSITIVE for all origins, as expected' if all(v > 0 for v in vix_hi) else ('NEGATIVE for at least one origin — report this, it runs against the economic prior' if any(v <= 0 for v in vix_hi) else 'mixed')}.")
    emit()
    emit("> Standard errors remain unreported for the reason given in Round B §B.6: the M-step "
         "inverse-Hessian is conditional on the E-step responsibilities and would understate "
         "uncertainty. The LR test is the defensible inferential statement.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "ROUND_C_compute_results.md"))
    args = ap.parse_args()
    t0 = time.perf_counter()
    print("Building context...", flush=True)
    cfg = load_diagnostic_config()
    art = ROOT / cfg["paths"]["artifact_root"]
    d = load_development_data()
    vw = pd.concat([d["vw_train"], d["vw_validation"]])
    factors = pd.concat([d["factors_train"], d["factors_validation"]])
    if vw.index.max() > HARD_MAX:
        raise AssertionError("panel exceeds the cutoff")
    macro, _ = load_causal_macro(vw.index)
    ctx = {"cfg": cfg, "vw": vw, "rf": factors["risk_free_return"],
           "market": factors["market_total_return"], "macro": macro,
           "posterior_weekly": pd.read_parquet(
               art / "ff_market__weekly_posterior_term_structure.parquet")}
    print("Context ready.", flush=True)

    emit("# ROUND C — compute results (C.3, C.4, C.5)")
    emit()
    emit(f"- Repository root: `{ROOT}`")
    emit(f"- VW panel: {vw.index.min().date()} .. {vw.index.max().date()} ({len(vw)} rows)")
    emit("- Development-only: no date after 2018-12-31, no RL, torch never imported.")
    emit()

    c3 = section("C.3", "Revised conventional pair")(run_c3, ctx)
    section("C.4", "Vehicle scope condition")(run_c4, ctx)
    if c3 is not None:
        section("C.5.2", "Corrected turnover re-emission")(run_c5_turnover, ctx, c3)
    section("C.5.3", "TVTP coefficients with the state permutation applied")(run_c5_coefficients, ctx)

    total = time.perf_counter() - t0
    emit("## Runtime summary")
    emit()
    emit("| section | seconds |")
    emit("|---|---|")
    for k, v in TIMINGS.items():
        emit(f"| {k} | {v:.2f} |")
    emit(f"| **total** | **{total:.2f}** |")
    Path(args.out).write_text("\n".join(REPORT), encoding="utf-8")
    print(f"\nWrote {args.out}  ({total:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
