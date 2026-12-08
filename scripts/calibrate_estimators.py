#!/usr/bin/env python
"""R11 §1/§3 -- re-run the calibration with the ACTUAL confirmatory estimators plugged into the machinery,
on synthetic panels carrying realistic path structure (AR(1) mean + GARCH(1,1) volatility clustering).
Coverage on a synthetic mean says nothing about coverage on a max-drawdown ratio, so each estimator is
calibrated on its own:
  A_full  = Family A full   : mean over (seed,day in U_sw) of d = r_treat - r_none        (seed-paired)
  A_down  = Family A downside: mean of d- = min(r_treat,0) - min(r_none,0)                (per-arm, then diff)
  B_calmar= Family B primary : median over seeds of  Calmar(treat) - Calmar(none)         (shared-block)
  B_cvar  = Family B co-crit : median over seeds of  CVaR5(treat) - CVaR5(none)
Reports per estimator: coverage (null, non-null via MC-true, autocorr null), Holm(4) FWER, interval-width
distribution (median/p95/p99/max/#nonfinite), and bootstrap skewness (symmetric-interval defensibility).
Frozen thresholds (R10 §3): coverage [0.93,0.97], FWER <= 0.06. Calmar remedy ladder: log-Calmar (rung 1).
Synthetic only; no real returns. Vectorised over B for speed.

  python scripts/calibrate_estimators.py [--reps 1000] [--B 600]
"""
import os, sys, json, argparse, time
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
from scipy import stats as _st
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)

NS, ND, BLOCK = 20, 200, 21


def gen(mu, n_seeds, n_days, ar, garch_on, rng, edge=0.0):
    """(n_seeds, n_days) daily SIMPLE returns ~1% scale, AR(1) mean + optional GARCH(1,1) vol clustering.
    `edge` adds a small constant per-day drift to the TREATMENT arm (non-null)."""
    a0, a1, b1 = (2e-5, 0.08, 0.90) if garch_on else (1e-4, 0.0, 0.0)
    h = np.empty((n_days, n_seeds)); e = np.empty((n_days, n_seeds))   # vectorised over seeds (loop over days only)
    h[0] = a0 / max(1 - a1 - b1, 1e-3); e[0] = rng.normal(0, np.sqrt(h[0]))
    for t in range(1, n_days):
        h[t] = a0 + a1 * e[t - 1] ** 2 + b1 * h[t - 1]
        e[t] = rng.normal(0, np.sqrt(h[t]))
    r = np.empty((n_days, n_seeds)); r[0] = mu + edge + e[0]
    for t in range(1, n_days):
        r[t] = mu + edge + ar * (r[t - 1] - mu - edge) + e[t]
    return r.T


def _stat_vec(R, kind):
    """Per-path statistic over the last axis, vectorised. R = simple returns."""
    if kind == 'mean':
        return R.mean(-1)
    if kind == 'down':
        return np.minimum(R, 0.0).mean(-1)
    if kind in ('calmar', 'logcalmar'):
        w = np.cumprod(1.0 + R, axis=-1)
        maxdd = (w / np.maximum.accumulate(w, axis=-1) - 1.0).min(-1)
        cagr = w[..., -1] ** (252.0 / R.shape[-1]) - 1.0
        c = np.where(maxdd < -1e-9, cagr / np.abs(maxdd), np.nan)
        return np.sign(c) * np.log1p(np.abs(c)) if kind == 'logcalmar' else c
    if kind == 'cvar':
        n = max(1, int(np.ceil(0.05 * R.shape[-1])))
        return np.sort(R, axis=-1)[..., :n].mean(-1)
    raise ValueError(kind)


def _agg(kind):
    return (lambda x, ax: x.mean(ax)) if kind in ('mean', 'down') else (lambda x, ax: np.median(x, ax))


def _scale(vals, kind, axis):
    """R12 §0: the between-seed scale used to studentise. It must MATCH the aggregate's robustness so the
    numerator (theta*, from the full seed+block resample) and the denominator reflect a consistent, STABLE
    variance structure. mean/down aggregate by mean -> std (near-normal, matches Family A's clean pass);
    calmar/cvar aggregate by MEDIAN -> robust 1.4826*MAD, which is stable against the block-resampling
    instability of a path statistic (a near-zero MaxDD in a resample blows up a std-based scale, inflating
    t* -> the over-coverage / heavy-width symptoms). MAD~=std for the near-normal mean, so Family A is
    unaffected."""
    if kind in ('mean', 'down'):
        return np.nanstd(vals, axis=axis, ddof=1)
    med = np.nanmedian(vals, axis=axis, keepdims=True)
    return 1.4826 * np.nanmedian(np.abs(vals - med), axis=axis)


def _boot_core(T, N, kind, B, mean_block, rng):
    """Shared studentised resample: returns (theta, se_obs, thstar (B,), tstar_abs (finite)). Outer: resample
    seeds; inner: SHARED stationary block resample of days across both arms; studentise at the seed level with
    the aggregate-matched robust scale (R12 §0)."""
    agg = _agg(kind); ns, nd = T.shape
    obs = _stat_vec(T, kind) - _stat_vec(N, kind)
    theta = float(agg(obs, 0)); se = float(_scale(obs, kind, 0) / np.sqrt(ns))
    si = rng.integers(0, ns, (B, ns)); p = 1.0 / mean_block
    di = np.empty((B, ns, nd), np.int64); di[..., 0] = rng.integers(0, nd, (B, ns))
    newst = rng.integers(0, nd, (B, ns, nd)); cont = rng.random((B, ns, nd)) >= p
    for t in range(1, nd):
        di[..., t] = np.where(cont[..., t], (di[..., t - 1] + 1) % nd, newst[..., t])
    Tb = T[si[:, :, None], di]; Nb = N[si[:, :, None], di]
    dstar = _stat_vec(Tb, kind) - _stat_vec(Nb, kind)
    thstar = agg(dstar, 1); sestar = _scale(dstar, kind, 1) / np.sqrt(ns)
    good = np.isfinite(thstar) & np.isfinite(sestar) & (sestar > 1e-18)
    tstar = np.abs((thstar[good] - theta) / sestar[good])
    return theta, se, thstar, tstar


def boot_ci(T, N, kind, B, mean_block, rng, alpha=0.05):
    theta, se, thstar, tstar = _boot_core(T, N, kind, B, mean_block, rng)
    if len(tstar) < 10 or not np.isfinite(se):
        return theta, np.nan, np.nan, np.nan, thstar[np.isfinite(thstar)]
    q = float(np.percentile(tstar, 100 * (1 - alpha)))
    return theta, theta - se * q, theta + se * q, 2 * se * q, thstar[np.isfinite(thstar)]


def boot_p(T, N, kind, B, mean_block, rng, null):
    """Proper studentised (bootstrap-t) two-sided p-value with the (1+count)/(1+B) correction."""
    theta, se, thstar, tstar = _boot_core(T, N, kind, B, mean_block, rng)
    if se <= 1e-18 or len(tstar) < 10:
        return 1.0
    t_obs = abs((theta - null) / se)
    return float((1 + np.sum(tstar >= t_obs)) / (1 + len(tstar)))


def true_theta(kind, mu, ar, garch_on, edge, rng, reps=1200):
    vals = []
    for _ in range(reps):
        T = gen(mu, NS, ND, ar, garch_on, rng, edge=edge); N = gen(mu, NS, ND, ar, garch_on, rng, edge=0.0)
        agg = _agg(kind); vals.append(float(agg(_stat_vec(T, kind) - _stat_vec(N, kind), 0)))
    return float(np.mean(vals))


def coverage(kind, mu, ar, garch_on, edge, reps, B, base):
    rng = np.random.default_rng(base)
    th0 = 0.0 if edge == 0.0 else true_theta(kind, mu, ar, garch_on, edge, np.random.default_rng(base + 777))
    hit = 0; widths = []; skews = []; ratios = []; ses = []
    for r in range(reps):
        T = gen(mu, NS, ND, ar, garch_on, rng, edge=edge); N = gen(mu, NS, ND, ar, garch_on, rng, edge=0.0)
        theta, se, thstar, tstar = _boot_core(T, N, kind, B, BLOCK, rng)
        thf = thstar[np.isfinite(thstar)]
        if len(tstar) >= 10 and np.isfinite(se) and se > 1e-18 and len(thf) > 20:
            q = float(np.percentile(tstar, 95)); lo, hi = theta - se * q, theta + se * q
            hit += (lo <= th0 <= hi); widths.append(2 * se * q)
            ses.append(se); ratios.append(float(np.std(thf) / se))          # §3: numerator spread / analytic SE
            skews.append(float(_st.skew(thf)))
    widths = np.array(widths)
    return dict(coverage=hit / reps, true_theta=th0, n_finite=len(widths),
                width_med=float(np.median(widths)), width_p95=float(np.percentile(widths, 95)),
                width_p99=float(np.percentile(widths, 99)), width_max=float(widths.max()),
                n_nonfinite=reps - len(widths), skew_med=float(np.median(skews)) if skews else np.nan,
                num_se_ratio=float(np.median(ratios)) if ratios else np.nan,
                median_se=float(np.median(ses)) if ses else np.nan)


def fwer(kind, mu, ar, garch_on, reps, B, base):
    from src.inference import holm_reject
    rng = np.random.default_rng(base); rej = 0
    for r in range(reps):
        pv = [boot_p(gen(mu, NS, ND, ar, garch_on, rng), gen(mu, NS, ND, ar, garch_on, rng), kind, B, BLOCK, rng, 0.0)
              for _ in range(4)]
        rej += bool(holm_reject(pv, 0.05, 4).any())
    return rej / reps


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--reps', type=int, default=1000); ap.add_argument('--B', type=int, default=600)
    a = ap.parse_args(); t0 = time.time()
    print(f"R11 §1 estimator calibration | reps={a.reps} B={a.B} | {NS}x{ND} block {BLOCK} | AR(1)+GARCH paths")
    out = {}
    for kind, label in (('mean', 'A_full'), ('down', 'A_down'), ('calmar', 'B_calmar'), ('cvar', 'B_cvar')):
        print(f"\n=== {label} ({kind}) ===")
        cov_null = coverage(kind, 0.0003, 0.0, True, 0.0, a.reps, a.B, 11)
        cov_non = coverage(kind, 0.0003, 0.0, True, 0.0006, a.reps, a.B, 22)
        cov_ar = coverage(kind, 0.0003, 0.4, True, 0.0, a.reps, a.B, 33)
        fw = fwer(kind, 0.0003, 0.0, True, a.reps, max(400, a.B // 2), 44)
        mde = 2.8016 * cov_null['median_se']   # §2: two-sided 0.05, 80% power ~ (z.975+z.80)*SE, estimator's units
        rec = {'cov_null': cov_null['coverage'], 'cov_nonnull': cov_non['coverage'], 'cov_ar': cov_ar['coverage'],
               'fwer': fw, 'width_med': cov_null['width_med'], 'width_p95': cov_null['width_p95'],
               'width_p99': cov_null['width_p99'], 'width_max': cov_null['width_max'],
               'n_nonfinite': cov_null['n_nonfinite'], 'skew_med': cov_null['skew_med'],
               'num_se_ratio': cov_null['num_se_ratio'], 'MDE_80pct': mde,
               'true_theta_nonnull': cov_non['true_theta']}
        out[label] = rec
        cov_ok = all(0.93 <= rec[k] <= 0.97 for k in ('cov_null', 'cov_nonnull', 'cov_ar'))
        print(f"  coverage null/nonnull/ar = {rec['cov_null']:.3f}/{rec['cov_nonnull']:.3f}/{rec['cov_ar']:.3f}"
              f"  {'PASS' if cov_ok else 'FAIL'}")
        print(f"  FWER = {rec['fwer']:.3f} {'PASS' if rec['fwer'] <= 0.06 else 'FAIL'}")
        print(f"  width med/p95/p99/max = {rec['width_med']:.4g}/{rec['width_p95']:.4g}/{rec['width_p99']:.4g}"
              f"/{rec['width_max']:.4g}  nonfinite={rec['n_nonfinite']}  boot-skew(med)={rec['skew_med']:.3f}")
        print(f"  §3 numerator-spread/analytic-SE ratio = {rec['num_se_ratio']:.3f} (target ~1)"
              f"   §2 MDE@80% = {mde:.4g} ({label} units)")
    os.makedirs('outputs/inference_calibration', exist_ok=True)
    json.dump(out, open('outputs/inference_calibration/estimator_calibration.json', 'w'), indent=2)
    print(f"\ndone ({time.time() - t0:.0f}s) -> outputs/inference_calibration/estimator_calibration.json")


if __name__ == '__main__':
    main()
