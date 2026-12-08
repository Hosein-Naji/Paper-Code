"""Extracted from Final_Project_Code.ipynb (REVISION_PLAN.md Phase 6). Do not edit by hand;
edit the notebook or re-run scripts. Behavior-identical to the verified pipeline."""
# ---- Phase 5 statistical-test functions (each has a synthetic unit test below) ----
import numpy as np
from scipy import stats as sps


def _nw_cov(Y, lags):
    """Newey-West HAC covariance of rows of Y (T x k), Bartlett kernel."""
    T = Y.shape[0]
    Yc = Y - Y.mean(0)
    S = (Yc.T @ Yc) / T
    for l in range(1, lags + 1):
        G = (Yc[l:].T @ Yc[:-l]) / T
        S += (1.0 - l / (lags + 1.0)) * (G + G.T)
    return S


def sharpe_diff_test(ra, rb, lags=None):
    """E2: H0 SR(ra)==SR(rb), paired series. HAC (Newey-West 1987) delta-method test on
    (mu_a,mu_b,gamma_a,gamma_b), SR = mu/sqrt(gamma-mu^2) -- i.e. the Jobson-Korkie (1981) /
    Memmel (2003) statistic made heteroskedasticity-and-autocorrelation robust. This is the
    asymptotic HAC analog of Ledoit-Wolf (2008); the LW studentized circular-block bootstrap is
    provided separately as the block-bootstrap CI (stationary_bootstrap_ci, E3)."""
    ra = np.asarray(ra, float); rb = np.asarray(rb, float)
    assert ra.shape == rb.shape
    T = len(ra)
    if lags is None:
        lags = int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0)))
    mu_a, mu_b = ra.mean(), rb.mean()
    g_a, g_b = (ra ** 2).mean(), (rb ** 2).mean()
    va, vb = g_a - mu_a ** 2, g_b - mu_b ** 2
    sr_a, sr_b = mu_a / np.sqrt(va), mu_b / np.sqrt(vb)
    delta = sr_a - sr_b
    grad = np.array([g_a / va ** 1.5, -g_b / vb ** 1.5,
                     -mu_a / (2 * va ** 1.5), mu_b / (2 * vb ** 1.5)])
    Omega = _nw_cov(np.column_stack([ra, rb, ra ** 2, rb ** 2]), lags)
    var_delta = float(grad @ Omega @ grad) / T
    se = np.sqrt(max(var_delta, 1e-30))
    tstat = delta / se
    return dict(delta=delta, se=se, tstat=tstat,
                pvalue=2 * (1 - sps.norm.cdf(abs(tstat))), sr_a=sr_a, sr_b=sr_b, lags=lags)


def newey_west_tstat(x, lags=None):
    """Newey-West (1987) HAC t-statistic for H0: E[x] = 0 on a single, possibly autocorrelated
    series x_t (e.g. a weekly rank-IC path -- ENHANCEMENT_PLAN F6a/F6b usefulness bars). Bartlett
    kernel via _nw_cov; automatic lag floor(4*(T/100)^(2/9)) if unspecified. lags=0 reduces to the
    plain mean t-stat mean/(pop_std/sqrt(T)); positive autocorrelation inflates the SE (lowers |t|)."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    T = len(x)
    if T < 3:
        return dict(mean=float('nan'), tstat=float('nan'), se=float('nan'), n=T, lags=0, pvalue=float('nan'))
    if lags is None:
        lags = int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0)))
    lrv = float(_nw_cov(x[:, None], lags)[0, 0])          # long-run variance (LRV)
    se = float(np.sqrt(max(lrv / T, 1e-30)))
    m = float(x.mean())
    return dict(mean=m, tstat=m / se, se=se, n=T, lags=int(lags),
                pvalue=2 * (1 - sps.norm.cdf(abs(m / se))))


def stationary_bootstrap_indices(T, mean_block, rng):
    """Politis-Romano geometric blocks; index array length T (wrap-around)."""
    p = 1.0 / mean_block
    idx = np.empty(T, dtype=int)
    i = rng.integers(0, T)
    for t in range(T):
        idx[t] = i
        i = rng.integers(0, T) if rng.random() < p else (i + 1) % T
    return idx


def stationary_bootstrap_ci(data, stat_fn, mean_block=20, B=2000, alpha=0.05, seed=0):
    """E3: stationary block-bootstrap CI for stat_fn(data[idx]); data (T,) or (T,k)."""
    data = np.asarray(data)
    T = data.shape[0]
    rng = np.random.default_rng(seed)
    boot = np.empty(B)
    for b in range(B):
        boot[b] = stat_fn(data[stationary_bootstrap_indices(T, mean_block, rng)])
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return dict(point=float(stat_fn(data)), lo=float(lo), hi=float(hi), se=float(boot.std(ddof=1)))


def transition_did(diff, transition_mask, mean_block=20, B=2000, alpha=0.05, seed=0):
    """E4: DiD = mean(diff|transition) - mean(diff|calm) with block-bootstrap CI."""
    diff = np.asarray(diff, float)
    transition_mask = np.asarray(transition_mask, bool)
    stacked = np.column_stack([diff, transition_mask.astype(float)])

    def _did(arr):
        d, m = arr[:, 0], arr[:, 1] > 0.5
        if m.sum() == 0 or (~m).sum() == 0:
            return np.nan
        return d[m].mean() - d[~m].mean()

    out = stationary_bootstrap_ci(stacked, _did, mean_block, B, alpha, seed)
    out['did'] = out.pop('point')
    out['n_transition'] = int(transition_mask.sum()); out['n_calm'] = int((~transition_mask).sum())
    return out


def brier_multiclass(probs, labels):
    """E6: mean multiclass Brier score. probs (T,K), labels (T,) ints in [0,K)."""
    probs = np.asarray(probs, float)
    onehot = np.eye(probs.shape[1])[np.asarray(labels, int)]
    return float(((probs - onehot) ** 2).sum(1).mean())


def reliability_curve(prob_event, event, n_bins=10):
    """E6: reliability (calibration) curve for a binary event probability."""
    prob_event = np.asarray(prob_event, float); event = np.asarray(event, float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(prob_event, bins) - 1, 0, n_bins - 1)
    conf, freq, n = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.sum() > 0:
            conf.append(prob_event[m].mean()); freq.append(event[m].mean()); n.append(int(m.sum()))
    return np.array(conf), np.array(freq), np.array(n)


def diebold_mariano(loss_model, loss_base, lags=None):
    """E6: DM test on loss differential d = loss_model - loss_base (HAC). DM<0 => model better."""
    d = np.asarray(loss_model, float) - np.asarray(loss_base, float)
    T = len(d)
    if lags is None:
        lags = int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0)))
    se = np.sqrt(max(_nw_cov(d.reshape(-1, 1), lags)[0, 0] / T, 1e-30))
    dm = d.mean() / se
    return dict(dm=dm, mean_loss_diff=float(d.mean()), pvalue=2 * (1 - sps.norm.cdf(abs(dm))), lags=lags)


def hac_regression(y, X, lags=None, add_const=True):
    """FP-1 E4: OLS with Newey-West (1987) HAC standard errors. y (T,), X (T,k).
    Returns dict(beta, se, tstat, pvalue, names_implied_by_column_order, r2, lags).
    Known-answer unit test in scripts/run_tests.py (recovers a planted coefficient)."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    T = len(y)
    if add_const:
        X = np.column_stack([np.ones(T), X])
    if lags is None:
        lags = int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0)))   # Newey-West automatic
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    u = y - X @ beta
    # HAC middle matrix with Bartlett kernel
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for l in range(1, lags + 1):
        w = 1.0 - l / (lags + 1.0)
        G = Xu[l:].T @ Xu[:-l]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    t = beta / np.where(se > 0, se, np.nan)
    p = 2 * (1 - sps.norm.cdf(np.abs(t)))
    ss_res = float((u ** 2).sum()); ss_tot = float(((y - y.mean()) ** 2).sum())
    return dict(beta=[float(b) for b in beta], se=[float(s) for s in se],
                tstat=[float(x) for x in t], pvalue=[float(x) for x in p],
                r2=1.0 - ss_res / max(ss_tot, 1e-300), lags=int(lags))


def paired_wilcoxon(x, y):
    """E5: paired Wilcoxon signed-rank across seeds (flagged underpowered for 5 seeds)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    stat, p = sps.wilcoxon(x, y)
    return dict(stat=float(stat), pvalue=float(p), n=len(x), median_diff=float(np.median(x - y)))


def drawdown_duration(returns):
    """FP-1 §7.1 (Iteration-5b co-primary tail metric): longest underwater run in trading days
    (# consecutive days the wealth curve sits strictly below its running peak). Known-answer
    unit-tested. Returns 0 for a monotone-up path."""
    r = np.asarray(returns, float); r = r[np.isfinite(r)]
    if len(r) < 1:
        return 0
    wealth = np.cumprod(1 + r)
    peak = np.maximum.accumulate(wealth)
    under = wealth < peak - 1e-12
    longest = cur = 0
    for u in under:
        cur = cur + 1 if u else 0
        longest = max(longest, cur)
    return int(longest)


def perf_metrics(returns, ann=252, cvar_tail=0.05, rf_daily=0.0):
    """E1: CAGR, ann vol, Sharpe, Sortino, MaxDD, CVaR, final wealth from a daily simple-return path.
    Iteration-5b (§7.1): + Calmar and DDduration as co-primary tail metrics."""
    r = np.asarray(returns, float); r = r[np.isfinite(r)]
    if len(r) < 2:
        return {k: np.nan for k in ['CAGR', 'Vol', 'Sharpe', 'Sortino', 'MaxDD', 'CVaR',
                                    'FinalWealth', 'Calmar', 'DDduration']}
    wealth = np.cumprod(1 + r); yrs = len(r) / ann
    cagr = wealth[-1] ** (1 / yrs) - 1 if wealth[-1] > 0 else np.nan
    sd = r.std(ddof=1)
    # robust to near-constant (all-cash) series: std ~ 0 -> Sharpe undefined; cap degenerate artifacts
    sharpe = float(np.clip((r - rf_daily).mean() / sd * np.sqrt(ann), -20.0, 20.0)) if sd > 1e-6 else 0.0
    downside = r[r < 0]
    sortino = (r.mean() * ann) / (np.sqrt((downside ** 2).mean()) * np.sqrt(ann)) if len(downside) else np.nan
    run_max = np.maximum.accumulate(wealth)
    n_tail = max(1, int(np.ceil(cvar_tail * len(r))))
    maxdd = float(((wealth - run_max) / run_max).min())
    return {'CAGR': cagr, 'Vol': sd * np.sqrt(ann), 'Sharpe': sharpe, 'Sortino': sortino,
            'MaxDD': maxdd, 'CVaR': float(np.sort(r)[:n_tail].mean()), 'FinalWealth': float(wealth[-1]),
            'Calmar': float(cagr / abs(maxdd)) if (maxdd < 0 and np.isfinite(cagr)) else np.nan,
            'DDduration': drawdown_duration(r)}


def regime_segment_max_drawdown(returns, labels, k):
    """v4 primary readout 1 ("regime-conditional exposure & DRAWDOWN"): worst peak-to-trough
    drawdown of the compounded path WITHIN contiguous same-regime segments, reported per regime.
    Segment-wise (not pooled) so a drawdown spanning a regime change is attributed to the segment
    where it occurred. Returns {state: dd <= 0, or nan if the state never occurs}."""
    r = np.asarray(returns, float)
    lab = np.asarray(labels, int)
    out = {s: np.nan for s in range(k)}
    i = 0
    while i < len(r):
        j = i
        while j < len(r) and lab[j] == lab[i]:
            j += 1
        # include the segment ENTRY level (1.0) as the first peak, so a segment that opens with a
        # loss counts it -- "how much was lost while in this regime", measured from segment entry
        cum = np.cumprod(np.concatenate([[1.0], 1.0 + r[i:j]]))
        peak = np.maximum.accumulate(cum)
        dd = float(((cum - peak) / np.maximum(peak, 1e-12)).min())
        s = int(lab[i])
        out[s] = dd if np.isnan(out[s]) else min(out[s], dd)
        i = j
    return out


def preregistered_entropy_threshold(entropy_trainval, q=0.75):
    """E7/E4: fix the high-uncertainty threshold from TRAIN+VAL forecast entropy ONLY (no test outcomes)."""
    return float(np.quantile(np.asarray(entropy_trainval, float), q))


def probabilistic_sharpe_ratio(sr, T, skew=0.0, kurt=3.0, sr_benchmark=0.0):
    """PSR (Bailey & Lopez de Prado 2014): P(true SR > sr_benchmark) given a non-normal,
    finite sample. sr, sr_benchmark are PER-PERIOD (non-annualized) Sharpe; T = #observations;
    kurt is the (non-excess) kurtosis (3 = normal)."""
    denom = np.sqrt(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2)
    return float(sps.norm.cdf((sr - sr_benchmark) * np.sqrt(T - 1.0) / denom))


def deflated_sharpe_ratio(sr, T, n_trials, var_trials, skew=0.0, kurt=3.0):
    """DSR (Bailey & Lopez de Prado 2014): PSR against the expected-maximum Sharpe under the null
    of N independent trials -- corrects for selection bias / backtest overfitting / multiple testing.
    sr is PER-PERIOD; var_trials = variance of the per-period Sharpes across the N trials."""
    if n_trials < 2 or var_trials <= 0:
        return probabilistic_sharpe_ratio(sr, T, skew, kurt, 0.0)
    e = np.e
    emc = 0.5772156649015329  # Euler-Mascheroni
    z1 = sps.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = sps.norm.ppf(1.0 - 1.0 / (n_trials * e))
    sr0 = np.sqrt(var_trials) * ((1.0 - emc) * z1 + emc * z2)   # expected max Sharpe under the null
    return probabilistic_sharpe_ratio(sr, T, skew, kurt, sr0)
