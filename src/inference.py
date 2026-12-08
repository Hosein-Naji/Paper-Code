"""R10 §3 -- confirmatory inference machinery for Family A / Family B, written from scratch (the §3.2
inventory found no existing primitive for any of it). Every p-value the thesis reports comes from here, so
each estimator ships with a synthetic calibration in scripts/calibrate_inference.py (frozen thresholds,
R10 §3) that GATES its use on real contrasts.

Primitives:
  holm_reject               -- Holm-Bonferroni step-down over a FIXED m (Family A m=4).
  stationary_block_indices  -- Politis-Romano stationary bootstrap day indices (E[len] = mean_block).
  hier_seed_block_ci        -- hierarchical seed x block bootstrap CI (outer: resample seeds;
                               inner: stationary block-resample each seed's day series).
  boot_pvalue               -- two-sided hierarchical-bootstrap p-value for H0: stat == null.
  dt_interaction            -- D_t = b0 + b1*H_t OLS with HAC (Newey-West) SE (the soft-hard key-secondary).
  twoway_fe                 -- two-way (unit + time) fixed-effects point estimate, cluster-robust SE.
  wild_cluster_pvalue       -- wild-cluster bootstrap (Rademacher) p-value for a cluster-correlated mean.
"""
import numpy as np


def holm_reject(pvals, alpha=0.05, m=None):
    """Holm-Bonferroni step-down. `m` is the FIXED family size (Family A = 4) regardless of how many
    p-values are computable; uncomputable tests count as non-rejections (pass p=1.0). Returns a bool array
    aligned to `pvals`."""
    p = np.asarray(pvals, float)
    m = len(p) if m is None else int(m)
    order = np.argsort(p)
    reject = np.zeros(len(p), bool)
    for rank, i in enumerate(order):
        if p[i] <= alpha / (m - rank):
            reject[i] = True
        else:
            break                       # step-down: once one fails, all larger p's fail too
    return reject


def stationary_block_indices(n, mean_block, size, rng):
    """Stationary bootstrap (Politis & Romano 1994) day indices, shape size+(n,). At each step continue the
    current block (index+1 mod n) with prob 1 - 1/mean_block, else jump to a fresh uniform start. E[block
    length] = mean_block; wraps circularly."""
    pnew = 1.0 / mean_block
    idx = np.empty(tuple(size) + (n,), np.int64)
    newstart = rng.integers(0, n, tuple(size) + (n,))
    cont = rng.random(tuple(size) + (n,)) >= pnew
    idx[..., 0] = newstart[..., 0]
    for t in range(1, n):
        idx[..., t] = np.where(cont[..., t], (idx[..., t - 1] + 1) % n, newstart[..., t])
    return idx


def _boot_draws(D, B, mean_block, seed):
    """Core hierarchical resample. Returns (grandmean_obs, se_obs, gm_star, se_star) where the *_star are
    (B,) per-draw grand means and seed-level SEs. STUDENTISED (bootstrap-t): the seed-level SE = std over
    the 20 seed means / sqrt(n_seeds), which is what corrects the small-cluster t-tail that a plain
    percentile bootstrap gets wrong (percentile under-covers at ~20 clusters -> anti-conservative p, R10 §3)."""
    rng = np.random.default_rng(seed)
    ns, nd = D.shape
    seed_means_obs = D.mean(1)
    gm_obs = float(seed_means_obs.mean())
    se_obs = float(seed_means_obs.std(ddof=1) / np.sqrt(ns))
    seed_idx = rng.integers(0, ns, (B, ns))
    day_idx = stationary_block_indices(nd, mean_block, (B, ns), rng)
    Db = D[seed_idx[:, :, None], day_idx]              # (B, ns, nd)
    sm = Db.mean(2)                                    # (B, ns) per-draw seed means
    gm_star = sm.mean(1)                               # (B,)
    se_star = sm.std(1, ddof=1) / np.sqrt(ns)          # (B,)
    return gm_obs, se_obs, gm_star, se_star


def hier_seed_block_ci(D, B=2000, mean_block=21, alpha=0.05, seed=0):
    """Hierarchical seed x block bootstrap CI (studentised / bootstrap-t). D: (n_seeds, n_days). Outer
    resamples SEEDS; inner stationary-block-resamples each drawn seed's day series (E[len]=mean_block).
    Returns (lo, hi, gm_star). CI = gm_obs - se_obs * [q_{1-a/2}(t*), q_{a/2}(t*)], t* = (gm*-gm_obs)/se*."""
    gm, se, gms, ses = _boot_draws(D, B, mean_block, seed)
    tstar = (gms - gm) / np.where(ses > 1e-15, ses, 1e-15)
    q = float(np.percentile(np.abs(tstar), 100 * (1 - alpha)))   # SYMMETRIC two-sided (better small-cluster coverage)
    return float(gm - se * q), float(gm + se * q), gms


def boot_pvalue(D, B=2000, mean_block=21, seed=0, null=0.0):
    """Two-sided bootstrap-t p-value for H0: grand mean == null. t_obs=(gm-null)/se_obs; p = frac(|t*|>=|t_obs|)."""
    gm, se, gms, ses = _boot_draws(D, B, mean_block, seed)
    if se <= 1e-15:
        return 1.0
    t_obs = (gm - null) / se
    tstar = (gms - gm) / np.where(ses > 1e-15, ses, 1e-15)
    # (1 + count)/(1 + B) unbiased bootstrap p-value: prevents p=0 and removes the finite-B tail
    # anti-conservatism that inflated Holm FWER (R10 §3).
    return float((1 + np.sum(np.abs(tstar) >= abs(t_obs))) / (1 + len(tstar)))


def _ols(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return beta, resid


def dt_interaction(D_t, H_t, hac_lag=None):
    """Key-secondary soft-hard continuous interaction D_t = b0 + b1*H_t, Newey-West (HAC) SE. Returns
    (b1, se_b1, t_b1, n). hac_lag defaults to floor(4*(n/100)^(2/9))."""
    y = np.asarray(D_t, float); h = np.asarray(H_t, float)
    n = len(y); X = np.column_stack([np.ones(n), h])
    beta, resid = _ols(y, X)
    L = int(np.floor(4 * (n / 100.0) ** (2 / 9))) if hac_lag is None else int(hac_lag)
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X * resid[:, None]).T @ (X * resid[:, None])
    for l in range(1, L + 1):
        w = 1.0 - l / (L + 1.0)
        Gl = (X[l:] * resid[l:, None]).T @ (X[:-l] * resid[:-l, None])
        S += w * (Gl + Gl.T)
    cov = XtX_inv @ S @ XtX_inv
    se = float(np.sqrt(cov[1, 1]))
    return float(beta[1]), se, float(beta[1] / se if se > 0 else np.nan), n


def twoway_fe(y, unit, time):
    """Two-way (unit + time) fixed-effects point estimate of the overall mean after removing unit and time
    means (within transform), with unit-clustered SE. y, unit, time are 1-D aligned arrays. Returns
    (mu, se_cluster, n_clusters). Robustness-panel primitive."""
    y = np.asarray(y, float); unit = np.asarray(unit); time = np.asarray(time)
    um = {u: y[unit == u].mean() for u in np.unique(unit)}
    tm = {t: y[time == t].mean() for t in np.unique(time)}
    gm = y.mean()
    resid = y - np.array([um[u] for u in unit]) - np.array([tm[t] for t in time]) + gm
    clusters = np.unique(unit); G = len(clusters)
    cl_sums = np.array([resid[unit == c].sum() for c in clusters])
    var = (cl_sums ** 2).sum() / (len(y) ** 2) * (G / max(G - 1, 1))
    return float(gm), float(np.sqrt(var)), int(G)


def wild_cluster_pvalue(y, cluster, B=2000, seed=0):
    """Wild-cluster bootstrap (Cameron-Gelbach-Miller, Rademacher weights) two-sided p-value for H0: the
    grand mean == 0, with correlation WITHIN clusters. Refits the demeaned residuals with a cluster-level
    sign flip per draw."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float); cluster = np.asarray(cluster)
    clu = np.unique(cluster); G = len(clu)
    obs = y.mean()
    resid = y - obs                      # residuals under H0: mean 0
    cl_of = {c: (cluster == c) for c in clu}
    boot = np.empty(B)
    for b in range(B):
        w = rng.choice([-1.0, 1.0], G)
        yb = np.empty_like(y)
        for gi, c in enumerate(clu):
            yb[cl_of[c]] = resid[cl_of[c]] * w[gi]   # H0-imposed wild draw (mean 0 under null)
        boot[b] = yb.mean()
    return float(min(1.0, np.mean(np.abs(boot) >= abs(obs))))
