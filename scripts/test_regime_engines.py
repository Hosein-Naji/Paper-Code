#!/usr/bin/env python
"""Known-answer unit tests for the bake-off engines (Tier-2). Run: python scripts/test_regime_engines.py
Exits non-zero on any failure. Pure numpy/scipy/sklearn (no torch)."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.regimes import GaussianHMMDiagonal
from src.regime_engines import (StudentTHMMDiagonal, TVTPGaussianHMM, StatisticalJumpModel,
                                gauss_logB, fb_stable, t_logB_and_maha)

PASS = []


def check(name, cond, detail=''):
    PASS.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}  {detail}")


def match_perm(est, true):
    """Greedy match of estimated cluster means to true means; returns max abs error after matching."""
    K = len(true); used = set(); err = 0.0
    for i in range(K):
        dists = [np.inf if j in used else np.abs(est[i] - true[j]).max() for j in range(K)]
        j = int(np.argmin(dists)); used.add(j); err = max(err, dists[j])
    return err


# --------------------------------------------------------------------------------------------
print('TEST 0 -- fb_stable + gauss_logB reproduce the frozen GaussianHMMDiagonal (same params)')
rng = np.random.RandomState(0)
K, d, T = 3, 4, 500
# benign params: emission densities stay well above the frozen engine's +1e-12 linear-space floor,
# so this isolates fb_stable/gauss_logB CORRECTNESS from the frozen engine's underflow-flooring
# artifact (which is a ~1e-3 numerical difference, not a bug -- the log-domain FB here is stricter).
mu = rng.randn(K, d) * 0.7; var = np.abs(rng.randn(K, d)) + 1.5
A = rng.rand(K, K); A /= A.sum(1, keepdims=True); pi = np.array([0.5, 0.3, 0.2])
X = rng.randn(T, d)
g = GaussianHMMDiagonal(K); g.pi, g.A, g.mu, g.var = pi.copy(), A.copy(), mu.copy(), var.copy()
ll_ref = g.score(X); pp_ref = g.predict_proba(X)
ll_mine, gamma_mine, _ = fb_stable(gauss_logB(X, mu, var), np.repeat(A[None], T, 0), pi)
check('LL matches frozen engine', abs(ll_ref - ll_mine) < 1e-6, f'|d|={abs(ll_ref-ll_mine):.2e}')
check('posteriors match frozen engine', np.abs(pp_ref - gamma_mine).max() < 1e-8,
      f'max|d|={np.abs(pp_ref-gamma_mine).max():.2e}')

# --------------------------------------------------------------------------------------------
print('TEST 1 -- Student-t emission -> Gaussian as nu -> inf (same params)')
logB_g = gauss_logB(X, mu, var)
logB_t, _ = t_logB_and_maha(X, mu, var, np.full(K, 1e8))
check('t log-density -> gauss log-density', np.abs(logB_g - logB_t).max() < 1e-3,
      f'max|d|={np.abs(logB_g-logB_t).max():.2e}')
tmod = StudentTHMMDiagonal(K); tmod.pi, tmod.A, tmod.mu, tmod.var, tmod.nu = \
    pi.copy(), A.copy(), mu.copy(), var.copy(), np.full(K, 1e8)
check('t-HMM score -> gauss score', abs(tmod.score(X) - ll_ref) < 1e-2,
      f'|d|={abs(tmod.score(X)-ll_ref):.2e}')

# --------------------------------------------------------------------------------------------
print('TEST 2 -- Student-t HMM recovers known means on synthetic 2-state t data (nu=5)')
rng = np.random.RandomState(1)
Ttr = 3000; true_mu = np.array([[-3.0, -3.0], [3.0, 3.0]]); nu_true = 5.0
Atrue = np.array([[0.98, 0.02], [0.03, 0.97]]); s = np.zeros(Ttr, int)
for t in range(1, Ttr):
    s[t] = rng.choice(2, p=Atrue[s[t - 1]])
Xt = true_mu[s] + rng.standard_t(nu_true, size=(Ttr, 2))
best = None
for r in range(4):
    m = StudentTHMMDiagonal(2, random_state=r).fit(Xt)
    if best is None or m.loglik_ > best.loglik_:
        best = m
err = match_perm(best.mu, true_mu)
check('recovered means within 0.5', err < 0.5, f'maxerr={err:.3f} nu_est={np.round(best.nu,1)}')
check('nu estimate finite/reasonable (2<nu<50)', np.all((best.nu > 2) & (best.nu < 50)),
      f'nu={np.round(best.nu,1)}')

# --------------------------------------------------------------------------------------------
print('TEST 3 -- TVTP with beta=0 reduces to a homogeneous Gaussian HMM')
rng = np.random.RandomState(2)
Z = rng.randn(T, 2)
tv = TVTPGaussianHMM(K); tv.pi, tv.mu, tv.var = pi.copy(), mu.copy(), var.copy()
tv.b0 = np.log(np.clip(A, 1e-6, None)); tv.b0 -= tv.b0[:, [0]]; tv.b = np.zeros((K, K, 2))
A_soft = np.exp(tv.b0) / np.exp(tv.b0).sum(1, keepdims=True)   # constant A implied by b0
ll_tvtp = tv.score(X, Z)
ll_static, _, _ = fb_stable(gauss_logB(X, mu, var), np.repeat(A_soft[None], T, 0), pi)
check('TVTP(beta=0) score == static-A HMM score', abs(ll_tvtp - ll_static) < 1e-6,
      f'|d|={abs(ll_tvtp-ll_static):.2e}')

# --------------------------------------------------------------------------------------------
print('TEST 4 -- TVTP recovers the SIGN of a covariate->transition effect')
rng = np.random.RandomState(3)
Ttv = 4000; z = rng.randn(Ttv); st = np.zeros(Ttv, int)
mu2 = np.array([[-2.0], [2.0]])
for t in range(1, Ttv):
    # from state 0: prob of switching to 1 rises with z[t-1] (positive effect)
    if st[t - 1] == 0:
        p01 = 1 / (1 + np.exp(-(-2.0 + 2.5 * z[t - 1])))     # b>0
        st[t] = 1 if rng.rand() < p01 else 0
    else:
        p10 = 1 / (1 + np.exp(-(-2.0 - 1.0 * z[t - 1])))
        st[t] = 0 if rng.rand() < p10 else 1
Xtv = mu2[st] + 0.5 * rng.randn(Ttv, 1)
tvm = TVTPGaussianHMM(2, random_state=0).fit(Xtv, z[:, None])
# identify which fitted state has the higher mean == "state 1"
hi = int(np.argmax(tvm.mu[:, 0])); lo = 1 - hi
# coefficient: from lo-state, covariate effect on transition to hi-state should be POSITIVE
b_lo_to_hi = tvm.b[lo, hi, 0] - tvm.b[lo, lo, 0]
check('covariate->switch-up coefficient is positive', b_lo_to_hi > 0, f'coef={b_lo_to_hi:.3f}')

# --------------------------------------------------------------------------------------------
print('TEST 5 -- statistical jump model: segmentation recovery + lambda=0 reduces to nearest-centroid')
rng = np.random.RandomState(4)
seg = np.repeat([0, 1, 2, 0, 1], 200); true_mu3 = np.array([[0.0, 0.0], [5.0, 5.0], [-5.0, 5.0]])
Xj = true_mu3[seg] + 0.4 * rng.randn(len(seg), 2)
jm = StatisticalJumpModel(3, lam=8.0, random_state=0).fit(Xj)
err3 = match_perm(jm.mu, true_mu3)
# purity: fraction of points whose (permuted) label matches the true segment
lab2true = {}
for i in range(3):
    if (jm.labels_ == i).any():
        lab2true[i] = np.bincount(seg[jm.labels_ == i], minlength=3).argmax()
purity = np.mean([lab2true.get(l, -1) == seg[t] for t, l in enumerate(jm.labels_)])
check('jump-model recovers segment means', err3 < 0.6, f'maxerr={err3:.3f}')
check('jump-model segmentation purity > 0.95', purity > 0.95, f'purity={purity:.3f}')
jm0 = StatisticalJumpModel(3, lam=0.0, random_state=0).fit(Xj)
L = ((Xj[:, None, :] - jm0.mu[None, :, :]) ** 2).sum(2)
check('lambda=0 == nearest-centroid assignment', np.array_equal(jm0.labels_, L.argmin(1)))

print('\n' + ('ALL PASS' if all(PASS) else 'SOME FAILED') + f'  ({sum(PASS)}/{len(PASS)})')
sys.exit(0 if all(PASS) else 1)
