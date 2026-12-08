"""Engine bake-off model families (operator-approved 2026-07-08). NEW module -- the frozen
src/regimes.py GaussianHMMDiagonal is left untouched and reused for the Gaussian arms; this file
adds the three alternative engines the bake-off compares against it:

  StudentTHMMDiagonal  -- diagonal multivariate Student-t emission HMM (fat-tailed regimes).
                          EM via the Gaussian scale-mixture (per-obs latent precision u); nu is
                          ML-estimated per state (floored for finite variance).
  TVTPGaussianHMM      -- Gaussian emissions with TIME-VARYING transition probabilities driven by
                          macro covariates z (softmax multinomial-logit; Diebold-Lee-Weinbach 1994,
                          Filardo 1994). z_{t-1} predicts the transition into t (causal).
  StatisticalJumpModel -- hard statistical jump model (Nystrup, Lindstrom, Madsen 2020): minimize
                          sum_t ||x_t - mu_{s_t}||^2 + lambda * #{s_t != s_{t-1}} by alternating a
                          Viterbi-style DP over the state path with within-state mean updates.

All three mirror the GaussianHMMDiagonal interface (fit / score / predict_proba / predict) where it
makes sense, so the bake-off harness treats them uniformly. Known-answer unit tests:
scripts/test_regime_engines.py (Tier-2)."""
import numpy as np
from scipy.special import gammaln, digamma
from scipy.optimize import brentq, minimize
from sklearn.cluster import KMeans


# ============================================================================================
# shared numerically-stable emission log-densities + forward-backward
# ============================================================================================
def gauss_logB(X, mu, var):
    """(T,K) log diagonal-Gaussian emission density."""
    T = X.shape[0]; K, d = mu.shape
    logB = np.empty((T, K))
    for i in range(K):
        diff = X - mu[i]
        logB[:, i] = -0.5 * (np.sum(diff * diff / var[i], axis=1)
                             + np.sum(np.log(2 * np.pi * var[i])))
    return logB


def t_logB_and_maha(X, mu, var, nu):
    """(T,K) log diagonal multivariate-Student-t density + (T,K) Mahalanobis delta^2.
    Single nu per state; the (1 + delta^2/nu) coupling is across dims (true multivariate-t)."""
    T = X.shape[0]; K, d = mu.shape
    logB = np.empty((T, K)); maha = np.empty((T, K))
    for i in range(K):
        diff = X - mu[i]
        d2 = np.sum(diff * diff / var[i], axis=1)          # Mahalanobis (diagonal scale)
        maha[:, i] = d2
        logB[:, i] = (gammaln((nu[i] + d) / 2.0) - gammaln(nu[i] / 2.0)
                      - 0.5 * d * np.log(nu[i] * np.pi) - 0.5 * np.sum(np.log(var[i]))
                      - 0.5 * (nu[i] + d) * np.log1p(d2 / nu[i]))
    return logB, maha


def fb_stable(logB, A_seq, pi):
    """Numerically-stable scaled forward-backward with a per-time log shift.
    A_seq: (T,K,K) transition INTO time t (A_seq[t][i,j] = P(s_t=j | s_{t-1}=i)); A_seq[0] unused.
    Returns loglik (true), gamma (T,K), xi (T-1,K,K)."""
    T, K = logB.shape
    shift = logB.max(axis=1)                                # (T,)
    B = np.exp(logB - shift[:, None])                       # scaled emissions
    alpha = np.zeros((T, K)); c = np.zeros(T)
    alpha[0] = pi * B[0]; c[0] = alpha[0].sum() or 1e-300; alpha[0] /= c[0]
    for t in range(1, T):
        alpha[t] = (alpha[t - 1] @ A_seq[t]) * B[t]
        c[t] = alpha[t].sum() or 1e-300; alpha[t] /= c[t]
    beta = np.zeros((T, K)); beta[-1] = 1.0 / c[-1]
    for t in range(T - 2, -1, -1):
        beta[t] = (A_seq[t + 1] @ (B[t + 1] * beta[t + 1])) / c[t]
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    xi = np.zeros((T - 1, K, K))
    for t in range(T - 1):
        m = alpha[t][:, None] * A_seq[t + 1] * (B[t + 1] * beta[t + 1])[None, :]
        s = m.sum()
        xi[t] = m / (s if s > 0 else 1e-300)
    loglik = float(np.sum(np.log(c)) + np.sum(shift))
    return loglik, gamma, xi


def _kmeans_init(X, K, rs):
    km = KMeans(n_clusters=K, n_init=10, random_state=rs).fit(X)
    mu = km.cluster_centers_.copy()
    var = np.stack([X[km.labels_ == i].var(axis=0) + 1e-6 if (km.labels_ == i).any()
                    else X.var(axis=0) + 1e-6 for i in range(K)])
    pi = np.array([(km.labels_ == i).mean() for i in range(K)]); pi = np.clip(pi, 1e-6, None); pi /= pi.sum()
    A = np.full((K, K), 1.0 / K)
    return pi, A, mu, var, km.labels_


# ============================================================================================
# 1. Student-t diagonal HMM
# ============================================================================================
class StudentTHMMDiagonal:
    def __init__(self, n_states, n_iter=100, tol=1e-5, random_state=0,
                 nu_init=8.0, nu_min=2.1, nu_max=200.0, estimate_nu=True):
        self.K = n_states; self.n_iter = n_iter; self.tol = tol; self.rs = random_state
        self.nu_init = nu_init; self.nu_min = nu_min; self.nu_max = nu_max; self.estimate_nu = estimate_nu

    def _A_seq(self, T):
        return np.repeat(self.A[None], T, axis=0)

    def fit(self, X):
        X = np.asarray(X, float); T, d = X.shape
        self.pi, self.A, self.mu, self.var, _ = _kmeans_init(X, self.K, self.rs)
        self.nu = np.full(self.K, float(self.nu_init))
        prev = -np.inf
        for _ in range(self.n_iter):
            logB, maha = t_logB_and_maha(X, self.mu, self.var, self.nu)
            ll, gamma, xi = fb_stable(logB, self._A_seq(T), self.pi)
            # t latent precision weights u_ti = (nu+d)/(nu+delta^2)
            w = (self.nu[None, :] + d) / (self.nu[None, :] + maha)     # (T,K)
            # M-step
            self.pi = gamma[0] / gamma[0].sum()
            sg = gamma[:-1].sum(axis=0); sx = xi.sum(axis=0)
            self.A = sx / np.where(sg > 0, sg, 1e-12)[:, None]
            self.A /= self.A.sum(axis=1, keepdims=True)
            gw = gamma * w                                             # (T,K)
            for i in range(self.K):
                Ni = gamma[:, i].sum()
                gwi = gw[:, i]
                self.mu[i] = (gwi[:, None] * X).sum(axis=0) / max(gwi.sum(), 1e-12)
                diff = X - self.mu[i]
                self.var[i] = (gwi[:, None] * diff * diff).sum(axis=0) / max(Ni, 1e-12) + 1e-6
                if self.estimate_nu:
                    self.nu[i] = self._update_nu(gamma[:, i], w[:, i], Ni, d, self.nu[i])
            if abs(ll - prev) < self.tol:
                break
            prev = ll
        self.loglik_ = ll
        return self

    def _update_nu(self, g_i, w_i, Ni, d, nu_old):
        if Ni < 1e-8:
            return nu_old
        const = (1.0 + (g_i * (np.log(np.clip(w_i, 1e-12, None)) - w_i)).sum() / Ni
                 + digamma((nu_old + d) / 2.0) - np.log((nu_old + d) / 2.0))

        def gfun(nu):
            return -digamma(nu / 2.0) + np.log(nu / 2.0) + const
        lo, hi = self.nu_min, self.nu_max
        flo, fhi = gfun(lo), gfun(hi)
        if flo * fhi > 0:                       # no sign change -> clamp to the nearer boundary
            return lo if abs(flo) < abs(fhi) else hi
        return float(brentq(gfun, lo, hi, maxiter=100))

    def score(self, X):
        X = np.asarray(X, float); T = X.shape[0]
        logB, _ = t_logB_and_maha(X, self.mu, self.var, self.nu)
        ll, _, _ = fb_stable(logB, self._A_seq(T), self.pi)
        return ll

    def predict_proba(self, X):
        X = np.asarray(X, float); T = X.shape[0]
        logB, _ = t_logB_and_maha(X, self.mu, self.var, self.nu)
        _, gamma, _ = fb_stable(logB, self._A_seq(T), self.pi)
        return gamma

    def filtered(self, X):
        """Causal filtered posteriors P(s_t | x_1..t) via the scaled forward pass only."""
        X = np.asarray(X, float); T = X.shape[0]
        logB, _ = t_logB_and_maha(X, self.mu, self.var, self.nu)
        shift = logB.max(axis=1); B = np.exp(logB - shift[:, None])
        a = np.zeros((T, self.K)); a[0] = self.pi * B[0]; a[0] /= a[0].sum()
        for t in range(1, T):
            a[t] = (a[t - 1] @ self.A) * B[t]; s = a[t].sum(); a[t] /= (s if s > 0 else 1e-300)
        return a

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


# ============================================================================================
# 2. TVTP Gaussian HMM (macro-driven transitions)
# ============================================================================================
class TVTPGaussianHMM:
    """Gaussian diagonal emissions; P(s_t=j|s_{t-1}=i, z) = softmax_j(b_i0[j] + z . b_i[j]) with
    class 0 as the softmax reference (b_i[:,0]=0). z_{t-1} drives the transition into t."""
    def __init__(self, n_states, n_iter=80, tol=1e-4, random_state=0, beta_l2=1.0):
        self.K = n_states; self.n_iter = n_iter; self.tol = tol; self.rs = random_state
        self.beta_l2 = beta_l2                    # ridge on covariate coeffs (stability)

    def _A_seq(self, Z):
        """Z: (T,p) covariates (Z[t] used for the transition INTO t+1... here we build A_seq[t]
        = transition into t from covariate Z[t-1]). Returns (T,K,K); A_seq[0] = uniform (unused)."""
        T = Z.shape[0]; K = self.K
        A = np.empty((T, K, K))
        A[0] = 1.0 / K
        # logits[i][t,j] = b_i0[j] + Z[t-1] . b_i[j]
        for t in range(1, T):
            z = Z[t - 1]
            for i in range(K):
                logits = self.b0[i] + self.b[i] @ z          # (K,)
                logits -= logits.max()
                e = np.exp(logits); A[t, i] = e / e.sum()
        return A

    def fit(self, X, Z):
        X = np.asarray(X, float); Z = np.asarray(Z, float); T, d = X.shape; p = Z.shape[1]
        self.pi, A0, self.mu, self.var, _ = _kmeans_init(X, self.K, self.rs)
        # init transition params from A0 (constant): b0 = log(A0) (ref class 0), b = 0
        self.b0 = np.log(np.clip(A0, 1e-6, None)); self.b0 -= self.b0[:, [0]]
        self.b = np.zeros((self.K, self.K, p))
        prev = -np.inf
        for _ in range(self.n_iter):
            logB = gauss_logB(X, self.mu, self.var)
            A_seq = self._A_seq(Z)
            ll, gamma, xi = fb_stable(logB, A_seq, self.pi)
            # M-step emissions (standard Gaussian)
            self.pi = gamma[0] / gamma[0].sum()
            for i in range(self.K):
                Ni = gamma[:, i].sum()
                self.mu[i] = (gamma[:, i][:, None] * X).sum(axis=0) / max(Ni, 1e-12)
                diff = X - self.mu[i]
                self.var[i] = (gamma[:, i][:, None] * diff * diff).sum(axis=0) / max(Ni, 1e-12) + 1e-6
            # M-step transitions: per from-state i, weighted multinomial logit on xi
            self._update_beta(Z, xi)
            if abs(ll - prev) < self.tol:
                break
            prev = ll
        self.loglik_ = ll
        return self

    def _update_beta(self, Z, xi):
        T = Z.shape[0]; K = self.K; p = Z.shape[1]
        # design at each transition t->t+1 uses Z[t]; targets = xi[t][i,j] (soft counts)
        Zt = Z[:-1]                                   # (T-1, p) covariate for transition into t+1
        ones = np.ones((Zt.shape[0], 1))
        Feat = np.hstack([ones, Zt])                  # (T-1, p+1)
        for i in range(K):
            W = xi[:, i, :]                           # (T-1, K) soft weights per target class
            wsum = W.sum()
            if wsum < 1e-8:
                continue

            def nll(theta):
                B = theta.reshape(K, p + 1)           # rows: class coeffs (class 0 ref -> forced 0)
                B = B - B[0]                           # reference class 0
                logits = Feat @ B.T                    # (T-1, K)
                logits -= logits.max(axis=1, keepdims=True)
                logZ = np.log(np.exp(logits).sum(axis=1))
                ll = (W * (logits - logZ[:, None])).sum()
                reg = 0.5 * self.beta_l2 * (B[:, 1:] ** 2).sum()
                return -ll + reg
            theta0 = np.hstack([self.b0[i][:, None], self.b[i]]).ravel()
            res = minimize(nll, theta0, method='L-BFGS-B',
                           options=dict(maxiter=50, ftol=1e-6))
            B = res.x.reshape(K, p + 1); B = B - B[0]
            self.b0[i] = B[:, 0]; self.b[i] = B[:, 1:]

    def score(self, X, Z):
        logB = gauss_logB(np.asarray(X, float), self.mu, self.var)
        ll, _, _ = fb_stable(logB, self._A_seq(np.asarray(Z, float)), self.pi)
        return ll

    def predict_proba(self, X, Z):
        logB = gauss_logB(np.asarray(X, float), self.mu, self.var)
        _, gamma, _ = fb_stable(logB, self._A_seq(np.asarray(Z, float)), self.pi)
        return gamma

    def filtered(self, X, Z):
        X = np.asarray(X, float); Z = np.asarray(Z, float); T = X.shape[0]
        logB = gauss_logB(X, self.mu, self.var); A_seq = self._A_seq(Z)
        shift = logB.max(axis=1); B = np.exp(logB - shift[:, None])
        a = np.zeros((T, self.K)); a[0] = self.pi * B[0]; a[0] /= a[0].sum()
        for t in range(1, T):
            a[t] = (a[t - 1] @ A_seq[t]) * B[t]; s = a[t].sum(); a[t] /= (s if s > 0 else 1e-300)
        return a

    def predict(self, X, Z):
        return np.argmax(self.predict_proba(X, Z), axis=1)


# ============================================================================================
# 3. Statistical jump model (Nystrup 2020, hard)
# ============================================================================================
def _jump_dp(L, lam):
    """Viterbi-style DP: minimize sum_t L[t,s_t] + lam*#{s_t != s_{t-1}}. L: (T,K). Returns path, cost."""
    T, K = L.shape
    V = np.empty((T, K)); back = np.zeros((T, K), int)
    V[0] = L[0]
    allk = np.arange(K)
    for t in range(1, T):
        for j in range(K):
            prev = V[t - 1] + lam * (allk != j)
            back[t, j] = int(prev.argmin()); V[t, j] = L[t, j] + prev.min()
    s = np.empty(T, int); s[-1] = int(V[-1].argmin())
    for t in range(T - 2, -1, -1):
        s[t] = back[t + 1, s[t + 1]]
    return s, float(V[-1].min())


class StatisticalJumpModel:
    def __init__(self, n_states, lam=1.0, n_iter=50, random_state=0):
        self.K = n_states; self.lam = lam; self.n_iter = n_iter; self.rs = random_state

    def fit(self, X):
        X = np.asarray(X, float); T, d = X.shape
        km = KMeans(n_clusters=self.K, n_init=10, random_state=self.rs).fit(X)
        self.mu = km.cluster_centers_.copy()
        s_prev = None
        for _ in range(self.n_iter):
            L = ((X[:, None, :] - self.mu[None, :, :]) ** 2).sum(axis=2)      # (T,K)
            s, obj = _jump_dp(L, self.lam)
            for i in range(self.K):
                if (s == i).any():
                    self.mu[i] = X[s == i].mean(axis=0)
            if s_prev is not None and np.array_equal(s, s_prev):
                break
            s_prev = s
        self.labels_ = s
        self.objective_ = obj
        # diagonal Gaussian pseudo-params per assigned state (for comparable pseudo-LL/BIC + Brier)
        self.var = np.stack([X[s == i].var(axis=0) + 1e-6 if (s == i).any()
                             else X.var(axis=0) + 1e-6 for i in range(self.K)])
        # empirical transition matrix from the path (for the one-step forecast Brier)
        A = np.ones((self.K, self.K))                         # Laplace smoothing
        for t in range(1, T):
            A[s[t - 1], s[t]] += 1
        self.A = A / A.sum(axis=1, keepdims=True)
        return self

    def assign(self, X):
        """Hard assignment on new data via the same DP (uses fitted mu + lam)."""
        X = np.asarray(X, float)
        L = ((X[:, None, :] - self.mu[None, :, :]) ** 2).sum(axis=2)
        s, _ = _jump_dp(L, self.lam)
        return s

    def pseudo_loglik(self, X, labels=None):
        """Gaussian pseudo-LL under each obs's assigned state (comparability only; flagged pseudo)."""
        X = np.asarray(X, float)
        s = self.assign(X) if labels is None else labels
        logB = gauss_logB(X, self.mu, self.var)               # (T,K)
        return float(logB[np.arange(len(X)), s].sum())
