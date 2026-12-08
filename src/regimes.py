"""Stage 1 HMM-joint PRIMARY regime engine (extracted, Phase 6). build_primary_regimes mirrors
the verified notebook Stage-1-Part-3 logic and reproduces regime_labels/forecast artifacts."""
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from .config import (GLOBAL_SEED, JOINT_FEATURES, PRIMARY_K, K_GRID, HMM_TRAIN_END, HMM_VAL_END,
                     HMM_RESTARTS, HMM_MAX_ITER)
from .determinism import set_global_determinism


class GaussianHMMDiagonal:
    """
    Hidden Markov Model with diagonal Gaussian emissions.
    Fits via expectation–maximisation (Baum–Welch) and provides
    log-likelihood, posterior probabilities and hard state assignments.
    """
    def __init__(self, n_states, n_iter=20, tol=1e-4, random_state=None):
        self.n_states = n_states
        self.n_iter = n_iter
        self.tol = tol
        self.random_state = np.random.RandomState(random_state)

    def _initialize_params(self, X):
        n_samples, n_features = X.shape
        # K-means for means initialisation
        kmeans = KMeans(n_clusters=self.n_states, random_state=self.random_state)
        labels = kmeans.fit_predict(X)
        mu = kmeans.cluster_centers_
        var = np.zeros((self.n_states, n_features))
        pi = np.zeros(self.n_states)
        for i in range(self.n_states):
            cluster_data = X[labels == i]
            if len(cluster_data) > 0:
                var[i] = cluster_data.var(axis=0) + 1e-6
                pi[i] = len(cluster_data) / n_samples
            else:
                var[i] = X.var(axis=0) + 1e-6
                pi[i] = 1.0 / self.n_states
        # Random transition matrix, normalised row-wise
        A = self.random_state.rand(self.n_states, self.n_states)
        A /= A.sum(axis=1, keepdims=True)
        return pi, A, mu, var

    def _gauss_diag_pdf(self, X, mu, var):
        """
        Compute emission probabilities for each state under diagonal covariance.
        Returns array B of shape (n_samples, n_states).
        """
        n_samples = X.shape[0]
        n_states, n_features = mu.shape
        B = np.zeros((n_samples, n_states))
        for i in range(n_states):
            diff = X - mu[i]
            exponent = -0.5 * np.sum((diff ** 2) / var[i], axis=1)
            denom = np.sqrt((2 * np.pi) ** n_features * np.prod(var[i]))
            B[:, i] = np.exp(exponent) / denom
        return B + 1e-12  # avoid zeros

    def fit(self, X):
        X = np.asarray(X)
        n_samples, n_features = X.shape
        # Initialise parameters
        self.pi, self.A, self.mu, self.var = self._initialize_params(X)
        prev_loglik = -np.inf
        for iteration in range(self.n_iter):
            # Expectation step: compute alpha, beta, gamma, xi
            B = self._gauss_diag_pdf(X, self.mu, self.var)
            # Forward recursion with scaling
            alpha = np.zeros((n_samples, self.n_states))
            c = np.zeros(n_samples)
            alpha[0] = self.pi * B[0]
            c[0] = alpha[0].sum()
            alpha[0] /= c[0]
            for t in range(1, n_samples):
                alpha[t] = (alpha[t-1] @ self.A) * B[t]
                c[t] = alpha[t].sum()
                if c[t] == 0:
                    c[t] = 1e-12
                alpha[t] /= c[t]
            # Backward recursion with scaling
            beta = np.zeros((n_samples, self.n_states))
            beta[-1] = 1.0
            beta[-1] /= c[-1]
            for t in range(n_samples - 2, -1, -1):
                beta[t] = (self.A @ (B[t+1] * beta[t+1]))
                beta[t] /= c[t]
            # Posterior probabilities
            gamma = alpha * beta
            gamma /= gamma.sum(axis=1, keepdims=True)
            # Xi: joint state probabilities for transitions
            xi = np.zeros((n_samples - 1, self.n_states, self.n_states))
            for t in range(n_samples - 1):
                denom = (alpha[t][:, None] * self.A) * (B[t+1] * beta[t+1])[None, :]
                denom_sum = denom.sum()
                if denom_sum == 0:
                    denom_sum = 1e-12
                xi[t] = denom / denom_sum
            # Maximisation step
            self.pi = gamma[0]
            sum_gamma = gamma[:-1].sum(axis=0)
            sum_xi = xi.sum(axis=0)
            sum_gamma_safe = np.where(sum_gamma > 0, sum_gamma, 1e-12)
            self.A = sum_xi / sum_gamma_safe[:, None]
            for i in range(self.n_states):
                gamma_i = gamma[:, i][:, None]
                total_gamma = gamma_i.sum()
                if total_gamma == 0:
                    total_gamma = 1e-12
                self.mu[i] = (gamma_i * X).sum(axis=0) / total_gamma
                diff = X - self.mu[i]
                self.var[i] = (gamma_i * diff**2).sum(axis=0) / total_gamma + 1e-6
            # Check convergence
            loglik = np.sum(np.log(c))
            if np.abs(loglik - prev_loglik) < self.tol:
                break
            prev_loglik = loglik
        self.loglik_ = loglik
        return self

    def score(self, X):
        """
        Compute the log-likelihood of data X given the fitted model.
        """
        X = np.asarray(X)
        B = self._gauss_diag_pdf(X, self.mu, self.var)
        n_samples = X.shape[0]
        alpha = np.zeros((n_samples, self.n_states))
        c = np.zeros(n_samples)
        alpha[0] = self.pi * B[0]
        c[0] = alpha[0].sum()
        alpha[0] /= c[0]
        for t in range(1, n_samples):
            alpha[t] = (alpha[t-1] @ self.A) * B[t]
            c[t] = alpha[t].sum()
            if c[t] == 0:
                c[t] = 1e-12
            alpha[t] /= c[t]
        return np.sum(np.log(c))

    def predict_proba(self, X):
        """
        Compute posterior state probabilities (soft labels) for each observation in X.
        """
        X = np.asarray(X)
        B = self._gauss_diag_pdf(X, self.mu, self.var)
        n_samples = X.shape[0]
        alpha = np.zeros((n_samples, self.n_states))
        c = np.zeros(n_samples)
        alpha[0] = self.pi * B[0]
        c[0] = alpha[0].sum()
        alpha[0] /= c[0]
        for t in range(1, n_samples):
            alpha[t] = (alpha[t-1] @ self.A) * B[t]
            c[t] = alpha[t].sum()
            if c[t] == 0:
                c[t] = 1e-12
            alpha[t] /= c[t]
        beta = np.zeros((n_samples, self.n_states))
        beta[-1] = 1.0
        beta[-1] /= c[-1]
        for t in range(n_samples - 2, -1, -1):
            beta[t] = (self.A @ (B[t+1] * beta[t+1]))
            beta[t] /= c[t]
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        return gamma

    def predict(self, X):
        """
        Hard label prediction: most likely state at each observation.
        """
        return np.argmax(self.predict_proba(X), axis=1)


def _n_params(K, d):
    return K * (K - 1) + (K - 1) + 2 * K * d


def fit_best_hmm(X, K, restarts=HMM_RESTARTS, n_iter=HMM_MAX_ITER, tol=1e-5):
    best = None
    for s in range(restarts):
        m = GaussianHMMDiagonal(n_states=K, n_iter=n_iter, tol=tol, random_state=s)
        m.fit(X)
        ll = m.score(X)
        if best is None or ll > best[0]:
            best = (ll, m)
    return best[1]


def hmm_filtered(model, X):
    """Causal filtered posteriors P(s_t | obs_1..t) via the scaled forward pass."""
    B = model._gauss_diag_pdf(X, model.mu, model.var)
    n = X.shape[0]
    a = np.zeros((n, model.n_states))
    a[0] = model.pi * B[0]; a[0] /= a[0].sum()
    for t in range(1, n):
        a[t] = (a[t - 1] @ model.A) * B[t]
        s = a[t].sum(); a[t] /= (s if s > 0 else 1e-12)
    return a


def construct_daily_joint_features(daily_returns_panel, book_ret,
                                   medium_window=65, short_window=5, rv_window=5, rv_long_window=63,
                                   pc1_window=126):
    """4.1 (exploratory, v5): daily analog of the weekly JOINT_FEATURES set, built from the
    CONTEMPORANEOUS EW-112 book return (panel['book_ret']) + the 112-asset daily panel (for the
    genuinely cross-sectional PC1 term). No lag is applied here -- exactly like
    construct_feature_set for the weekly engine, lagging happens downstream in panel.py, not in
    the regime fit/label step itself.

    Three of the six weekly features have NO literal daily analog and are explicitly
    SUBSTITUTED (disclosed, not silently reused):
      - 'consistency' (weekly: fraction of days within the week with positive index return) has
        no sub-daily unit -> replaced by the trailing short_window-day fraction of positive days.
      - 'realized_variance' (weekly: sum of squared daily returns WITHIN the week) -> replaced by
        the trailing short_window-day sum of squared daily log book returns.
      - 'medium_momentum' (weekly: 13-WEEK rolling sum) -> re-expressed in trading days
        (13 weeks = 65 trading days) on the daily series, same economic horizon.
    'pc1_variance_explained' needs NO substitution: it is already a cross-sectional daily
    computation (compute_pc1_variance on the 112-asset panel, 126-trading-day window) — the
    weekly engine only ever evaluated it at week-end dates; here it is evaluated every day.
    """
    book_log = np.log1p(pd.Series(np.asarray(book_ret, float), index=daily_returns_panel.index))

    ew_return = book_log
    medium_momentum = book_log.rolling(medium_window, min_periods=medium_window).sum()
    consistency = (book_log > 0).rolling(short_window, min_periods=short_window).mean()
    realized_variance = (book_log ** 2).rolling(rv_window, min_periods=rv_window).sum()
    rv_long = (book_log ** 2).rolling(rv_long_window, min_periods=rv_long_window).sum()
    volatility_ratio = np.log(realized_variance / rv_long.replace(0, np.nan))

    from .data import compute_pc1_variance
    pc1 = pd.Series(
        [compute_pc1_variance(d, daily_returns_panel, window=pc1_window) for d in daily_returns_panel.index],
        index=daily_returns_panel.index)

    return pd.DataFrame({
        'ew_return': ew_return, 'medium_momentum': medium_momentum, 'consistency': consistency,
        'realized_variance': realized_variance, 'volatility_ratio': volatility_ratio,
        'pc1_variance_explained': pc1,
    })


def build_primary_regimes_daily(daily_returns_path='log_returns.parquet', out_dir='outputs',
                                train_end=None, save=True):
    """4.1 (v5/exploratory): DAILY-frequency counterpart of build_primary_regimes -- same K=3,
    same joint (return, vol) feature philosophy (see construct_daily_joint_features), same
    fit-train-only/freeze/emit-full-sample discipline. Writes regime_labels_daily_joint.csv +
    forecast_daily_joint.csv (same schema as the weekly files) + outputs/regime_primary_daily_joint.csv
    (canonical) + outputs/hmm_daily_K_selection.csv. Flagged v5/exploratory -- NOT part of the
    pre-registered v4 primary pipeline; built for the daily-vs-weekly latency comparison (4.2/4.3)
    and the optional daily-engine robustness sweep (4.4)."""
    set_global_determinism(GLOBAL_SEED)
    if train_end is None:
        train_end = HMM_TRAIN_END

    daily_returns = pd.read_parquet(daily_returns_path)
    daily_returns = daily_returns[sorted(daily_returns.columns)]
    availability = daily_returns.notna()
    simple = np.expm1(daily_returns.fillna(0.0))
    book_ret = (simple * availability).sum(axis=1) / availability.sum(axis=1).clip(lower=1)

    feats = construct_daily_joint_features(daily_returns, book_ret).dropna()
    tr = feats.loc[feats.index <= train_end]
    va = feats.loc[(feats.index > train_end) & (feats.index <= HMM_VAL_END)]

    scaler = StandardScaler().fit(tr[JOINT_FEATURES].values)
    Xtr = scaler.transform(tr[JOINT_FEATURES].values)
    Xva = scaler.transform(va[JOINT_FEATURES].values)
    d, Ntr = Xtr.shape[1], len(Xtr)
    sel = []
    for K in K_GRID:
        m = fit_best_hmm(Xtr, K)
        ll_tr, ll_va, p = m.score(Xtr), m.score(Xva), _n_params(K, d)
        sel.append(dict(K=K, train_LL=ll_tr, val_LL=ll_va, n_params=p, BIC_train=-2 * ll_tr + p * np.log(Ntr)))
    sel_df = pd.DataFrame(sel)

    model = fit_best_hmm(Xtr, PRIMARY_K)
    rv = JOINT_FEATURES.index('realized_variance')
    remap = {int(o): n for n, o in enumerate(np.argsort(model.mu[:, rv]))}

    Xf = scaler.transform(feats[JOINT_FEATURES].values)
    filt = hmm_filtered(model, Xf)
    smoo = model.predict_proba(Xf)
    fc = np.vstack([model.pi @ model.A, filt[:-1] @ model.A])

    def relab(P):
        o = np.zeros_like(P)
        for a, b in remap.items():
            o[:, b] = P[:, a]
        return o

    def ent(P):
        P = np.clip(P, 1e-12, 1.0)
        return -(P * np.log(P)).sum(1) / np.log(P.shape[1])

    filt, smoo, fc = relab(filt), relab(smoo), relab(fc)
    K = PRIMARY_K
    canon = pd.DataFrame(index=feats.index)
    for i in range(K):
        canon['p_regime_%d' % i] = filt[:, i]
        canon['p_smoothed_%d' % i] = smoo[:, i]
        canon['pred_p_regime_%d' % i] = fc[:, i]
    canon['hard_label'] = filt.argmax(1)
    canon['hard_smoothed'] = smoo.argmax(1)
    canon['pred_hard_label'] = fc.argmax(1)
    canon['entropy_filtered'] = ent(filt)
    canon['entropy_forecast'] = ent(fc)
    canon.index.name = 'date'

    if save:
        os.makedirs(out_dir, exist_ok=True)
        def atomic(df, p, **kw):
            t = p + '.tmp'; df.to_csv(t, **kw); os.replace(t, p)
        sel_df.to_csv(os.path.join(out_dir, 'hmm_daily_K_selection.csv'), index=False)
        atomic(canon, os.path.join(out_dir, 'regime_primary_daily_joint.csv'))
        cols = ['p_regime_%d' % i for i in range(K)]
        pcols = ['pred_p_regime_%d' % i for i in range(K)]
        atomic(canon[cols + ['hard_label']], 'regime_labels_daily_joint.csv')
        atomic(canon[pcols + ['pred_hard_label']], 'forecast_daily_joint.csv')
    return canon, sel_df


def build_primary_regimes(features_path='features_weekly.csv', out_dir='outputs', save=True):
    """Fit HMM-joint on TRAIN only, freeze, emit filtered posteriors + native one-step forecast.
    Writes outputs/regime_primary_weekly_joint.csv (canonical) + regime_labels_weekly_joint.csv +
    forecast_weekly_joint.csv (RL-consumed). Returns (canonical_df, k_selection_df)."""
    set_global_determinism(GLOBAL_SEED)
    wk = pd.read_csv(features_path, index_col=0, parse_dates=True).ffill().dropna()
    tr = wk.loc[wk.index <= HMM_TRAIN_END]
    va = wk.loc[(wk.index > HMM_TRAIN_END) & (wk.index <= HMM_VAL_END)]
    scaler = StandardScaler().fit(tr[JOINT_FEATURES].values)
    Xtr = scaler.transform(tr[JOINT_FEATURES].values)
    Xva = scaler.transform(va[JOINT_FEATURES].values)
    d, Ntr = Xtr.shape[1], len(Xtr)
    sel = []
    for K in K_GRID:
        m = fit_best_hmm(Xtr, K)
        ll_tr, ll_va, p = m.score(Xtr), m.score(Xva), _n_params(K, d)
        sel.append(dict(K=K, train_LL=ll_tr, val_LL=ll_va, n_params=p, BIC_train=-2 * ll_tr + p * np.log(Ntr)))
    sel_df = pd.DataFrame(sel)

    model = fit_best_hmm(Xtr, PRIMARY_K)
    rv = JOINT_FEATURES.index('realized_variance')
    remap = {int(o): n for n, o in enumerate(np.argsort(model.mu[:, rv]))}
    full = wk.copy()
    Xf = scaler.transform(full[JOINT_FEATURES].values)
    filt = hmm_filtered(model, Xf)
    smoo = model.predict_proba(Xf)
    fc = np.vstack([model.pi @ model.A, filt[:-1] @ model.A])

    def relab(P):
        o = np.zeros_like(P)
        for a, b in remap.items():
            o[:, b] = P[:, a]
        return o

    def ent(P):
        P = np.clip(P, 1e-12, 1.0)
        return -(P * np.log(P)).sum(1) / np.log(P.shape[1])

    filt, smoo, fc = relab(filt), relab(smoo), relab(fc)
    K = PRIMARY_K
    canon = pd.DataFrame(index=full.index)
    for i in range(K):
        canon['p_regime_%d' % i] = filt[:, i]
        canon['p_smoothed_%d' % i] = smoo[:, i]
        canon['pred_p_regime_%d' % i] = fc[:, i]
    canon['hard_label'] = filt.argmax(1)
    canon['hard_smoothed'] = smoo.argmax(1)
    canon['pred_hard_label'] = fc.argmax(1)
    canon['entropy_filtered'] = ent(filt)
    canon['entropy_forecast'] = ent(fc)
    canon.index.name = 'date'

    if save:
        os.makedirs(out_dir, exist_ok=True)
        def atomic(df, p, **kw):
            t = p + '.tmp'; df.to_csv(t, **kw); os.replace(t, p)
        sel_df.to_csv(os.path.join(out_dir, 'hmm_K_selection.csv'), index=False)
        atomic(canon, os.path.join(out_dir, 'regime_primary_weekly_joint.csv'))
        cols = ['p_regime_%d' % i for i in range(K)]
        pcols = ['pred_p_regime_%d' % i for i in range(K)]
        # These two slim RL-consumed files are intentionally always written to the REPO ROOT
        # (not out_dir): config.yaml's regime_labels/forecast paths and src/rl/panel.py's readers
        # are root-relative by design, independent of where the detailed canonical/diagnostic
        # out_dir output lands. Do not parametrize this by out_dir -- see run_tests.py's
        # test_regime_leakage for why (it must not touch these production files; it checks the
        # in-memory `canon` return value instead of writing here at all).
        atomic(canon[cols + ['hard_label']], 'regime_labels_weekly_joint.csv')
        atomic(canon[pcols + ['pred_hard_label']], 'forecast_weekly_joint.csv')
    return canon, sel_df
