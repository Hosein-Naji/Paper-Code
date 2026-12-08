"""Extracted from Final_Project_Code.ipynb (REVISION_PLAN.md Phase 6). Do not edit by hand;
edit the notebook or re-run scripts. Behavior-identical to the verified pipeline."""
import numpy as np
import pandas as pd
import scipy.optimize as opt


def lag1_autocorr(series: pd.Series) -> float:
    """
    Compute lag‑1 autocorrelation for a 1D array-like. NaNs are ignored.
    Returns NaN when there are fewer than 2 valid observations or zero variance.
    """
    x = np.asarray(series)
    mask = ~np.isnan(x[:-1]) & ~np.isnan(x[1:])
    if mask.sum() < 2:
        return np.nan
    x1 = x[:-1][mask]
    x2 = x[1:][mask]
    if np.std(x1) == 0 or np.std(x2) == 0:
        return np.nan
    return np.corrcoef(x1, x2)[0, 1]

def bipower_variation(x: np.ndarray) -> float:
    """
    Compute bipower variation for a series of returns x.
    Uses daily returns within a period as 'high‑frequency' observations.
    Returns NaN if fewer than 2 observations.
    """
    x = np.asarray(x)
    if len(x) < 2:
        return np.nan
    return (np.pi / 2) * np.sum(np.abs(x[1:]) * np.abs(x[:-1]))

def compute_pc1_variance(date: pd.Timestamp,
                         daily_ret: pd.DataFrame,
                         window: int = 126) -> float:
    """
    For a given date, compute the fraction of variance explained by the first
    principal component of the 126‑day rolling correlation matrix of asset returns.
    NaN is returned if the window has insufficient observations or columns.
    """
    prior_dates = daily_ret.loc[:date].index
    if len(prior_dates) < window:
        return np.nan
    start_date = prior_dates[-window]
    # Select the rolling window of daily returns
    window_returns = daily_ret.loc[start_date:date]
    # Drop assets that are all NaN within the window
    min_obs = int(0.7 * window_returns.shape[0])
    window_returns = window_returns.dropna(axis=1, thresh=min_obs)

    if window_returns.shape[0] < 2 or window_returns.shape[1] < 2:
        return np.nan
    corr = window_returns.corr()
    # Replace any remaining NaNs in correlation with zero
    corr_filled = corr.fillna(0)
    # Eigenvalues in ascending order; last is largest
    eigvals = np.linalg.eigvalsh(corr_filled.values)
    eigvals = np.maximum(eigvals, 0)
    total = eigvals.sum()
    if total <= 0:
        return np.nan
    return eigvals[-1] / total

def construct_feature_set(daily_ret: pd.DataFrame,
                          freq: str,
                          short_window: int = 4,
                          medium_window: int = 13,
                          autocorr_window: int = 8,
                          vol_of_vol_window: int = 8) -> pd.DataFrame:
    """
    Construct return‑based and volatility‑based features for a given resample frequency.
    The function aggregates daily log returns within each period by summation,
    then calculates derived features using rolling windows of the aggregated series.
    """
    
    daily_ew = daily_ret.mean(axis=1, skipna=True)  # EW daily index (was a notebook-global)
    # Aggregate log returns for each asset within periods (sum of daily log returns)
    period_returns = daily_ret.resample(freq).sum(min_count=1)
    # Equal‑weighted return for each period
    ew_returns = period_returns.mean(axis=1, skipna=True)
    # Cross‑sectional dispersion of asset returns
    dispersion = period_returns.std(axis=1, skipna=True)

    # Rolling momentum sums on the equal‑weighted returns
    short_mom  = ew_returns.rolling(window=short_window,  min_periods=short_window).sum()
    medium_mom = ew_returns.rolling(window=medium_window, min_periods=medium_window).sum()

    # Lag‑1 autocorrelation over rolling window
    lag1_aut = ew_returns.rolling(window=autocorr_window).apply(lag1_autocorr, raw=False)

    # Intra‑period return consistency: fraction of days with positive daily index return
    consistency = daily_ew.resample(freq).apply(
        lambda x: (x > 0).sum() / x.notna().sum() if x.notna().sum() > 0 else np.nan
    )

    # Realised variance: sum of squared daily index returns within each period
    rv = daily_ew.resample(freq).apply(lambda x: np.sum(x**2))
    # 63‑day rolling realised variance on daily index returns
    rv_63d = daily_ew.rolling(window=63).apply(lambda x: np.sum(x**2), raw=True)
    rv_63d_period = rv_63d.resample(freq).last().shift(1)
    # Volatility ratio: log(RV_period / RV_63d)
    vol_ratio = np.log(rv / rv_63d_period)

    # Bipower variation and jump ratio
    bv = daily_ew.resample(freq).apply(bipower_variation)
    
    bv_safe = bv.clip(lower=rv * 1e-6).replace(0, np.nan)
    jump_ratio = rv / bv_safe

    # Volatility‑of‑volatility: rolling std of realised variance
    vol_of_vol = rv.rolling(window=vol_of_vol_window).std()

    # PC1 variance explained (computed on each period end date)
    pc1 = ew_returns.index.to_series().apply(
        lambda date: compute_pc1_variance(date, daily_ret)
    )

    # Assemble the feature DataFrame
    features = pd.DataFrame({
        'ew_return': ew_returns,
        'short_momentum': short_mom,
        'medium_momentum': medium_mom,
        'dispersion': dispersion,
        'lag1_autocorr': lag1_aut,
        'consistency': consistency,
        'realized_variance': rv,
        'volatility_ratio': vol_ratio,
        'jump_ratio': jump_ratio,
        'vol_of_vol': vol_of_vol,
        'pc1_variance_explained': pc1
    })
    return features


def compute_pc23_variance(dates, daily_returns, window=126):
    """
    Compute PC2 and PC3 variance explained for each weekly date.
    Returns two pandas Series (PC2, PC3) indexed by dates.
    """
    pc2 = []
    pc3 = []
    for dt in dates:
        prior_dates = daily_returns.loc[:dt].index
        if len(prior_dates) < window:
            pc2.append(np.nan)
            pc3.append(np.nan)
            continue
        start = prior_dates[-window]
        sub = daily_returns.loc[start:dt].dropna(axis=1, how='all')
        min_obs = int(0.7 * sub.shape[0])
        sub = sub.dropna(axis=1, thresh=min_obs)

        if sub.shape[0] < 2 or sub.shape[1] < 3:
            pc2.append(np.nan)
            pc3.append(np.nan)
            continue
        corr = sub.corr().fillna(0)
        eigvals = np.maximum(np.linalg.eigvalsh(corr.values), 0)
        total = eigvals.sum()
        if total <= 0:
            pc2.append(np.nan); pc3.append(np.nan); continue
        # eigvals are ascending
        pc2.append(eigvals[-2] / total)
        pc3.append(eigvals[-3] / total)
    return pd.Series(pc2, index=dates), pd.Series(pc3, index=dates)

def fit_garch11(y):
    """
    Fit a simple GARCH(1,1) on a pandas Series of returns (zero mean).
    Returns estimated parameters (omega, alpha, beta) and fitted sigma2 series.
    """
    r = y.values
    n = len(r)
    # Initial guesses
    omega_init = 0.1 * np.var(r)
    alpha_init = 0.05
    beta_init = 0.9
    bounds = [(1e-8, None), (1e-8, 1.0), (1e-8, 1.0)]
    constraints = [{'type': 'ineq', 'fun': lambda x: 1.0 - x[1] - x[2]}]

    def neg_ll(params):
        omega, alpha, beta = params
        sigma2 = np.empty(n)
        sigma2[0] = np.var(r)
        ll = 0.0
        for t in range(1, n):
            sigma2[t] = omega + alpha * (r[t-1]**2) + beta * sigma2[t-1]
        # Avoid division by zero
        sigma2[sigma2 <= 0] = 1e-8
        ll = 0.5 * np.sum(np.log(2*np.pi*sigma2) + (r**2) / sigma2)
        return ll

    res = opt.minimize(neg_ll, np.array([omega_init, alpha_init, beta_init]),
                       bounds=bounds, constraints=constraints)
    omega, alpha, beta = res.x
    # Construct fitted sigma2
    sigma2 = np.empty(n)
    sigma2[0] = np.var(r)
    for t in range(1, n):
        sigma2[t] = omega + alpha * (r[t-1]**2) + beta * sigma2[t-1]
    return omega, alpha, beta, pd.Series(np.sqrt(sigma2), index=y.index)

def compute_garch_feature(weekly_returns, train_end):
    """
    Fit GARCH(1,1) on training weekly returns (2005-2017) and compute one-step-ahead
    predicted volatility for all dates (shifted by 1).  Returns a pandas Series
    aligned with weekly_returns index.
    """
    train_series = weekly_returns.loc[:train_end].dropna()
    omega, alpha, beta, sigma = fit_garch11(train_series - train_series.mean())
    sigma2 = np.empty(len(weekly_returns))
    sigma2[0] = sigma.iloc[0] ** 2
    mu = train_series.mean()
    for i in range(1, len(weekly_returns)):
        r_prev = weekly_returns.iloc[i-1] - mu
        sigma2[i] = omega + alpha * (r_prev ** 2) + beta * sigma2[i-1]
    sigma_full = pd.Series(np.sqrt(sigma2), index=weekly_returns.index)
    return sigma_full.shift(-1)  # one-step-ahead prediction
