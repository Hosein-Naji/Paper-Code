"""ENHANCEMENT_PLAN_R1w_Rev3.5 §III -- Rev 3.5 CANDIDATE feature builders.

Kept DELIBERATELY SEPARATE from build_sleeve_panel: Rev 3.5 is NOT adopted (adoption is an
analyze-chat decision after the F1-F6 screens), so screening these candidates must not be able to
change the live obs/panel or the running/frozen arms. On adoption these same builders wire into
build_sleeve_panel (obs change => all-six BC re-gen, per F5).

Block (§III.2, uniform across all arms incl. placebos):
  - per-sleeve mom63 (6)   : availability-weighted 63d cumulative log return per sleeve
  - book 12-1 momentum (1) : availability-EW book cumulative log return over [t-252, t-21)
  - range-vol (1)          : ONE Yang-Zhang variant (added with the OHLC screens; F6b adjudicates)
  - optional O-x transform : cross-sectionally demean sleeve mom63 (relative strength; +0 dims)

Design contract (F3 leakage): every builder is TRAILING-window + shift(lag) so the value at day i
uses only data through day i-lag. Builders take frames/arrays as ARGUMENTS (no file reads) so the
F3 truncation-invariance test can recompute them on truncated inputs and assert bitwise equality.
The aggregation convention (availability-weighted mean over live sleeve names) is byte-identical to
the panel's existing sleeve_mom21 (src/rl/sleeve_panel.py) so mom63 is a like-for-like sibling.
"""
import numpy as np
import pandas as pd

from .panel import compute_per_asset_rolling_features


def _sleeve_aggregate(per_asset, availability_values, members):
    """Availability-weighted mean of a (T, N) per-asset array over each sleeve's members -> (T, 6).
    Identical convention to sleeve_panel.build_sleeve_panel's sleeve_mom21 aggregation."""
    out = np.zeros((per_asset.shape[0], len(members)), np.float64)
    for k, mem in enumerate(members):
        w = availability_values[:, mem]
        wsum = w.sum(1)
        wsum[wsum == 0] = 1.0
        out[:, k] = (np.nan_to_num(per_asset[:, mem]) * w).sum(1) / wsum
    return out


def sleeve_mom63(dr_filled, availability, members, lag=1, demean=False):
    """Per-sleeve availability-weighted 63-trading-day cumulative log return, obs-lagged by `lag`.
    demean=True applies the optional O-x cross-sectional demeaning (relative-strength encoding)."""
    _, mom63, _, _ = compute_per_asset_rolling_features(dr_filled)
    mom63 = mom63.shift(lag).values
    av = np.asarray(availability, float)
    out = _sleeve_aggregate(mom63, av, members)
    if demean:
        out = out - out.mean(axis=1, keepdims=True)
    return out.astype(np.float32)


def book_12_1_momentum(dr_filled, availability, lag=1):
    """Availability-EW book 12-1 momentum: cumulative log return over [t-252, t-21) -- the standard
    12-month-minus-1-month trend (Jegadeesh-Titman skip), obs-lagged by `lag`. Returns a (T,) array."""
    simple = np.expm1(dr_filled)
    denom = availability.sum(1).clip(lower=1.0)
    book_ret = (simple * availability).sum(1) / denom
    book_log = np.log1p(book_ret)
    m252 = book_log.rolling(252, min_periods=252).sum()
    m21 = book_log.rolling(21, min_periods=21).sum()
    return (m252 - m21).shift(lag).to_numpy(dtype=np.float32)


def yang_zhang_vol(open_, high, low, close, window=21):
    """Yang-Zhang (2000) rolling DAILY volatility from OHLC prices (Series -> Series, or per-column
    DataFrame -> DataFrame). Drift-independent minimum-variance combination of the overnight
    (open-vs-prev-close), open-to-close, and Rogers-Satchell range variances. NaN over the burn-in.
    Degenerate cases (known-answer tested): constant OHLC -> 0; O=H=L=C -> close-to-close std;
    pure symmetric intraday range -> sqrt((1-k)*(u^2+d^2))."""
    lo_, lh, ll, lc = np.log(open_), np.log(high), np.log(low), np.log(close)
    o_ret = lo_ - lc.shift(1)                      # overnight (open vs previous close)
    u = lh - lo_                                   # high  - open
    d = ll - lo_                                   # low   - open
    cc = lc - lo_                                  # close - open
    rs = u * (u - cc) + d * (d - cc)               # Rogers-Satchell (per day)
    n = window
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    var_o = o_ret.rolling(n, min_periods=n).var(ddof=1)
    var_c = cc.rolling(n, min_periods=n).var(ddof=1)
    var_rs = rs.rolling(n, min_periods=n).mean()
    yz_var = var_o + k * var_c + (1.0 - k) * var_rs
    return np.sqrt(yz_var.clip(lower=0.0))


def mean_constituent_yz(open_df, high_df, low_df, close_df, availability, window=21, lag=1):
    """v2 range-vol: cross-constituent availability-weighted mean per-name Yang-Zhang vol -> (T,)
    daily series, obs-lagged. Averages only over names with a finite YZ that day (BK etc. excluded)."""
    yz = yang_zhang_vol(open_df, high_df, low_df, close_df, window).values
    av = np.asarray(availability, float)
    good = np.isfinite(yz)
    wsum = (av * good).sum(1); wsum[wsum == 0] = 1.0
    mean_yz = (np.where(good, yz, 0.0) * av).sum(1) / wsum
    return pd.Series(mean_yz, index=close_df.index).shift(lag)


def load_candidate_features(demean=False):
    """Convenience file-backed loader for the screens (F4/F5/F6a). Reads the frozen inputs read-only;
    returns candidate arrays aligned to the log_returns grid + the sleeve membership."""
    dr = pd.read_parquet('log_returns.parquet')
    dr = dr[sorted(dr.columns)]
    avail = (pd.read_parquet('availability_mask.parquet')
             .reindex(index=dr.index, columns=dr.columns).astype(float))
    dr_filled = dr.fillna(0.0)
    from .sleeve_panel import load_sleeve_members
    members = load_sleeve_members(list(dr.columns))
    return dict(
        dates=dr.index, members=members,
        sleeve_mom63=sleeve_mom63(dr_filled, avail, members, demean=demean),
        book_12_1=book_12_1_momentum(dr_filled, avail),
    )
