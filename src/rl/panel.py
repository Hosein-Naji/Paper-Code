"""Extracted from Final_Project_Code.ipynb (REVISION_PLAN.md Phase 6). Do not edit by hand;
edit the notebook or re-run scripts. Behavior-identical to the verified pipeline."""
import numpy as np
import pandas as pd
from ..config import *
from ..data import compute_pc23_variance, compute_garch_feature


# =====================================================================================
# Stage 3 data loading & master panel construction
#
# Builds ONE big, fully-aligned daily panel (computed once, not per seed/variant) that
# PortfolioEnv just slices into. This addresses the handoff doc's flagged issue of
# PC2/PC3 (and GARCH) being recomputed from scratch inside the env on every seed.
#
# ASSUMPTIONS THAT NEED VERIFICATION AGAINST YOUR REAL FILES (flagged inline below):
#   1. forecast_weekly_joint.csv is indexed by the TARGET week being predicted (i.e. the
#      row dated Friday W already holds the prediction *for* week W, made using data
#      available through Friday W-1). If it's instead indexed by the *issue* date, flip
#      FORECAST_INDEXED_BY_TARGET_WEEK to False below -- getting this backwards either
#      leaks future info or wastes a week of the forecast's lead time.
#   2. log_returns.parquet has a date index and one column per asset; NaN = unavailable
#      that day. If a separate availability-mask parquet exists, it's used instead.
#   3. features_weekly.csv contains (at least) the columns:
#      short_momentum, volatility_ratio, vol_of_vol, lag1_autocorr, ew_return
#   4. regime_labels_weekly_joint.csv has columns p_regime_0..2, hard_label
#   5. macro_features_weekly.csv has columns: credit_spread, yield_curve,
#      financial_stress, vix, vix_change  (matches handoff doc Section 6)
# =====================================================================================

FORECAST_INDEXED_BY_TARGET_WEEK = True  # see assumption (1) above -- VERIFY THIS

MACRO_DAILY_COLUMNS = ['vix', 'vix_change', 'credit_spread', 'yield_curve', 'financial_stress']


def load_availability_mask(daily_returns):
    """Try a dedicated availability-mask parquet; fall back to notna(daily_returns)."""
    try:
        avail = pd.read_parquet('availability_mask.parquet')
        avail = avail.reindex(index=daily_returns.index, columns=daily_returns.columns)
        print("Loaded availability_mask.parquet")
    except FileNotFoundError:
        avail = daily_returns.notna()
        print("availability_mask.parquet not found -- derived availability from "
              "notna(daily_returns) instead.")
    return avail.astype(np.float32)


def lag_and_align(weekly_df, daily_index, lag_weeks=1):
    """
    Implements the locked no-look-ahead timing rule: for any day within week W, use
    Friday of week (W - lag_weeks)'s value. shift(lag_weeks) on the weekly-indexed
    df, then forward-fill onto the daily index.
    """
    shifted = weekly_df.shift(lag_weeks)
    return shifted.reindex(daily_index, method='ffill')


def load_macro_daily_aligned(macro_weekly, daily_index):
    """
    Prefer a true daily macro file if one exists and actually covers the full date
    range needed. Otherwise (current known state, per conversation: the daily file
    you have only covers 2023-2025) fall back to forward-filling the weekly file
    across each day of the week -- which is the standard, defensible treatment for
    any macro series that wasn't intra-week volatile at the source anyway, and a
    documented approximation (not a true daily signal) for VIX/credit-spread/yield-
    curve specifically.
    """
    try:
        macro_daily = pd.read_csv('macro_features_daily.csv', index_col=0, parse_dates=True)
        covers_full_range = (macro_daily.index.min() <= TRAIN_START + pd.Timedelta(days=30)
                              and macro_daily.index.max() >= TEST_END - pd.Timedelta(days=30))
        if covers_full_range:
            print("Using real macro_features_daily.csv (full date range confirmed).")
            # LEAKAGE FIX (post-300k audit #2): lag daily macro by 1 trading day. Same-day macro
            # (esp. vix_change, corr -0.68 with the day's market return) leaks the return being
            # earned; the agent must see only macro through day i-1 when deciding day i.
            return macro_daily.reindex(daily_index, method='ffill').shift(1)
        else:
            print(f"WARNING: macro_features_daily.csv found but only spans "
                  f"{macro_daily.index.min().date()} to {macro_daily.index.max().date()} -- "
                  f"does not cover the required {TRAIN_START.date()} to {TEST_END.date()}. "
                  f"Falling back to forward-filled weekly macro for the full range.")
    except FileNotFoundError:
        print("macro_features_daily.csv not found -- forward-filling macro_features_weekly.csv "
              "to daily resolution instead. NOTE: this means VIX/credit-spread/yield-curve will "
              "repeat the same value for all 5 trading days of each week, losing true intra-week "
              "variation. Recommended fix: re-pull VIXCLS / BAMLH0A0HYM2 / T10Y2Y at native daily "
              "frequency from FRED (no resampling needed -- they're daily at the source).")
    # Friday-of-week-W-1 timing rule applies to the macro block too (Block F), same as
    # everything else that isn't an explicit forward-looking forecast.
    return lag_and_align(macro_weekly, daily_index, lag_weeks=1)


def compute_per_asset_rolling_features(daily_returns):
    """Block A per-asset features: mom21, mom63 (cumulative log return), vol21, vol63
    (rolling std of daily log returns). Trailing windows only -- no look-ahead."""
    mom21 = daily_returns.rolling(21, min_periods=21).sum()
    mom63 = daily_returns.rolling(63, min_periods=63).sum()
    vol21 = daily_returns.rolling(21, min_periods=21).std()
    vol63 = daily_returns.rolling(63, min_periods=63).std()
    return mom21, mom63, vol21, vol63


def build_pc23_and_garch_weekly(daily_returns, weekly_index, weekly_ew_return,
                                 cache_path='pc23_cache.parquet'):
    """
    Computes PC2/PC3 variance-explained (cell 46's compute_pc23_variance, reused as-is)
    and the expanding-window GARCH(1,1) one-step-ahead forecast (cell 46's
    compute_garch_feature, reused as-is) ONCE on the weekly grid, and caches PC2/3 to
    disk so re-running doesn't recompute the O(n * window) eigendecomposition loop
    every time. pc23_cache.parquet does NOT currently exist (confirmed in handoff doc)
    -- this builds it for the first time.
    """
    try:
        cached = pd.read_parquet(cache_path)
        if cached.index.equals(weekly_index):
            print(f"Loaded cached PC2/PC3 from {cache_path}")
            pc2, pc3 = cached['pc2'], cached['pc3']
        else:
            raise ValueError("cache index mismatch, recomputing")
    except (FileNotFoundError, ValueError):
        print("Computing PC2/PC3 (126 trading-day rolling correlation) -- this is the slow "
              "eigendecomposition loop, runs once and is cached.")
        pc2, pc3 = compute_pc23_variance(weekly_index, daily_returns, window=126)
        pd.DataFrame({'pc2': pc2, 'pc3': pc3}).to_parquet(cache_path)
        print(f"Cached PC2/PC3 to {cache_path}")

    garch_sigma = compute_garch_feature(weekly_ew_return, TRAIN_END)
    return pc2, pc3, garch_sigma


def build_fp_corr_features(daily_returns_filled, availability, book_log,
                           cache_path='fp_corr_cache.parquet', window=63):
    """FP-1 §3 correlation-structure features (all trailing-window, then SHIFTED 1 day so the
    obs for day i uses info through i-1; unavailable names zeroed):
      corr_book63  (T, N): per-asset trailing-63d correlation with the EW book log return
                   (cross-sectional dependence feature; DeepTrader market-aware scoring,
                   Wang et al. 2021)
      avg_corr63   (T,):  average pairwise correlation of the trailing-63d window over the
                   names available at t (correlation-regime structure; Longin & Solnik 2001)
      pc1_share63  (T,):  PC1 variance share (largest eigenvalue / trace) of the same
                   correlation matrix
    The daily eigendecomposition loop is slow (runs once) and cached to fp_corr_cache.parquet."""
    idx = daily_returns_filled.index
    cols = list(daily_returns_filled.columns)
    try:
        cached = pd.read_parquet(cache_path)
        if cached.index.equals(idx) and list(cached.columns) == cols + ['__avg_corr63', '__pc1_share63']:
            print(f"Loaded cached FP corr features from {cache_path}")
            corr_book = cached[cols]
            avg_corr = cached['__avg_corr63']
            pc1_share = cached['__pc1_share63']
            return corr_book, avg_corr, pc1_share
        print("fp_corr_cache.parquet index/columns mismatch -- recomputing.")
    except (FileNotFoundError, OSError):
        pass

    print("Computing FP corr features (63d rolling corr-to-book + daily pairwise-corr "
          "eigendecomposition loop) -- runs once and is cached ...")
    corr_book = daily_returns_filled.rolling(window, min_periods=window).corr(book_log)
    R = daily_returns_filled.values
    av = availability.values
    T = len(idx)
    avg_corr = np.zeros(T)
    pc1_share = np.zeros(T)
    for t in range(window - 1, T):
        live = np.where(av[t] > 0)[0]
        if len(live) < 3:
            continue
        Wd = R[t - window + 1: t + 1][:, live]
        sd = Wd.std(axis=0)
        keep = sd > 1e-12
        if keep.sum() < 3:
            continue
        C = np.corrcoef(Wd[:, keep].T)
        n = C.shape[0]
        avg_corr[t] = (C.sum() - n) / (n * (n - 1))
        ev = np.linalg.eigvalsh(C)
        pc1_share[t] = float(ev[-1]) / n
    avg_corr = pd.Series(avg_corr, index=idx)
    pc1_share = pd.Series(pc1_share, index=idx)

    out = corr_book.copy()
    out['__avg_corr63'] = avg_corr
    out['__pc1_share63'] = pc1_share
    out.to_parquet(cache_path)
    print(f"Cached FP corr features to {cache_path}")
    return corr_book, avg_corr, pc1_share


def max_contemporaneous_corr(panel, period='test'):
    """Leak detector: max |corr| of ANY observed feature with the SAME-DAY return (a properly-lagged
    feature cannot be strongly correlated). Probes aggregate blocks C/D/E/F vs the same-day market
    return and per-asset mom/vol vs same-day asset returns. Small (<~0.15) = no contemporaneous leak."""
    ti = panel[f'{period}_idx']; ti = ti[ti >= panel['valid_start_idx']]
    ret = np.expm1(panel['daily_returns']); av = panel['availability']
    ew = np.array([(ret[i] * av[i]).sum() / max(av[i].sum(), 1) for i in ti])
    worst = 0.0
    # aggregate blocks + the regime TREATMENT variables themselves (reviewer hardening: the regime
    # probabilities are lagged by construction, but a residual leak there would be thesis-invalidating,
    # so certify them like everything else)
    for blk in ('block_C', 'block_D', 'block_E', 'block_F',
                'soft_forecast', 'soft_regime_t1', 'soft_regime_t2'):
        M = panel[blk]
        for j in range(M.shape[1]):
            col = np.array([M[i][j] for i in ti])
            if col.std() > 0:
                worst = max(worst, abs(np.corrcoef(col, ew)[0, 1]))
    for feat in ('mom21', 'mom63', 'vol21', 'vol63'):
        F = panel[feat]
        xs = np.concatenate([F[i][av[i] > 0] for i in ti])
        ys = np.concatenate([ret[i][av[i] > 0] for i in ti])
        worst = max(worst, abs(np.corrcoef(xs, ys)[0, 1]))
    # v4 sizer arm: probe the market-level book features vs the same-day book return too
    for feat in ('book_mom21', 'book_mom63', 'book_vol21', 'book_vol63'):
        if feat in panel:
            col = np.asarray([panel[feat][i] for i in ti], float)
            if col.std() > 0:
                worst = max(worst, abs(np.corrcoef(col, ew)[0, 1]))
    # FP-1: correlation-structure scalars + calibrated regime blocks + soft-derived scalars
    for feat in ('avg_corr63', 'pc1_share63', 'fp_entropy_t1', 'fp_dp_l1', 'fp_switch_flag'):
        if feat in panel:
            col = np.asarray([panel[feat][i] for i in ti], float)
            if col.std() > 0:
                worst = max(worst, abs(np.corrcoef(col, ew)[0, 1]))
    for blk in ('fp_soft_forecast', 'fp_soft_t1', 'fp_soft_t2'):
        if blk in panel:
            M = panel[blk]
            for j in range(M.shape[1]):
                col = np.array([M[i][j] for i in ti])
                if col.std() > 0:
                    worst = max(worst, abs(np.corrcoef(col, ew)[0, 1]))
    if 'corr_book63' in panel:
        F = panel['corr_book63']
        xs = np.concatenate([F[i][av[i] > 0] for i in ti])
        ys = np.concatenate([ret[i][av[i] > 0] for i in ti])
        worst = max(worst, abs(np.corrcoef(xs, ys)[0, 1]))
    return float(worst)


def _block_permutation(T, block=20, seed=20260707):
    """Circular block permutation of range(T): split into contiguous blocks of ~`block` days and
    permute block order (fixed seed). Preserves the exact multiset of rows (marginals) and
    within-block autocorrelation/dwell up to `block`, while decorrelating from the return series.
    Iteration-5b placebo construction (§Step 2)."""
    rng = np.random.RandomState(seed)
    starts = list(range(0, T, block))
    blocks = [np.arange(s, min(s + block, T)) for s in starts]
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])


def _train_val_test_bounds(daily_index):
    """Contiguous [start, end) index ranges for train/val/test covering the grid (train includes the
    pre-valid burn-in; assumes the standard contiguous train < val < test date ordering)."""
    va = int(np.searchsorted(daily_index, VAL_START))
    te = int(np.searchsorted(daily_index, TEST_START))
    return [(0, va), (va, te), (te, len(daily_index))]


def _block_permutation_within(T, period_bounds, block=20, seed=20260707):
    """Rev 3.6a R12-remedy: block-shuffle WITHIN each contiguous period range independently -- NEVER
    across train/val/test. Preserves EACH period's exact marginals and eliminates cross-period token
    bleed (the global _block_permutation pulled ~23% test-origin regime tokens into train-period
    placebo observations -- a protocol deviation). Same fixed-seed circular-block scheme per range;
    identity for any position outside all ranges."""
    rng = np.random.RandomState(seed)
    perm = np.arange(T)
    for (s, e) in period_bounds:
        n = e - s
        if n <= 0:
            continue
        starts = list(range(0, n, block))
        blocks = [np.arange(s + b, s + min(b + block, n)) for b in starts]
        order = rng.permutation(len(blocks))
        perm[s:e] = np.concatenate([blocks[i] for i in order])
    return perm


def _circular_shift_within(T, period_bounds, offset):
    """Rev 3.6a R13 (M3b): CIRCULAR-SHIFT the regime channel by integer `offset` trading days WITHIN each
    contiguous period range independently (wraparound), NEVER across train/val/test. Same gather semantics
    as _block_permutation_within (regime_arr[perm]) -- so it drops into the identical placebo/M3 injection
    point. Within a period [s, e) of length n, position s+j takes the value at s + ((j + offset) mod n),
    realizing regime_channel[t] <- regime_channel[(t + offset) mod T_period]. A pure cyclic rotation is a
    bijection on each period => marginals preserved EXACTLY and dwell/autocorrelation preserved up to the
    SINGLE wrap seam (one run split at the wrap point) -- unlike the block shuffle, which shortens dwell.
    `offset` is a fixed integer (frozen M3b schedule); identity for any index outside all ranges."""
    perm = np.arange(T)
    off = int(offset)
    for (s, e) in period_bounds:
        n = e - s
        if n <= 0:
            continue
        j = np.arange(n)
        perm[s:e] = s + ((j + off) % n)
    return perm


def panel_hash(panel, keys=None):
    """Rev 3.6a R14 (pilot-blocker primitive): deterministic content fingerprint of a built panel. Two
    panels built from the same data + engine + placebo hash identically; ANY drift (data bytes, lag,
    placebo shuffle, engine, dtype/shape) changes it. The R14 invariant is: the BC-generation panel hash
    MUST equal the training-launch panel hash PER ARM (wired fail-closed into resolved_config.json by
    Phase 0.2). Hashes every np.ndarray value sorted by key (name + dtype + shape + C-contiguous bytes)
    plus the placebo flag and date-grid extent; `keys` restricts to a subset (e.g. one arm's obs block)."""
    import hashlib as _hl
    h = _hl.sha256()
    ks = sorted(k for k, v in panel.items() if isinstance(v, np.ndarray)) if keys is None else sorted(keys)
    for k in ks:
        v = np.ascontiguousarray(panel[k])
        h.update(k.encode()); h.update(str(v.dtype).encode()); h.update(str(v.shape).encode()); h.update(v.tobytes())
    # R9 §1: obs_clip_bounds is a dict {arm: (lo, hi)} -> previously EXCLUDED (not an np.ndarray), so the
    # runtime-recomputed, arm-dependent observation scaling was unhashed and assert_bc_panel_hash could not
    # detect BC-vs-training clip-bound drift. Serialise to a canonical float64 ndarray of
    # (arm_index, channel_index, lo, hi) rows sorted by arm name then channel, and hash it via the SAME
    # ndarray path (no dict-serialisation branch; no dependence on dict ordering or float repr).
    if keys is None:
        ocb = panel.get('obs_clip_bounds', None)
        if ocb is not None:
            rows = []
            for ai, arm in enumerate(sorted(ocb)):
                lo = np.asarray(ocb[arm][0], np.float64); hi = np.asarray(ocb[arm][1], np.float64)
                for ci in range(len(lo)):
                    rows.append((float(ai), float(ci), float(lo[ci]), float(hi[ci])))
            arr = np.ascontiguousarray(np.asarray(rows, np.float64))
            h.update(b'obs_clip_bounds'); h.update(str(arr.dtype).encode())
            h.update(str(arr.shape).encode()); h.update(arr.tobytes())
        # R9 §3.1 hash-coverage remedy: the other env-consumed non-ndarray inputs. valid_start_idx (the
        # burn-in gate -- gates WHICH rows the env uses but changes no array, so it was a genuine uncaught
        # gap) and sleeve_members (the sleeve->asset map the env uses directly for weight construction).
        # NOT hashed here, justified out of scope: asset_order (column identity is fixed by the sorted
        # log_returns columns, covered by the log_returns manifest md5) and the full dates sequence (only
        # the extent is hashed; a middle insertion/deletion changes every array's length, already caught).
        vsi = panel.get('valid_start_idx', None)
        if vsi is not None:
            h.update(('valid_start_idx=%d' % int(vsi)).encode())
        mem = panel.get('sleeve_members', None)
        if mem is not None:
            for si, m in enumerate(mem):
                ma = np.ascontiguousarray(np.asarray(m, np.int64))
                h.update(('sleeve_members_%d' % si).encode()); h.update(str(ma.shape).encode()); h.update(ma.tobytes())
    h.update(('placebo=' + str(panel.get('placebo', None))).encode())
    d = panel.get('dates', None)
    if d is not None:
        h.update(('dates=%d:%s:%s' % (len(d), str(d[0]), str(d[-1]))).encode())
    return h.hexdigest()


def build_master_panel(regime_engine=None, fp_features=None, placebo=None):
    """
    Loads everything and returns a dict of daily-aligned numpy arrays ready for
    PortfolioEnv to slice by date range. Run ONCE per notebook session, not per seed.

    regime_engine: None (-> config REGIME_ENGINE, default 'weekly') | 'weekly' | 'daily'.
    'daily' is the v5/EXPLORATORY arm (4.4): sources the soft/hard regime blocks from
    regime_labels_daily_joint.csv / forecast_daily_joint.csv (src.regimes.build_primary_regimes_daily)
    instead of the weekly files. Everything else (book/mom/vol/macro blocks, splits, HMM fit
    itself) is identical regardless of engine -- only the regime observation source changes.

    fp_features: None (-> True iff config arm == 'full_portfolio') | bool. When True, adds the
    FP-1 blocks (DESIGN_FP1.md §3): corr_book63 / avg_corr63 / pc1_share63, temperature-CALIBRATED
    regime probability blocks (fp_soft_*), entropy/belief-change scalars and the hard switch flag.
    Existing keys are untouched so the frozen v3/v4/v5 arms are byte-identical.
    """
    regime_engine = (regime_engine or REGIME_ENGINE)
    assert regime_engine in ('weekly', 'daily'), f"regime_engine must be 'weekly' or 'daily', got {regime_engine!r}"
    fp_features = (ARM == 'full_portfolio') if fp_features is None else bool(fp_features)
    # --- raw daily data ---
    daily_returns = pd.read_parquet('log_returns.parquet')
    daily_returns = daily_returns[sorted(daily_returns.columns)]  # deterministic asset order
    asset_order = list(daily_returns.columns)
    assert len(asset_order) == NUM_ASSETS, (
        f"Expected {NUM_ASSETS} assets in log_returns.parquet, found {len(asset_order)}. "
        f"Fix NUM_ASSETS in the config cell or check the parquet file.")
    daily_index = daily_returns.index

    availability = load_availability_mask(daily_returns)
    daily_returns_filled = daily_returns.fillna(0.0)  # NaN return -> 0 contribution; weight already 0 via availability

    mom21, mom63, vol21, vol63 = compute_per_asset_rolling_features(daily_returns_filled)
    # LEAKAGE FIX (post-300k audit): the rolling momentum/vol at row i are INCLUSIVE of day i's
    # return, but the reward is day i's return -> the obs would reveal the return being earned.
    # Lag these per-asset return-derived features by 1 trading day so the obs for day i uses
    # information through day i-1 only. (Regime/macro blocks are already lagged; availability is a
    # tradability mask, not return-bearing.)
    mom21, mom63 = mom21.shift(1), mom63.shift(1)
    vol21, vol63 = vol21.shift(1), vol63.shift(1)

    # --- v4 SIZER arm: availability-aware EW-112 "book" series (DESIGN_v4.md item 2/7) ---
    # book simple return at day i = mean simple return over the names AVAILABLE that day --
    # by construction identical to the EW-112 benchmark series (unit-tested identity), so any
    # sizer-vs-EW difference is pure leverage timing + financing + costs. book_ret is UNLAGGED
    # (it is the P&L series the env consumes at day i, never an observation); the book features
    # below are lagged 1 trading day exactly like block_A (obs for day i = info through i-1).
    simple_rets = np.expm1(daily_returns_filled)
    book_ret = (simple_rets * availability).sum(axis=1) / availability.sum(axis=1).clip(lower=1.0)
    book_log = np.log1p(book_ret)
    book_mom21 = book_log.rolling(21, min_periods=21).sum().shift(1)
    book_mom63 = book_log.rolling(63, min_periods=63).sum().shift(1)
    book_vol21 = book_log.rolling(21, min_periods=21).std().shift(1)
    book_vol63 = book_log.rolling(63, min_periods=63).std().shift(1)

    # --- weekly inputs (block_C/D/E/F are ALWAYS weekly-sourced, regardless of regime_engine --
    # only the soft/hard regime blocks below switch source) ---
    weekly_feats = pd.read_csv('features_weekly.csv', index_col=0, parse_dates=True)
    macro_weekly = pd.read_csv('macro_features_weekly.csv', index_col=0, parse_dates=True)

    # --- regime inputs: weekly (primary/pre-registered) or daily (v5/exploratory, 4.4) ---
    if regime_engine == 'daily':
        regime_src = pd.read_csv('regime_labels_daily_joint.csv', index_col=0, parse_dates=True)
        forecast_src = pd.read_csv('forecast_daily_joint.csv', index_col=0, parse_dates=True)
        regime_lag_unit = 1   # native period = 1 trading day (matches the block_A 1-day lag rule)
    else:
        regime_src = pd.read_csv('regime_labels_weekly_joint.csv', index_col=0, parse_dates=True)
        forecast_src = pd.read_csv('forecast_weekly_joint.csv', index_col=0, parse_dates=True)
        regime_lag_unit = 1   # native period = 1 week (the locked weekly timing rule)
    regime_weekly, forecast_weekly = regime_src, forecast_src   # names kept for the code below

    pc2, pc3, garch_sigma = build_pc23_and_garch_weekly(
        daily_returns_filled, weekly_feats.index, weekly_feats['ew_return'])

    # --- align everything to the daily grid per the locked timing rule ---
    weekly_C = weekly_feats[['short_momentum', 'volatility_ratio', 'vol_of_vol', 'lag1_autocorr']]
    block_C = lag_and_align(weekly_C, daily_index, lag_weeks=1)

    weekly_D = pd.DataFrame({'pc2': pc2, 'pc3': pc3})
    block_D = lag_and_align(weekly_D, daily_index, lag_weeks=1)

    weekly_E = pd.DataFrame({'garch_sigma': garch_sigma})
    # Credibility fix: lag GARCH like the other weekly blocks so a day in week W uses only info
    # through Friday W-1. (The prior shift(-1)+ffill leaked week-W realized vol on Fridays.)
    block_E = lag_and_align(garch_sigma.to_frame('garch_sigma'), daily_index, lag_weeks=1)

    block_F = load_macro_daily_aligned(macro_weekly, daily_index)
    block_F = block_F.reindex(columns=MACRO_DAILY_COLUMNS)

    dow_onehot = pd.get_dummies(daily_index.dayofweek).reindex(columns=range(5), fill_value=0)
    dow_onehot.index = daily_index

    # lag_and_align is frequency-agnostic (.shift(N) moves N native rows of the SOURCE df, whatever
    # its frequency): for regime_engine='weekly' this lags by N weeks (the locked timing rule);
    # for 'daily' it lags by N trading days (matching the block_A 1-day lag convention). The "t2"
    # lookback is always 2 native periods back, in whichever unit the engine natively operates.
    regime_cols = [f'p_regime_{k}' for k in range(REGIME_K)]
    if FORECAST_INDEXED_BY_TARGET_WEEK:
        block_H_soft = forecast_weekly[[f'pred_{c}' for c in regime_cols]].reindex(
            daily_index, method='ffill')
    else:
        block_H_soft = lag_and_align(forecast_weekly[[f'pred_{c}' for c in regime_cols]],
                                      daily_index, lag_weeks=regime_lag_unit)
    block_H_hard = forecast_weekly['pred_hard_label'].reindex(daily_index, method='ffill') \
        if FORECAST_INDEXED_BY_TARGET_WEEK else \
        lag_and_align(forecast_weekly[['pred_hard_label']], daily_index,
                     lag_weeks=regime_lag_unit)['pred_hard_label']

    block_I_soft_t1 = lag_and_align(regime_weekly[regime_cols], daily_index, lag_weeks=regime_lag_unit)
    block_I_soft_t2 = lag_and_align(regime_weekly[regime_cols], daily_index, lag_weeks=2 * regime_lag_unit)
    block_I_hard_t1 = lag_and_align(regime_weekly[['hard_label']], daily_index,
                                    lag_weeks=regime_lag_unit)['hard_label']
    block_I_hard_t2 = lag_and_align(regime_weekly[['hard_label']], daily_index,
                                    lag_weeks=2 * regime_lag_unit)['hard_label']
    # Contemporaneous (un-lagged) actual regime -- for POST-HOC regime-conditioned
    # performance reporting only (deliverable #3). Never fed to the agent as an
    # observation -- that would be look-ahead.
    contemporaneous_hard_regime = lag_and_align(
        regime_weekly[['hard_label']], daily_index, lag_weeks=0)['hard_label']

    # --- FP-1 blocks (DESIGN_FP1.md §3/§5) -- additive; frozen arms never read these keys ---
    fp_extra = {}
    if fp_features:
        corr_book63, avg_corr63, pc1_share63 = build_fp_corr_features(
            daily_returns_filled, availability, book_log)
        # lag 1 day (obs for day i = info through i-1), zero unavailable names post-shift
        corr_book63 = (corr_book63.shift(1).fillna(0.0) * availability).astype(np.float32)
        avg_corr63 = avg_corr63.shift(1).fillna(0.0)
        pc1_share63 = pc1_share63.shift(1).fillna(0.0)

        # temperature-CALIBRATED regime probabilities (daily engine; tau selected on val, Brier
        # primary, argmax-invariant -> hard/none untouched; DESIGN_FP1.md §5). Weekly engine
        # (disclosed contrast only) uses tau=1 (no calibration fitted for it).
        from ..calibration import temperature_scale, select_calibration_tau
        tau_cal = select_calibration_tau() if regime_engine == 'daily' else 1.0
        _fill = 1.0 / REGIME_K
        fc_raw = block_H_soft.fillna(_fill).values
        t1_raw = block_I_soft_t1.fillna(_fill).values
        t2_raw = block_I_soft_t2.fillna(_fill).values
        fp_fc = temperature_scale(fc_raw, tau_cal)
        fp_t1 = temperature_scale(t1_raw, tau_cal)
        fp_t2 = temperature_scale(t2_raw, tau_cal)
        fp_entropy_t1 = -(fp_t1 * np.log(np.clip(fp_t1, 1e-12, 1.0))).sum(axis=1)
        fp_dp_l1 = np.abs(fp_t1 - fp_t2).sum(axis=1)
        h1 = block_I_hard_t1.fillna(0).values.astype(int)
        h2 = block_I_hard_t2.fillna(0).values.astype(int)
        fp_extra = dict(
            corr_book63=corr_book63.values.astype(np.float32),
            avg_corr63=avg_corr63.values.astype(np.float32),
            pc1_share63=pc1_share63.values.astype(np.float32),
            fp_soft_forecast=fp_fc.astype(np.float32),
            fp_soft_t1=fp_t1.astype(np.float32),
            fp_soft_t2=fp_t2.astype(np.float32),
            fp_entropy_t1=fp_entropy_t1.astype(np.float32),
            fp_dp_l1=fp_dp_l1.astype(np.float32),
            fp_switch_flag=(h1 != h2).astype(np.float32),
            fp_calibration_tau=float(tau_cal),
        )

    panel = dict(
        asset_order=asset_order,
        dates=daily_index,
        daily_returns=daily_returns_filled.values.astype(np.float32),
        availability=availability.values.astype(np.float32),
        mom21=mom21.fillna(0.0).values.astype(np.float32),
        mom63=mom63.fillna(0.0).values.astype(np.float32),
        vol21=vol21.fillna(0.0).values.astype(np.float32),
        vol63=vol63.fillna(0.0).values.astype(np.float32),
        # v4 sizer arm: EW book P&L series (unlagged) + lagged book features
        book_ret=book_ret.values.astype(np.float32),
        book_mom21=book_mom21.fillna(0.0).values.astype(np.float32),
        book_mom63=book_mom63.fillna(0.0).values.astype(np.float32),
        book_vol21=book_vol21.fillna(0.0).values.astype(np.float32),
        book_vol63=book_vol63.fillna(0.0).values.astype(np.float32),
        block_C=block_C.fillna(0.0).values.astype(np.float32),
        block_D=block_D.fillna(0.0).values.astype(np.float32),
        block_E=block_E.fillna(0.0).values.astype(np.float32),
        block_F=block_F.fillna(0.0).values.astype(np.float32),
        dow_onehot=dow_onehot.values.astype(np.float32),
        soft_forecast=block_H_soft.fillna(1.0 / REGIME_K).values.astype(np.float32),
        hard_forecast=block_H_hard.fillna(0).values.astype(int),
        soft_regime_t1=block_I_soft_t1.fillna(1.0 / REGIME_K).values.astype(np.float32),
        soft_regime_t2=block_I_soft_t2.fillna(1.0 / REGIME_K).values.astype(np.float32),
        hard_regime_t1=block_I_hard_t1.fillna(0).values.astype(int),
        hard_regime_t2=block_I_hard_t2.fillna(0).values.astype(int),
        contemporaneous_hard_regime=contemporaneous_hard_regime.fillna(0).values.astype(int),
    )
    panel.update(fp_extra)

    # --- Iteration-5b PLACEBO arms (§Step 2): block-shuffle ONLY the chosen variant's regime block
    # (fixed seed) -> preserves marginals + dwell/autocorr, destroys alignment with returns.
    # placebo='hard' shuffles the hard one-hot inputs; 'soft' shuffles the soft probability paths.
    # Same permutation across a variant's arrays keeps the lagged t1/t2/forecast path coherent. ---
    if placebo is not None:
        assert placebo in ('hard', 'soft'), f"placebo must be 'hard' or 'soft', got {placebo!r}"
        T = len(daily_index)
        perm = _block_permutation_within(T, _train_val_test_bounds(daily_index))   # Rev 3.6a R12: within-period
        if placebo == 'hard':
            hard_keys = ['hard_forecast', 'hard_regime_t1', 'hard_regime_t2']
            if 'fp_switch_flag' in panel:
                hard_keys.append('fp_switch_flag')
            for k in hard_keys:
                panel[k] = panel[k][perm]
        else:  # soft
            soft_keys = ['soft_forecast', 'soft_regime_t1', 'soft_regime_t2']
            if fp_features:
                soft_keys += ['fp_soft_forecast', 'fp_soft_t1', 'fp_soft_t2',
                              'fp_entropy_t1', 'fp_dp_l1']
            for k in soft_keys:
                panel[k] = panel[k][perm]
        panel['placebo'] = placebo

    # Burn-in: rows before mom63/vol63/PC2-PC3-window/regime-lag-2 are all valid.
    valid_from = max(63, 126 + 14)  # 126-day PC window + 2-week regime lag, in trading days (approx)
    panel['valid_start_idx'] = valid_from

    train_mask = (daily_index >= TRAIN_START) & (daily_index <= TRAIN_END)
    val_mask = (daily_index >= VAL_START) & (daily_index <= VAL_END)
    test_mask = (daily_index >= TEST_START) & (daily_index <= TEST_END)
    panel['train_idx'] = np.where(train_mask)[0]
    panel['val_idx'] = np.where(val_mask)[0]
    panel['test_idx'] = np.where(test_mask)[0]

    # 3.1/4.4: the 2026H1 data-extension holdout window -- CONFIRMATORY evaluation for any
    # exploratory/post-hoc arm (e.g. the v5 daily-engine sweep), entirely separate from
    # test_idx (which has already been looked at multiple times -- see the 3.2 contamination log).
    # No estimator (HMM, scaler, Kelly moments) is ever fit on these dates; train/val/test masks
    # above are untouched by this addition.
    if HOLDOUT_START is not None and HOLDOUT_END is not None:
        holdout_mask = (daily_index >= HOLDOUT_START) & (daily_index <= HOLDOUT_END)
        assert not (holdout_mask & (train_mask | val_mask | test_mask)).any(), (
            "holdout window overlaps train/val/test -- fix config.yaml split dates")
        panel['holdout_idx'] = np.where(holdout_mask)[0]
    else:
        panel['holdout_idx'] = np.array([], dtype=int)

    print(f"Master panel built: {len(daily_index)} trading days "
          f"({daily_index.min().date()} to {daily_index.max().date()}), "
          f"{len(asset_order)} assets. regime_engine={regime_engine!r}. "
          f"train={len(panel['train_idx'])}d val={len(panel['val_idx'])}d "
          f"test={len(panel['test_idx'])}d holdout={len(panel['holdout_idx'])}d")
    return panel
