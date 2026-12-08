"""DESIGN_V6_SLV1 §6/§13.4 -- sleeve arm panel: daily-aligned arrays for SleevePortfolioEnv, all
observation features lagged 1 td (obs for day i uses info through i-1). The SLV-1 engine macro is
NEVER in the soft/hard/none obs (asserted); macro-raw consumes only the release-lagged raw macro.

Sleeves (§5.1, GICS super-sleeves):
  S1 IT+Comm  S2 Financials+RealEstate  S3 HealthCare  S4 Staples+Utilities
  S5 Industrials+Materials+Energy  S6 ConsumerDiscretionary
"""
import json
import numpy as np
import pandas as pd
from ..config import *
from ..macro_lags import load_engine_macro, MACRO_ENGINE_COLS
from ..calibration import temperature_scale
from .panel import (compute_per_asset_rolling_features, build_pc23_and_garch_weekly,
                    build_fp_corr_features, lag_and_align, load_availability_mask, _block_permutation,
                    _block_permutation_within, _train_val_test_bounds)

SLEEVE_DEF = {
    'S1': ['Information Technology', 'Communication Services'],
    'S2': ['Financials', 'Real Estate'],
    'S3': ['Health Care'],
    'S4': ['Consumer Staples', 'Utilities'],
    'S5': ['Industrials', 'Materials', 'Energy'],
    'S6': ['Consumer Discretionary'],
}
SLEEVE_NAMES = list(SLEEVE_DEF)


def load_sleeve_members(asset_order, sleeve_map_path='outputs/audit_2026-07-08/sleeve_map.csv'):
    """Return a list of 6 int arrays (asset indices per sleeve) aligned to asset_order."""
    smap = pd.read_csv(sleeve_map_path).set_index('ticker')['gics_sector'].to_dict()
    sec_to_sleeve = {sec: si for si, sl in enumerate(SLEEVE_NAMES) for sec in SLEEVE_DEF[sl]}
    members = [[] for _ in range(len(SLEEVE_NAMES))]
    for ai, tk in enumerate(asset_order):
        sec = smap.get(tk)
        assert sec is not None and sec in sec_to_sleeve, f"{tk} sector {sec!r} not in a sleeve"
        members[sec_to_sleeve[sec]].append(ai)
    members = [np.array(m, dtype=int) for m in members]
    assert sum(len(m) for m in members) == len(asset_order)
    return members


def sleeve_leak_probe(panel, period='val'):
    """§4.4 leak gate: max |corr| of ANY observed sleeve feature with the SAME-DAY book return
    (a properly-lagged feature cannot correlate strongly). Small (<~0.15) = no contemporaneous leak."""
    idx = panel[f'{period}_idx']; idx = idx[idx >= panel['valid_start_idx']]
    ret = np.expm1(panel['daily_returns']); av = panel['availability']
    ew = np.array([(ret[i] * av[i]).sum() / max(av[i].sum(), 1) for i in idx])
    worst = 0.0
    for key in ('slv1_soft_fc', 'slv1_soft_t1', 'slv1_soft_t2', 'macro_raw', 'sleeve_mom21', 'sleeve_vol21'):
        M = np.asarray(panel[key])[idx]
        for j in range(M.shape[1]):
            if M[:, j].std() > 0:
                worst = max(worst, abs(np.corrcoef(M[:, j], ew)[0, 1]))
    for key in ('slv1_entropy', 'slv1_dp_l1', 'slv1_sigma_mix', 'slv1_sigma_argmax', 'book_vol21',
                'book_mom21', 'avg_corr63', 'pc1_share63', 'dd_from_peak', 'days_under_water', 'garch_sigma'):
        col = np.asarray(panel[key])[idx]
        if col.std() > 0:
            worst = max(worst, abs(np.corrcoef(col, ew)[0, 1]))
    for key in ('slv1_hard_fc', 'slv1_hard_t1'):
        oh = np.eye(REGIME_K)[np.clip(np.asarray(panel[key])[idx], 0, REGIME_K - 1)]
        for j in range(REGIME_K):
            if oh[:, j].std() > 0:
                worst = max(worst, abs(np.corrcoef(oh[:, j], ew)[0, 1]))
    return float(worst)


def build_sleeve_panel(engine_tag='slv1', placebo=None, artifact_root='outputs', sleeve_map_path=None):
    """Build the SLV-1 sleeve panel dict consumed by SleevePortfolioEnv (all arms).

    placebo: None | 'soft' | 'hard' -- §7.5: block-shuffle ONLY that variant's regime block (fixed
    seed; marginals + dwell + autocorrelation preserved, return-alignment destroyed). Same permutation
    across a variant's lagged arrays keeps the t1/t2/forecast path coherent."""
    assert placebo in (None, 'soft', 'hard')
    daily_returns = pd.read_parquet('log_returns.parquet')
    daily_returns = daily_returns[sorted(daily_returns.columns)]
    asset_order = list(daily_returns.columns)
    assert len(asset_order) == NUM_ASSETS
    grid = daily_returns.index
    availability = load_availability_mask(daily_returns)
    dr_filled = daily_returns.fillna(0.0)

    members = load_sleeve_members(asset_order, sleeve_map_path or 'outputs/audit_2026-07-08/sleeve_map.csv')

    # --- per-asset mom21/vol21 (lagged 1) -> per-sleeve availability-weighted aggregate ---
    mom21, _, vol21, _ = compute_per_asset_rolling_features(dr_filled)
    mom21, vol21 = mom21.shift(1).values, vol21.shift(1).values          # (T, N), obs-lagged
    av = availability.values
    sleeve_mom21 = np.zeros((len(grid), len(members)), np.float32)
    sleeve_vol21 = np.zeros((len(grid), len(members)), np.float32)
    for k, mem in enumerate(members):
        w = av[:, mem]
        wsum = w.sum(1, keepdims=True)
        wsum[wsum == 0] = 1.0
        sleeve_mom21[:, k] = np.nan_to_num((np.nan_to_num(mom21[:, mem]) * w).sum(1) / wsum[:, 0])
        sleeve_vol21[:, k] = np.nan_to_num((np.nan_to_num(vol21[:, mem]) * w).sum(1) / wsum[:, 0])

    # --- book series + book features (lagged 1) ---
    simple = np.expm1(dr_filled)
    book_ret = (simple * availability).sum(1) / availability.sum(1).clip(lower=1.0)
    book_log = np.log1p(book_ret)
    book_mom21 = book_log.rolling(21, min_periods=21).sum().shift(1)
    book_mom63 = book_log.rolling(63, min_periods=63).sum().shift(1)
    book_vol21 = book_log.rolling(21, min_periods=21).std().shift(1)
    book_vol63 = book_log.rolling(63, min_periods=63).std().shift(1)

    # --- drawdown-from-peak + days-under-water (book; causal, lagged 1) [§6.1 new] ---
    wealth = (1 + book_ret).cumprod()
    dd = 1 - wealth / wealth.cummax()
    uw = (dd > 1e-9).astype(int)
    duw = uw.groupby((uw == 0).cumsum()).cumsum()
    dd_from_peak = dd.shift(1)
    days_under_water = (duw.shift(1) / 252.0)                              # scaled to ~years

    # --- garch + corr-structure (weekly garch -> daily lag; fp cache for corr) ---
    weekly_feats = pd.read_csv('features_weekly.csv', index_col=0, parse_dates=True)
    _, _, garch_sigma = build_pc23_and_garch_weekly(dr_filled, weekly_feats.index, weekly_feats['ew_return'])
    garch_daily = lag_and_align(garch_sigma.to_frame('g'), grid, lag_weeks=1)['g']
    book_log_series = book_log
    _, avg_corr63, pc1_share63 = build_fp_corr_features(dr_filled, availability, book_log_series)
    avg_corr63 = avg_corr63.shift(1); pc1_share63 = pc1_share63.shift(1)

    # --- regime blocks (calibrated; obs-lagged). engine_tag in {'slv1' (Student-t primary),
    #     'gauss' (§8 runner-up contrast)}; panel keys stay 'slv1_*' (engine-agnostic to the env) ---
    lab = pd.read_csv(f'regime_labels_daily_{engine_tag}.csv', index_col=0, parse_dates=True)
    fc = pd.read_csv(f'forecast_daily_{engine_tag}.csv', index_col=0, parse_dates=True)
    tau_path = f'{artifact_root}/calibration_tau_{engine_tag}.json'
    moments_path = f'{artifact_root}/{engine_tag}_state_moments.json'
    primary_path = f'{artifact_root}/regime_primary_daily_{engine_tag}.csv'
    tau = json.load(open(tau_path))['tau']
    moments = json.load(open(moments_path))
    sigma_s = np.array([moments['per_state'][str(s)]['sigma_s'] for s in range(REGIME_K)])
    rcols = [f'p_regime_{s}' for s in range(REGIME_K)]
    pcols = [f'pred_p_regime_{s}' for s in range(REGIME_K)]

    def to_grid(df, cols, lag):
        return lag_and_align(df[cols], grid, lag_weeks=lag)

    soft_t1 = temperature_scale(to_grid(lab, rcols, 1).fillna(1.0 / REGIME_K).values, tau)
    soft_t2 = temperature_scale(to_grid(lab, rcols, 2).fillna(1.0 / REGIME_K).values, tau)
    # forecast is indexed by TARGET day (made from info through i-1) -> reindex/ffill, then calibrate
    soft_fc = temperature_scale(fc[pcols].reindex(grid, method='ffill').fillna(1.0 / REGIME_K).values, tau)
    entropy = -(soft_t1 * np.log(np.clip(soft_t1, 1e-12, 1.0))).sum(1) / np.log(REGIME_K)
    dp_l1 = np.abs(soft_t1 - soft_t2).sum(1)
    sigma_mix = np.sqrt((soft_t1 * (sigma_s ** 2)[None, :]).sum(1))
    hard_t1 = to_grid(lab, ['hard_label'], 1)['hard_label'].fillna(0).astype(int).values
    hard_t2 = to_grid(lab, ['hard_label'], 2)['hard_label'].fillna(0).astype(int).values
    hard_fc = fc['pred_hard_label'].reindex(grid, method='ffill').fillna(0).astype(int).values
    switch = (hard_t1 != hard_t2).astype(np.float32)
    sigma_argmax = sigma_s[np.clip(hard_t1, 0, REGIME_K - 1)]
    contemporaneous_hard = lag_and_align(lab[['hard_label']], grid, lag_weeks=0)['hard_label'].fillna(0).astype(int).values

    # --- macro-raw (release-lagged; obs-lagged 1 td; standardized on train, CLIPPED at train p1/p99) ---
    # Task 3 (§7.2 fragility fix): the COVID macro is far out-of-train-distribution; clip the four
    # standardized dims at train-period p1/p99 so the macro-raw agent/clone cannot extrapolate to
    # extreme leverage. macro-raw ONLY -- soft/hard/none obs never contain macro (asserted by dims).
    macro_rl = load_engine_macro(grid)[MACRO_ENGINE_COLS].shift(1)     # +obs lag on top of release lag
    tr_mask = (grid >= TRAIN_START) & (grid <= TRAIN_END)
    mu_m = macro_rl[tr_mask].mean(); sd_m = macro_rl[tr_mask].std(ddof=0).replace(0, 1.0)
    macro_std = (macro_rl - mu_m) / sd_m
    tr_std = macro_std[tr_mask]
    lo_clip = tr_std.quantile(0.01); hi_clip = tr_std.quantile(0.99)
    macro_raw = macro_std.clip(lower=lo_clip, upper=hi_clip, axis=1).fillna(0.0).values.astype(np.float32)

    def arr(x):
        return np.nan_to_num(np.asarray(x, np.float32))

    panel = dict(
        asset_order=asset_order, dates=grid, sleeve_members=members,
        daily_returns=dr_filled.values.astype(np.float32),
        availability=availability.values.astype(np.float32),
        book_ret=book_ret.values.astype(np.float32),
        sleeve_mom21=sleeve_mom21, sleeve_vol21=sleeve_vol21,
        book_mom21=arr(book_mom21), book_mom63=arr(book_mom63),
        book_vol21=arr(book_vol21), book_vol63=arr(book_vol63),
        garch_sigma=arr(garch_daily), avg_corr63=arr(avg_corr63), pc1_share63=arr(pc1_share63),
        dd_from_peak=arr(dd_from_peak), days_under_water=arr(days_under_water),
        slv1_soft_fc=soft_fc.astype(np.float32), slv1_soft_t1=soft_t1.astype(np.float32),
        slv1_soft_t2=soft_t2.astype(np.float32), slv1_entropy=entropy.astype(np.float32),
        slv1_dp_l1=dp_l1.astype(np.float32), slv1_sigma_mix=sigma_mix.astype(np.float32),
        slv1_hard_fc=hard_fc, slv1_hard_t1=hard_t1, slv1_hard_t2=hard_t2,
        slv1_switch=switch, slv1_sigma_argmax=sigma_argmax.astype(np.float32),
        macro_raw=macro_raw, contemporaneous_hard_regime=contemporaneous_hard,
        sigma_s=sigma_s, state_moments_path=moments_path,
    )

    # --- §7.5 PLACEBO: block-shuffle only the chosen variant's regime block (same perm across its
    #     lagged arrays -> marginals/dwell preserved, alignment with returns destroyed) ---
    if placebo is not None:
        perm = _block_permutation_within(len(grid), _train_val_test_bounds(grid))   # Rev 3.6a R12: within-period
        if placebo == 'soft':
            for k in ('slv1_soft_fc', 'slv1_soft_t1', 'slv1_soft_t2', 'slv1_entropy',
                      'slv1_dp_l1', 'slv1_sigma_mix'):
                panel[k] = panel[k][perm]
        else:  # hard
            for k in ('slv1_hard_fc', 'slv1_hard_t1', 'slv1_hard_t2', 'slv1_switch', 'slv1_sigma_argmax'):
                panel[k] = panel[k][perm]
        panel['placebo'] = placebo

    # valid_start: after feature burn-in AND the regime is available (with the t2 lag)
    slv_start = pd.read_csv(primary_path, index_col=0, parse_dates=True).index[0]
    valid_from = max(128, int(grid.searchsorted(slv_start)) + 3)
    panel['valid_start_idx'] = valid_from

    tr = (grid >= TRAIN_START) & (grid <= TRAIN_END)
    va = (grid >= VAL_START) & (grid <= VAL_END)
    te = (grid >= TEST_START) & (grid <= TEST_END)
    panel['train_idx'] = np.where(tr)[0]
    panel['val_idx'] = np.where(va)[0]
    panel['test_idx'] = np.where(te)[0]

    # --- Rev 3.2 UNIFORM obs clipping: per-arm train p1/p99 bounds from the matched-rule train
    #     trajectory (raw obs -- bounds env is unclipped since obs_clip_bounds is not set yet). Every
    #     obs dim of every arm; prevents OOD extrapolation (the macro_raw COVID leverage saturation). ---
    if OBS_CLIP == 'train_p1p99':
        from .sleeve_env import SleevePortfolioEnv
        from .sleeve_rules import matched_leverage_fn, ew_sleeve_weights, sleeve_calibration
        calib = sleeve_calibration(panel)
        bounds = {}
        for variant in ('soft', 'hard', 'none', 'macro_raw'):
            env = SleevePortfolioEnv(panel, 'train', variant, seed=0, episode_length_weeks=10 ** 9)
            lev_fn = matched_leverage_fn(variant, calib)
            obs = env.reset(); O = []; done = False
            while not done:
                d0 = env.weeks[env.week_ptr][0]
                L = float(lev_fn(panel, d0)); w = ew_sleeve_weights(panel, d0, env.members)
                O.append(obs)
                obs, _, done, _ = env.step(np.concatenate([w, [L]]).astype(np.float32))
            O = np.asarray(O, float)
            lo_b = np.percentile(O, 1, axis=0).astype(np.float32)
            hi_b = np.percentile(O, 99, axis=0).astype(np.float32)
            # Rev 3.6 R8 §2: prev_L (base obs idx 21) is an EXECUTED action, structurally bounded to
            # [0,1] at L_max=1, so the p1/p99 clip performs no protective function on it -- and its
            # arm-dependent matched-rule trajectory (soft/hard lo~0.68 vs none/macro lo~0.27) would load
            # a self-observability CONFOUND onto the headline soft-none contrast. Override to the
            # structural range [0,1] for ALL arms (explicit override, not an exemption branch) so all 28
            # base bounds are identical across arms. prev_sleeve_w (22-27) is already arm-identical and
            # structurally bounded too, but carries no confound -> NOT touched (scope discipline).
            lo_b[21] = 0.0; hi_b[21] = 1.0
            bounds[variant] = (lo_b, hi_b)
        panel['obs_clip_bounds'] = bounds

    print(f"Sleeve panel built: {len(grid)} days, {len(asset_order)} assets, 6 sleeves "
          f"(sizes {[len(m) for m in members]}); valid_start={valid_from}; "
          f"train={len(panel['train_idx'])} val={len(panel['val_idx'])} test={len(panel['test_idx'])}")
    return panel
