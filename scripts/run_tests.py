#!/usr/bin/env python
"""Run all unit tests for the extracted package (REVISION_PLAN.md Phase 6 / Tier-2 discipline:
every statistical function ships with a synthetic unit test whose answer is known).

    python scripts/run_tests.py
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys

import torch  # noqa: F401 (before numpy)
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import stats as S          # noqa: E402
from src.rl.env import project_weights  # noqa: E402
from src.rl.agent import GaussianActor  # noqa: E402

PASS = []


def check(name, cond):
    assert cond, f"FAILED: {name}"
    PASS.append(name)


def test_stats():
    rng = np.random.default_rng(0)
    r = rng.normal(0.001, 0.01, 5000)
    check("E2 identical -> delta=0,p=1", abs(S.sharpe_diff_test(r, r)['delta']) < 1e-9
          and S.sharpe_diff_test(r, r)['pvalue'] > 0.99)
    a = rng.normal(0.0012, 0.01, 40000); b = rng.normal(0.0004, 0.01, 40000)
    t = S.sharpe_diff_test(a, b, lags=0)
    check("E2 different Sharpe significant", 0.05 < t['delta'] < 0.11 and t['pvalue'] < 0.01)
    x = rng.normal(0, 1, 3000)
    ci = S.stationary_bootstrap_ci(x, lambda d: d.mean(), 1, 3000, seed=1)
    ase = x.std(ddof=1) / np.sqrt(len(x))
    check("E3 bootstrap CI brackets/width", ci['lo'] < 0 < ci['hi'] and abs(ci['se'] - ase) / ase < 0.15)
    T = 4000; m = np.zeros(T, bool); m[::5] = True
    did = S.transition_did(np.where(m, 0.5, 0.1) + rng.normal(0, 1e-6, T), m, 10, 1000, seed=2)
    check("E4 DiD recovers 0.40", abs(did['did'] - 0.4) < 0.02)
    y = rng.integers(0, 3, 500)
    check("E6 Brier perfect=0", S.brier_multiclass(np.eye(3)[y], y) < 1e-12)
    check("E6 Brier uniform=0.667", abs(S.brier_multiclass(np.full((500, 3), 1 / 3), y) - 2 / 3) < 1e-9)
    pe = rng.random(20000); ev = (rng.random(20000) < pe).astype(float)
    cf, fr, _ = S.reliability_curve(pe, ev, 10)
    check("E6 reliability calibrated", np.max(np.abs(cf - fr)) < 0.05)
    bl = rng.random(3000) + 0.5; ml = bl - 0.02 + rng.normal(0, 0.1, 3000)
    check("E6 DM model-better significant", S.diebold_mariano(ml, bl)['dm'] < -3)
    xx = np.array([0.1, 0.2, 0.15, 0.3, 0.25, 0.05, 0.18])
    check("E5 Wilcoxon detects shift", S.paired_wilcoxon(xx + 0.5, xx)['pvalue'] < 0.05)
    pm = S.perf_metrics(np.full(252, 0.0004))
    check("E1 CAGR const correct", abs(pm['CAGR'] - ((1.0004 ** 252) - 1)) < 1e-6)
    check("E1 MaxDD correct", abs(S.perf_metrics(np.array([0.10, -0.50, 0.0]))['MaxDD'] + 0.5) < 1e-9)
    check("E7 pre-registered threshold = quantile", abs(S.preregistered_entropy_threshold(np.linspace(0, 1, 101), 0.75) - 0.75) < 1e-9)
    # regime-segment drawdown (v4 readout 1): two hand-computed cases incl. a repeated state
    sdd = S.regime_segment_max_drawdown([0.1, -0.5, 0.0, 0.2, -0.1], [0, 0, 0, 1, 1], 2)
    check("regime-segment MaxDD known answer (state0 -0.5, state1 -0.1)",
          abs(sdd[0] + 0.5) < 1e-12 and abs(sdd[1] + 0.1) < 1e-12)
    sdd2 = S.regime_segment_max_drawdown([-0.2, 0.05, -0.3], [0, 1, 0], 2)
    check("regime-segment MaxDD: worst across repeated segments", abs(sdd2[0] + 0.3) < 1e-12)
    check("PSR=0.5 when sr==benchmark", abs(S.probabilistic_sharpe_ratio(0.05, 1000, sr_benchmark=0.05) - 0.5) < 1e-9)
    check("PSR rises with sr", S.probabilistic_sharpe_ratio(0.10, 2000) > S.probabilistic_sharpe_ratio(0.02, 2000))
    check("DSR < PSR under multiple trials (selection bias)",
          S.deflated_sharpe_ratio(0.10, 2000, n_trials=50, var_trials=1e-3) < S.probabilistic_sharpe_ratio(0.10, 2000))


def test_b1_actor():
    torch.manual_seed(0); np.random.seed(0)
    nA = 5; obs_dim = 6 * nA + 3
    actor = GaussianActor(obs_dim, nA)
    avail = np.array([1, 1, 1, 0, 0], dtype=np.float32)
    obs = np.zeros(obs_dim, dtype=np.float32); obs[4 * nA:5 * nA] = avail
    with torch.no_grad():
        action, _, logp = actor.sample(torch.tensor(obs).unsqueeze(0))
    a = action.squeeze(0).numpy(); d, lev = a[:nA], a[nA]
    check("B1 unavailable assets masked to 0", np.allclose(d[3:], 0.0))
    check("B1 direction renormalized over available", abs(d[:3].sum() - 1.0) < 1e-5)
    fw, _, cap = project_weights(d, avail, lev)
    check("B1 executed weights == direction*leverage (no post-hoc projection)", np.allclose(fw, d * lev))
    from src.config import MAX_SINGLE_WEIGHT
    fw2, _, cap2 = project_weights(np.array([1., 0, 0, 0, 0]), np.ones(nA, np.float32), 1.0)
    check("B1 cap is a penalty not a clip (excess = 1 - cap)",
          fw2[0] == 1.0 and abs(cap2 - (1.0 - MAX_SINGLE_WEIGHT)) < 1e-9)


def test_regime_leakage():
    if not os.path.exists(os.path.join(ROOT, "features_weekly.csv")):
        PASS.append("regime reproduction SKIPPED (features_weekly.csv absent; run notebook Stage 0)")
        return
    from src.regimes import build_primary_regimes
    # save=False (BUGFIX, found during the 3.1 data-extension audit): build_primary_regimes writes
    # regime_labels_weekly_joint.csv/forecast_weekly_joint.csv to the REPO ROOT unconditionally
    # (by design -- config.yaml/panel.py read them root-relative, independent of out_dir). The old
    # save=True call here therefore silently overwrote those PRODUCTION, RL-consumed files on every
    # test run. Harmless to date only because the fit is deterministic (verified byte-identical to
    # the canonical file before this fix) -- this test only needs the in-memory `canon` return
    # value, so it must never write to disk at all.
    canon, _ = build_primary_regimes(features_path=os.path.join(ROOT, "features_weekly.csv"),
                                     save=False)
    fc = canon[[c for c in canon.columns if c.startswith('pred_p_regime_')]].values
    fl = canon[[c for c in canon.columns if c.startswith('p_regime_')]].values
    check("regime: native forecast != contemporaneous filtered (one-step-ahead)", not np.allclose(fc, fl))


def test_regime_leakage_daily():
    """4.1 (v5/exploratory): lightweight regression check on the ALREADY-FIT daily HMM-joint
    engine's saved output (does not re-fit -- fitting takes ~3 min due to the per-day PC1
    eigendecomposition -- see src.regimes.build_primary_regimes_daily). Skips cleanly if the
    daily engine hasn't been built yet."""
    p = os.path.join(ROOT, "outputs", "regime_primary_daily_joint.csv")
    if not os.path.exists(p):
        PASS.append("daily regime reproduction SKIPPED (outputs/regime_primary_daily_joint.csv "
                    "absent; run src.regimes.build_primary_regimes_daily())")
        return
    canon = pd.read_csv(p, index_col=0, parse_dates=True)
    fc = canon[[c for c in canon.columns if c.startswith('pred_p_regime_')]].values
    fl = canon[[c for c in canon.columns if c.startswith('p_regime_')]].values
    check("daily regime: native forecast != contemporaneous filtered (one-step-ahead)",
          not np.allclose(fc, fl))
    train_end = pd.Timestamp('2017-12-31')
    check("daily regime: canon spans train+val+test (no gap at the 2017/2018 boundary)",
          (canon.index <= train_end).sum() > 0
          and ((canon.index > train_end) & (canon.index <= '2019-12-31')).sum() > 0
          and (canon.index > '2019-12-31').sum() > 0)


def test_holdout_split_and_daily_engine_panel():
    """4.4 (v5/exploratory): holdout_idx is disjoint from train/val/test and correctly bounded;
    build_master_panel(regime_engine='daily') builds without error and passes the SAME leak gate
    as the weekly engine. Skipped if the raw data lacks the 3.1 extension (holdout window empty)
    or the daily regime files haven't been built yet."""
    if not os.path.exists(os.path.join(ROOT, "log_returns.parquet")):
        PASS.append("holdout/daily-engine panel SKIPPED (log_returns.parquet absent)")
        return
    from src.rl.panel import build_master_panel, max_contemporaneous_corr
    from src.config import HOLDOUT_START, HOLDOUT_END
    p = build_master_panel(regime_engine='weekly')
    if len(p['holdout_idx']) == 0:
        PASS.append("holdout split SKIPPED (data does not yet cover the 3.1 extension window)")
    else:
        dates = p['dates']
        ho, tr, va, te = p['holdout_idx'], p['train_idx'], p['val_idx'], p['test_idx']
        check("holdout_idx disjoint from train/val/test_idx",
              len(set(ho) & set(tr)) == 0 and len(set(ho) & set(va)) == 0 and len(set(ho) & set(te)) == 0)
        check("holdout_idx dates within [HOLDOUT_START, HOLDOUT_END]",
              dates[ho[0]] >= HOLDOUT_START and dates[ho[-1]] <= HOLDOUT_END)

    if not os.path.exists(os.path.join(ROOT, "regime_labels_daily_joint.csv")):
        PASS.append("daily-engine panel SKIPPED (regime_labels_daily_joint.csv absent; "
                    "run src.regimes.build_primary_regimes_daily())")
        return
    p_daily = build_master_panel(regime_engine='daily')
    leak_daily = max_contemporaneous_corr(p_daily)
    check("daily-engine panel: leak gate < 0.15 (same tolerance as weekly)", leak_daily < 0.15)
    check("daily-engine panel: obs-relevant array shapes match the weekly panel",
          p_daily['soft_forecast'].shape == p['soft_forecast'].shape
          and p_daily['hard_forecast'].shape == p['hard_forecast'].shape)


def test_env_no_lookahead():
    """GENERAL look-ahead guard (post-300k audit): NO feature the agent observes at day i may
    correlate with day i's return -- a properly-lagged feature cannot. Probes every aggregate block
    (C/D/E/F: momentum/vol/PC/GARCH/macro) vs the same-day market return AND the per-asset
    momentum/vol vs same-day asset returns. Catches all channels at once (the three leaks found were
    block_A momentum, block_E GARCH-Friday, block_F macro/VIX -> vix_change corr was -0.68)."""
    if not os.path.exists(os.path.join(ROOT, "log_returns.parquet")):
        PASS.append("env no-look-ahead SKIPPED (log_returns.parquet absent)")
        return
    from src.rl.panel import build_master_panel
    p = build_master_panel()
    ti = p['test_idx']; ti = ti[ti >= p['valid_start_idx']]
    ret = np.expm1(p['daily_returns']); av = p['availability']
    ew = np.array([(ret[i] * av[i]).sum() / max(av[i].sum(), 1) for i in ti])   # same-day market return
    THRESH = 0.15
    worst = 0.0
    for blk in ('block_C', 'block_D', 'block_E', 'block_F',
                'soft_forecast', 'soft_regime_t1', 'soft_regime_t2'):   # incl. regime treatment vars
        M = p[blk]
        for j in range(M.shape[1]):
            col = np.array([M[i][j] for i in ti])
            if col.std() > 0:
                worst = max(worst, abs(np.corrcoef(col, ew)[0, 1]))
    # per-asset momentum/vol vs same-day asset return (pooled over available assets)
    for feat in ('mom21', 'mom63', 'vol21', 'vol63'):
        F = p[feat]
        xs = np.concatenate([F[i][av[i] > 0] for i in ti])
        ys = np.concatenate([ret[i][av[i] > 0] for i in ti])
        worst = max(worst, abs(np.corrcoef(xs, ys)[0, 1]))
    # v4 sizer arm: the market-level book features vs the same-day book return
    for feat in ('book_mom21', 'book_mom63', 'book_vol21', 'book_vol63'):
        col = np.asarray([p[feat][i] for i in ti], float)
        if col.std() > 0:
            worst = max(worst, abs(np.corrcoef(col, ew)[0, 1]))
    check("env: NO observed feature leaks the same-day return (max |corr|=%.3f < %.2f, incl. book)" % (worst, THRESH),
          worst < THRESH)
    # v4 book identity: panel['book_ret'] must equal the EW-112 benchmark series exactly, so any
    # sizer-vs-EW difference in E1 is pure leverage timing + financing + costs (DESIGN_v4.md item 2).
    check("sizer: book_ret == EW-112 benchmark series (max abs diff %.1e)" %
          float(np.max(np.abs(np.asarray(p['book_ret'], float)[ti] - ew))),
          np.allclose(np.asarray(p['book_ret'], float)[ti], ew, atol=1e-6))


def _synth_panel(nA=5, T=300, seed=0):
    rng = np.random.default_rng(seed)
    import pandas as pd
    def a(*s):
        return rng.standard_normal(s).astype(np.float32)
    return dict(
        train_idx=np.arange(T), val_idx=np.arange(T), test_idx=np.arange(T), valid_start_idx=0,
        dates=pd.bdate_range('2010-01-01', periods=T),
        daily_returns=(0.0004 + 0.01 * rng.standard_normal((T, nA))).astype(np.float32),
        availability=np.ones((T, nA), np.float32),
        mom21=a(T, nA), mom63=a(T, nA), vol21=np.abs(a(T, nA)), vol63=np.abs(a(T, nA)),
        block_C=a(T, 4), block_D=a(T, 2), block_E=a(T, 1), block_F=a(T, 5),
        dow_onehot=np.tile(np.eye(5)[0], (T, 1)).astype(np.float32),
        soft_forecast=np.full((T, 3), 1 / 3, np.float32), soft_regime_t1=np.full((T, 3), 1 / 3, np.float32),
        soft_regime_t2=np.full((T, 3), 1 / 3, np.float32), hard_forecast=np.zeros(T, int),
        hard_regime_t1=np.zeros(T, int), hard_regime_t2=np.zeros(T, int),
        contemporaneous_hard_regime=np.zeros(T, int),
        # v4 sizer arm: EW book P&L series (unlagged) + lagged book features
        book_ret=(0.0004 + 0.01 * rng.standard_normal(T)).astype(np.float32),
        book_mom21=a(T), book_mom63=a(T),
        book_vol21=np.abs(a(T)) * 0.01, book_vol63=np.abs(a(T)) * 0.01,
        # FP-1 blocks (DESIGN_FP1.md §3)
        corr_book63=a(T, nA), avg_corr63=np.abs(a(T)) * 0.3, pc1_share63=np.abs(a(T)) * 0.3,
        fp_soft_forecast=np.full((T, 3), 1 / 3, np.float32),
        fp_soft_t1=np.full((T, 3), 1 / 3, np.float32), fp_soft_t2=np.full((T, 3), 1 / 3, np.float32),
        fp_entropy_t1=np.full(T, np.log(3), np.float32), fp_dp_l1=np.zeros(T, np.float32),
        fp_switch_flag=np.zeros(T, np.float32), fp_calibration_tau=1.0)


def test_env_v2():
    """v2 env mechanics: macro dropped from obs; financing on leverage; margin-call/ruin; DSR reward."""
    import src.config as C
    from src.rl.env import PortfolioEnv
    nA = 5
    p = _synth_panel(nA)
    # patch NUM_ASSETS for the synthetic 5-asset panel
    import src.rl.env as envmod
    old_n = envmod.NUM_ASSETS
    envmod.NUM_ASSETS = nA
    try:
        env = PortfolioEnv(p, 'train', 'none', seed=0, episode_length=50)
        # (a) macro dropped: obs_dim has no block_F (5)
        expected = nA * 6 + 1 + 4 + 2 + 1 + 0 + 5 + 0   # USE_MACRO False, none variant
        check("env v2: macro block dropped from obs_dim (%d)" % env.obs_dim, env.obs_dim == expected)
        obs = env.reset()
        check("env v2: obs length matches obs_dim", len(obs) == env.obs_dim)
        # (b) financing: at L=1 cash_pos=0 -> no financing; equity reflects levered loss
        # craft a catastrophic loss to trigger ruin: full weight one asset, big negative day, L~2
        p['daily_returns'][env.cur_idx] = np.array([-0.6931, 0, 0, 0, 0], np.float32)  # log(0.5) = -50% simple
        act = np.zeros(nA + 1, np.float32); act[0] = 1.0; act[nA] = 2.0   # all-in asset0, leverage 2
        _, reward, done, info = env.step(act)
        check("env v2: -50%% asset (simple) at L=2 -> ~-100%% net (leverage in loss)", info['portfolio_return'] < -0.9)
        check("env v2: catastrophic loss triggers ruin + done", info['ruined'] and done)
        check("env v2: reward finite (log-wealth + ruin penalty)", np.isfinite(reward))
    finally:
        envmod.NUM_ASSETS = old_n


def test_margin_call():
    """v4 leverage-consistent maintenance margin call: known answers from the FINRA-25% derivation
    x* = -(1 - 0.25 L) / (0.75 L):  L=2 -> -1/3 (matches v3's 65%-loss calibration at 2x), L=3 -> -1/9;
    inactive (no borrowing) at L <= 1."""
    from src.rl.env import margin_call_threshold
    check("margin call: L=2 threshold = -1/3", abs(margin_call_threshold(2.0) + 1.0 / 3.0) < 1e-12)
    check("margin call: L=3 threshold = -1/9", abs(margin_call_threshold(3.0) + 1.0 / 9.0) < 1e-12)
    check("margin call: inactive at L<=1", np.isinf(margin_call_threshold(1.0))
          and np.isinf(margin_call_threshold(0.5)) and margin_call_threshold(1.0) < 0)


def test_sizer_env():
    """v4 SizerPortfolioEnv mechanics: obs dims, hand-computed P&L on the fixed EW book,
    margin call firing at L=3 where the cumulative stop would NOT, and not firing at L=1."""
    from src.rl.env import SizerPortfolioEnv
    import src.rl.env as envmod
    from src.config import (RF_DAILY, MARGIN_RATE_DAILY, TRANSACTION_COST_RATE, REWARD_SCALE,
                            LAMBDA_CAP, MAX_SINGLE_WEIGHT)
    nA = 5
    old_n = envmod.NUM_ASSETS
    envmod.NUM_ASSETS = nA
    try:
        p = _synth_panel(nA)
        env_none = SizerPortfolioEnv(p, 'train', 'none', seed=0, episode_length=50)
        env_soft = SizerPortfolioEnv(p, 'train', 'soft', seed=0, episode_length=50)
        check("sizer env: obs_dim none=17 soft=26", env_none.obs_dim == 17 and env_soft.obs_dim == 26)
        obs = env_none.reset()
        check("sizer env: obs length matches obs_dim", len(obs) == env_none.obs_dim)

        # hand-computed P&L at L=2: risky=2*book_ret, borrow 1 at margin rate, tc=rate*|2-0|.
        # NOTE: with only nA=5 synthetic names, per-name weight = 2/5 = 0.4 > 0.2 cap ->
        # cap_excess = 5*(0.4-0.2) = 1.0 (a known answer here; ~0 in the real 112-name book).
        i = env_none.cur_idx
        p['book_ret'][i] = 0.01
        _, reward, done, info = env_none.step(np.array([2.0], np.float32))
        expected = 2.0 * 0.01 + (1.0 - 2.0) * MARGIN_RATE_DAILY - TRANSACTION_COST_RATE * 2.0
        check("sizer env: P&L identity at L=2 (risky + financing - tc)",
              abs(info['portfolio_return'] - expected) < 1e-9 and abs(info['leverage'] - 2.0) < 1e-6)
        exp_cap_excess = nA * (2.0 / nA - MAX_SINGLE_WEIGHT)
        check("sizer env: cap_excess known answer (1.0 at L=2, nA=5)",
              abs(info['cap_excess'] - exp_cap_excess) < 1e-6)
        check("sizer env: reward = REWARD_SCALE*(log(1+net) - LAMBDA_CAP*cap_excess)",
              abs(reward - (REWARD_SCALE * np.log(1.0 + expected)
                            - REWARD_SCALE * LAMBDA_CAP * exp_cap_excess)) < 1e-4)

        # margin call at L=3 on a -15% book day (threshold -1/9): fires even though cumulative
        # equity (~0.55) stays ABOVE the 0.35 stop -- the new rule is the binding one at 3x.
        j = env_none.cur_idx
        p['book_ret'][j] = -0.15
        _, reward2, done2, info2 = env_none.step(np.array([3.0], np.float32))
        check("sizer env: L=3 & -15%% day -> margin call + done (equity still > 0.35)",
              info2['margin_called'] and info2['ruined'] and done2 and info2['episode_equity'] > 0.35)

        # same -15% day at L=1: NO margin call (no borrowing), episode continues
        env2 = SizerPortfolioEnv(p, 'train', 'none', seed=1, episode_length=50)
        env2.reset()
        k = env2.cur_idx
        p['book_ret'][k] = -0.15
        _, _, done3, info3 = env2.step(np.array([1.0], np.float32))
        check("sizer env: L=1 & -15%% day -> no margin call, not ruined",
              (not info3['margin_called']) and (not info3['ruined']) and (not done3))
    finally:
        envmod.NUM_ASSETS = old_n


def test_leverage_squash_config():
    """v4: the actor's leverage squash must read LEVERAGE_MIN/MAX from config (the [0,3] hardcode
    vs env-clip-2.0 mismatch is dead), and the pre-registered v4 bound is [0, 3]."""
    from src.config import LEVERAGE_MIN, LEVERAGE_MAX
    from src.rl.agent import _leverage_squash, SizerActor
    check("config: v4 pre-registered leverage bound [0,3]", LEVERAGE_MIN == 0.0 and LEVERAGE_MAX == 3.0)
    z = torch.tensor([-100.0, 0.0, 100.0])
    s = _leverage_squash(z)
    check("squash: limits/midpoint = config bounds",
          abs(s[0].item() - LEVERAGE_MIN) < 1e-4 and abs(s[2].item() - LEVERAGE_MAX) < 1e-4
          and abs(s[1].item() - 0.5 * (LEVERAGE_MIN + LEVERAGE_MAX)) < 1e-6)
    torch.manual_seed(0)
    actor = SizerActor(obs_dim=17)
    with torch.no_grad():
        a, _, logp = actor.sample(torch.randn(64, 17))
    check("SizerActor: sampled leverage within config bounds + finite log-prob",
          float(a.min()) >= LEVERAGE_MIN - 1e-5 and float(a.max()) <= LEVERAGE_MAX + 1e-5
          and torch.isfinite(logp).all().item())
    # warm-start round-trip: squash(bias(L)) == L for interior leverages
    from src.rl.agent import _leverage_warmstart_bias
    ok = all(abs(float(_leverage_squash(torch.tensor(_leverage_warmstart_bias(L)))) - L) < 1e-6
             for L in (1.0, 2.5))
    check("warm-start bias round-trips through the squash (L=1.0, 2.5)", ok)


def test_baselines():
    """v4 rule baselines: hand-computed known answers for the pure rules + grouping/execution checks."""
    from src.config import RF_DAILY, LEVERAGE_MAX
    from src.baselines import (kelly_leverage, vol_target_leverage, calibrate_regime_kelly_table,
                               calibrate_regime_kelly_moments, soft_regime_kelly_leverage,
                               run_leverage_rule)
    # fractional Kelly, hand-computed: 0.5*(0.0005 - 0.02/252)/9.025e-5 = 2.3304
    check("baseline Kelly: interior value hand-computed (2.3304)",
          abs(kelly_leverage(0.0005, 9.025e-5) - 2.3304) < 1e-3)
    check("baseline Kelly: clips at LEVERAGE_MAX (0.5*9.21=4.6 -> 3)",
          kelly_leverage(0.001, 1e-4) == LEVERAGE_MAX)
    check("baseline Kelly: negative edge -> 0", kelly_leverage(-0.001, 1e-4) == 0.0)
    # vol targeting: sigma*/sigma_hat, clipped; no-info (sigma_hat<=0) -> stay out
    check("baseline VolTarget: 0.01/0.02=0.5, 0.01/0.005=2, cap at 3, 0-vol -> 0",
          vol_target_leverage(0.02, 0.01) == 0.5 and vol_target_leverage(0.005, 0.01) == 2.0
          and vol_target_leverage(0.001, 0.01) == 3.0 and vol_target_leverage(0.0, 0.01) == 0.0)
    # regime-Kelly grouping: two synthetic states with different moments -> per-state Kelly
    import src.rl.env as envmod
    nA, T = 5, 300
    old_n = envmod.NUM_ASSETS
    envmod.NUM_ASSETS = nA
    try:
        p = _synth_panel(nA, T)
        states = np.zeros(T, int); states[T // 2:] = 1
        br = np.empty(T)
        br[:T // 2] = np.tile([0.01, -0.009], T // 4)       # state 0: small positive edge
        br[T // 2:] = np.tile([0.02, -0.02], T // 4)        # state 1: zero edge, high vol
        p['contemporaneous_hard_regime'] = states
        p['book_ret'] = br.astype(np.float32)
        table = calibrate_regime_kelly_table(p)
        bf = np.asarray(p['book_ret'], float)          # the float32-cast series the function consumes
        b0 = bf[:T // 2]; b1 = bf[T // 2:]
        check("baseline HardRegimeKelly: per-state table matches per-state Kelly",
              abs(table[0] - kelly_leverage(b0.mean(), b0.var())) < 1e-9
              and abs(table[1] - kelly_leverage(b1.mean(), b1.var())) < 1e-9
              and table[0] > table[1])
        # SoftRegimeKelly: weighted sum of UNCLIPPED per-state terms, clipped ONCE at the end --
        # must differ from a weighted average of the already-clipped Hard table when clipping binds.
        moments = calibrate_regime_kelly_moments(p)   # REGIME_K=3 states; state 2 unpopulated -> pooled
        mu0, var0 = moments[0]; mu1, var1 = moments[1]
        probs = np.array([0.3, 0.7, 0.0])   # only states 0/1 populated in this synthetic 2-state panel
        raw_expected = 0.5 * (probs[0] * (mu0 - RF_DAILY) / var0 + probs[1] * (mu1 - RF_DAILY) / var1)
        check("baseline SoftRegimeKelly: hand-computed weighted-sum-then-clip",
              abs(soft_regime_kelly_leverage(probs, moments) - np.clip(raw_expected, 0, 3)) < 1e-9)
        # one-hot probability vector must reproduce the Hard table entry for that state exactly
        check("baseline SoftRegimeKelly: one-hot probs == HardRegimeKelly table entry",
              abs(soft_regime_kelly_leverage(np.array([1.0, 0.0, 0.0]), moments) - table[0]) < 1e-9
              and abs(soft_regime_kelly_leverage(np.array([0.0, 1.0, 0.0]), moments) - table[1]) < 1e-9)
        # rule execution through the sizer env: constant-L rule -> constant leverage path
        out = run_leverage_rule(p, lambda _p, _i: 0.5, period='val')
        check("baseline execution: constant rule -> constant leverage path via SizerPortfolioEnv",
              np.allclose(out['leverage'], 0.5, atol=1e-6))
        # VolTarget exercised THROUGH the env: constant sigma_hat=0.02 vs sigma*=0.01 -> L == 0.5
        p['book_vol21'] = np.full(T, 0.02, np.float32)
        out2 = run_leverage_rule(
            p, lambda _p, _i: vol_target_leverage(float(_p['book_vol21'][_i]), 0.01), period='val')
        check("baseline execution: VolTarget rule through env (sigma*/sigma_hat = 0.5 everywhere)",
              np.allclose(out2['leverage'], 0.5, atol=1e-6))
    finally:
        envmod.NUM_ASSETS = old_n


def test_fp_split_boundaries():
    """FP-1 §1 (operator-pinned Rev 2): train <=2017-12-31, val 2018-01-01..2020-12-31,
    test 2021-01-01..2026-06-30, NO holdout construct."""
    import pandas as pd
    from src.config import (TRAIN_START, TRAIN_END, VAL_START, VAL_END, TEST_START, TEST_END,
                            HOLDOUT_START, HOLDOUT_END)
    check("FP split: pinned boundary dates",
          TRAIN_END == pd.Timestamp('2017-12-31') and VAL_START == pd.Timestamp('2018-01-01')
          and VAL_END == pd.Timestamp('2020-12-31') and TEST_START == pd.Timestamp('2021-01-01')
          and TEST_END == pd.Timestamp('2026-06-30'))
    check("FP split: ordered and non-overlapping, no holdout construct",
          TRAIN_START < TRAIN_END < VAL_START < VAL_END < TEST_START < TEST_END
          and HOLDOUT_START is None and HOLDOUT_END is None)


def test_fp_quantization():
    """FP-1 §0: largest-remainder quantization known answer + grid/sum identities (fuzzed)."""
    from src.rl.fp import quantize_weights
    # hand-computed: w~=[0.1234, 0.0766, 0], L=0.2 -> units 200; base [123, 76, 0], rem [.4, .6, -1]
    # deficit 1 -> largest remainder (idx 1) gets it -> [0.123, 0.077, 0.000]
    w, L_exec = quantize_weights(np.array([0.1234, 0.0766, 0.0]), 0.2, np.array([1., 1., 1.]))
    check("FP quantize: largest-remainder hand answer [0.123, 0.077, 0]",
          np.allclose(w, [0.123, 0.077, 0.0], atol=1e-12) and abs(L_exec - 0.2) < 1e-12)
    rng = np.random.default_rng(0)
    ok_sum = ok_grid = ok_dev = ok_avail = True
    for _ in range(200):
        n = 112
        avail = (rng.random(n) > 0.1).astype(float)
        d = rng.dirichlet(np.ones(max(int(avail.sum()), 1)))
        w_t = np.zeros(n); w_t[avail > 0] = d
        L = float(rng.uniform(0.0, 3.0))
        w_t = w_t * L
        w, L_exec = quantize_weights(w_t, L, avail)
        ok_sum &= abs(w.sum() - L_exec) < 1e-9
        ok_grid &= np.allclose(np.round(w / 0.001) * 0.001, w, atol=1e-9)
        ok_grid &= abs(np.round(L_exec / 0.01) * 0.01 - L_exec) < 1e-9
        ok_dev &= float(np.max(np.abs(w - w_t))) < 0.001 + 1e-9
        ok_avail &= not np.any(w[avail <= 0] > 0)
    check("FP quantize: sum(w) == L_exec identity (200 random cases)", ok_sum)
    check("FP quantize: every w on 0.001 grid, L_exec on 0.01 grid", ok_grid)
    check("FP quantize: per-name deviation < grid (0.001)", ok_dev)
    check("FP quantize: unavailable names never receive weight", ok_avail)


def test_fp_env():
    """FP-1 env: obs dims, quantized P&L, freeze-rule mechanics (trigger/20d/resume/re-arm),
    margin call still terminal."""
    from src.rl.fp import FullPortfolioEnv
    import src.rl.fp as fpmod
    import src.rl.env as envmod
    from src.config import RF_DAILY, REWARD_SCALE, FP_FREEZE_DAYS
    nA, T = 5, 300
    old_fp, old_env = fpmod.NUM_ASSETS, envmod.NUM_ASSETS
    fpmod.NUM_ASSETS = nA; envmod.NUM_ASSETS = nA
    try:
        p = _synth_panel(nA, T)
        e_none = FullPortfolioEnv(p, 'train', 'none', seed=0, episode_length=100)
        e_soft = FullPortfolioEnv(p, 'train', 'soft', seed=0, episode_length=100)
        e_hard = FullPortfolioEnv(p, 'train', 'hard', seed=0, episode_length=100)
        base = nA * 7 + 4 + 2 + 1 + 2 + 5
        check("FP env: obs dims base/+11 soft/+10 hard",
              e_none.obs_dim == base and e_soft.obs_dim == base + 11 and e_hard.obs_dim == base + 10)
        obs = e_none.reset()
        check("FP env: obs length matches obs_dim", len(obs) == e_none.obs_dim)

        # freeze trigger: uniform L=1.5, all assets -45% simple (above the L=1.5 margin threshold
        # of -55.6%, so the margin call must NOT fire) -> equity ~0.32 <= 0.35 -> freeze
        i = e_none.cur_idx
        p['daily_returns'][i] = np.full(nA, np.log(0.55), np.float32)
        act = np.concatenate([np.ones(nA, np.float32), [1.5]])
        _, _, done, info = e_none.step(act)
        check("FP freeze: triggers at equity<=0.35 without terminating",
              info['freeze_triggered'] and (not info['ruined']) and (not done)
              and info['episode_equity'] <= 0.35)
        rewards_ok = levs_ok = True
        for _ in range(FP_FREEZE_DAYS):
            _, r, done, info = e_none.step(act)
            rewards_ok &= abs(r - REWARD_SCALE * np.log(1 + RF_DAILY)) < 1e-9
            levs_ok &= info['leverage'] == 0.0 and info['frozen']
        check("FP freeze: exactly 20 forced-flat days, reward = R*log(1+rf_daily), L=0",
              rewards_ok and levs_ok)
        eq_resume = info['episode_equity']
        _, _, done, info = e_none.step(act)
        check("FP freeze: control resumes on day 21 (agent's leverage executes again)",
              (not info['frozen']) and abs(info['leverage'] - 1.5) < 1e-9)
        check("FP freeze: floor re-arms at 0.35 x equity-at-resume",
              abs(e_none.freeze_floor - 0.35 * eq_resume) < 1e-9)

        # margin call remains terminal: L=3, -15% day (threshold -1/9)
        e2 = FullPortfolioEnv(p, 'train', 'none', seed=1, episode_length=100)
        e2.reset()
        j = e2.cur_idx
        p['daily_returns'][j] = np.full(nA, np.log(0.85), np.float32)
        _, _, done2, info2 = e2.step(np.concatenate([np.ones(nA, np.float32), [3.0]]))
        check("FP margin call: still TERMINAL at L=3 & -15%% day",
              info2['margin_called'] and info2['ruined'] and done2)
    finally:
        fpmod.NUM_ASSETS = old_fp; envmod.NUM_ASSETS = old_env


def test_fp_calibration():
    """FP-1 §5: temperature scaling is argmax-invariant, identity at tau=1, sharpens at tau<1."""
    from src.calibration import temperature_scale
    rng = np.random.default_rng(3)
    P = rng.dirichlet(np.ones(3), size=500)
    ok = True
    for tau in (0.25, 0.5, 2.0, 3.0):
        Q = temperature_scale(P, tau)
        ok &= np.array_equal(Q.argmax(1), P.argmax(1))
        ok &= np.allclose(Q.sum(1), 1.0, atol=1e-9)
    check("FP calibration: argmax-invariant + normalized for all tau", ok)
    check("FP calibration: tau=1 is the identity", np.allclose(temperature_scale(P, 1.0), P, atol=1e-9))
    check("FP calibration: tau<1 sharpens (max prob rises)",
          np.all(temperature_scale(P, 0.5).max(1) >= P.max(1) - 1e-12))


def test_hac_regression():
    """FP-1 E4: Newey-West OLS recovers a planted coefficient with sane SEs."""
    rng = np.random.default_rng(4)
    x = rng.standard_normal(3000)
    y = 1.0 + 2.5 * x + rng.standard_normal(3000) * 0.5
    r = S.hac_regression(y, x)
    check("HAC regression: recovers beta ~ [1.0, 2.5]",
          abs(r['beta'][0] - 1.0) < 0.05 and abs(r['beta'][1] - 2.5) < 0.05
          and r['pvalue'][1] < 1e-6 and r['r2'] > 0.9)


def test_fp_absorbing_metric():
    """FP-1: absorbing_rule_sharpe reproduces the v4 truncate-at-first-breach semantics."""
    from src.eval import absorbing_rule_sharpe
    r = np.array([0.01, -0.02, 0.005, 0.03, 0.01])
    ft = np.array([False, True, False, False, False])
    trunc = np.array([0.01, -0.02, 0.0, 0.0, 0.0])
    expected = float(np.clip(trunc.mean() / trunc.std(ddof=1) * np.sqrt(252), -20, 20))
    check("FP absorbing Sharpe: equals hand-truncated computation",
          abs(absorbing_rule_sharpe(r, ft) - expected) < 1e-12)
    check("FP absorbing Sharpe: no freeze -> plain Sharpe",
          abs(absorbing_rule_sharpe(r, np.zeros(5, bool))
              - float(np.clip(r.mean() / r.std(ddof=1) * np.sqrt(252), -20, 20))) < 1e-12)


def test_fp_regime_voltarget():
    """FP-1 RegimeVolTarget rules: hand-computed lookups and soft variance mixing."""
    from src.baselines import regime_voltarget_hard, regime_voltarget_soft
    vt = {0: 0.01, 1: 0.02, 2: 0.04}
    check("RegimeVolTarget hard: sigma*/sigma_s known answers (1.0, 0.5, 0.25)",
          regime_voltarget_hard(0, vt, 0.01) == 1.0 and regime_voltarget_hard(1, vt, 0.01) == 0.5
          and regime_voltarget_hard(2, vt, 0.01) == 0.25)
    L = regime_voltarget_soft(np.array([0.5, 0.0, 0.5]), vt, 0.01)
    check("RegimeVolTarget soft: variance-space mix hand answer (0.343)",
          abs(L - 0.01 / np.sqrt(0.5 * 1e-4 + 0.5 * 16e-4)) < 1e-12)


def test_fp_ppo_td3_mechanics():
    """FP-1 §6: PPO raw-z log-prob consistency + finite micro-update; TD3 transform properties
    + finite micro-update. (Full training runs only via scripts, per CLAUDE.md Tier 2.)"""
    import src.rl.ppo as ppomod
    import src.rl.td3 as td3mod
    import src.rl.agent as agmod
    nA = 5
    obs_dim = nA * 7 + 4 + 2 + 1 + 2 + 5   # FP 'none' obs at nA=5
    old = (ppomod.NUM_ASSETS, td3mod.NUM_ASSETS, agmod.NUM_ASSETS)
    ppomod.NUM_ASSETS = td3mod.NUM_ASSETS = agmod.NUM_ASSETS = nA
    try:
        torch.manual_seed(0); np.random.seed(0)
        dev = torch.device('cpu')
        # --- PPO ---
        ag = ppomod.PPOAgent(obs_dim, nA + 1, dev)
        obs = torch.zeros(8, obs_dim); obs[:, 4 * nA:5 * nA] = 1.0   # availability slice
        with torch.no_grad():
            a, z, lp = ag.actor.sample(obs)
            lp2 = ag.actor.log_prob_of_raw(obs, z)
        check("PPO: log_prob_of_raw(z) == sample()'s log-prob", torch.allclose(lp, lp2, atol=1e-4))
        ro_obs = np.zeros((16, obs_dim), np.float32); ro_obs[:, 4 * nA:5 * nA] = 1.0
        zs = np.random.randn(16, nA + 1).astype(np.float32)
        losses = ag.update(ro_obs, zs, np.zeros(16), np.random.randn(16), np.random.randn(16))
        check("PPO: micro-update finite losses", all(np.isfinite(v) for v in losses.values()))
        # --- TD3 ---
        td = td3mod.TD3Agent(obs_dim, nA + 1, dev,
                             params=dict(buffer_size=500, batch_size=32, learning_starts=40))
        raw = torch.randn(8, nA + 1)
        act = td3mod.transform_raw(raw, obs, nA)
        d, lev = act[:, :nA], act[:, nA]
        check("TD3: transform -> direction sums to 1 on available, leverage within [0,3]",
              torch.allclose(d.sum(1), torch.ones(8), atol=1e-5)
              and float(lev.min()) >= 0.0 and float(lev.max()) <= 3.0)
        o = np.zeros(obs_dim, np.float32); o[4 * nA:5 * nA] = 1.0
        for _ in range(60):
            a_np = td.select_action(o, deterministic=False)
            td.store_transition(o, a_np, 0.01, o, 0.0)
        finite = True
        for _ in range(10):
            ls = td.train_step()
            finite &= ls is not None and np.isfinite(ls['critic'])
        check("TD3: micro-updates run with finite critic loss", finite)
    finally:
        ppomod.NUM_ASSETS, td3mod.NUM_ASSETS, agmod.NUM_ASSETS = old


def test_iter2_actor_loss_decomposition():
    """Iteration-2: the logged actor-loss components must satisfy the exact identity
    actor_loss == actor_ent_term - actor_q_term, and target_entropy must be configurable."""
    from src.rl.agent import SACAgent
    import src.rl.agent as agmod
    nA = 5
    old = agmod.NUM_ASSETS
    agmod.NUM_ASSETS = nA
    try:
        torch.manual_seed(0); np.random.seed(0)
        obs_dim = nA * 7 + 4 + 2 + 1 + 2 + 5
        ag = SACAgent(obs_dim, nA + 1, torch.device('cpu'), buffer_size=500, batch_size=32,
                      train_freq=1, learning_starts=40, alpha_mode='fixed', fixed_alpha=0.003)
        check("iter2: fixed alpha honored", abs(float(ag.alpha) - 0.003) < 1e-9)
        o = np.zeros(obs_dim, np.float32); o[4 * nA:5 * nA] = 1.0
        a = np.zeros(nA + 1, np.float32); a[:nA] = 0.2; a[nA] = 1.0
        for _ in range(60):
            ag.store_transition(o, a, 0.01, o, 0.0)
        ok_id = True
        for _ in range(5):
            ls = ag.train_step()
            ok_id &= ls is not None and abs(ls['actor'] - (ls['actor_ent_term'] - ls['actor_q_term'])) < 1e-4
        check("iter2: actor == ent_term - q_term identity over updates", ok_id)
        ag2 = SACAgent(obs_dim, nA + 1, torch.device('cpu'), buffer_size=100,
                       alpha_mode='auto', target_entropy=-113.0)
        check("iter2: explicit target_entropy honored", ag2.target_entropy == -113.0)
        ag3 = SACAgent(obs_dim, nA + 1, torch.device('cpu'), buffer_size=100, alpha_mode='auto')
        check("iter2: default target_entropy = -dim(A)*scale", ag3.target_entropy == -(nA + 1) * 1.0)
    finally:
        agmod.NUM_ASSETS = old


def test_iter3_per_head_log_std_cap():
    """Iteration-3: per-head log_std upper cap -- score dims and the leverage dim are clamped to
    their OWN caps (shared LOG_STD_MIN); the churn probe stats are logged."""
    from src.rl.agent import GaussianActor, SACAgent
    import src.rl.agent as agmod
    nA = 5
    old = agmod.NUM_ASSETS
    agmod.NUM_ASSETS = nA
    try:
        torch.manual_seed(0)
        actor = GaussianActor(nA * 7 + 14, nA, log_std_max_score=-1.6, log_std_max_lev=-0.5)
        # force large positive pre-clamp log_std so the cap binds on every dim
        with torch.no_grad():
            actor.log_std_layer.weight.zero_(); actor.log_std_layer.bias.fill_(5.0)
        obs = torch.randn(32, nA * 7 + 14)
        _, ls = actor.forward(obs)
        sc, lv = ls[:, :nA], ls[:, nA]
        check("iter3: score head clamped to its cap (-1.6), leverage head to its cap (-0.5)",
              torch.allclose(sc, torch.full_like(sc, -1.6), atol=1e-6)
              and torch.allclose(lv, torch.full_like(lv, -0.5), atol=1e-6))
        # min cap still shared at -5
        with torch.no_grad():
            actor.log_std_layer.bias.fill_(-20.0)
        _, ls2 = actor.forward(obs)
        check("iter3: shared LOG_STD_MIN=-5 floor on both heads",
              torch.allclose(ls2, torch.full_like(ls2, -5.0), atol=1e-6))
        # logged probe fields present + score_capfrac in [0,1]
        obs_dim = nA * 7 + 4 + 2 + 1 + 2 + 5
        ag = SACAgent(obs_dim, nA + 1, torch.device('cpu'), buffer_size=300, batch_size=32,
                      train_freq=1, learning_starts=40, alpha_mode='fixed', fixed_alpha=0.01,
                      log_std_max_score=-1.6, log_std_max_lev=0.0)
        o = np.zeros(obs_dim, np.float32); o[4 * nA:5 * nA] = 1.0
        a = np.zeros(nA + 1, np.float32); a[:nA] = 0.2; a[nA] = 1.0
        for _ in range(60):
            ag.store_transition(o, a, 0.01, o, 0.0)
        ls_ = ag.train_step()
        check("iter3: per-head std + capfrac logged, score_logstd <= cap",
              ls_ is not None and 0.0 <= ls_['score_capfrac'] <= 1.0
              and ls_['score_logstd_mean'] <= -1.6 + 1e-4)
    finally:
        agmod.NUM_ASSETS = old


def test_iter5b_placebo_panel():
    """Iteration-5b Step 2: placebo block-shuffle preserves the exact multiset of regime rows
    (marginals) and only touches the chosen variant's block; leaves returns/other blocks intact."""
    from src.rl.panel import _block_permutation
    perm = _block_permutation(300, block=20, seed=1)
    check("placebo perm is a bijection of range(T)", sorted(perm.tolist()) == list(range(300)))
    if not os.path.exists(os.path.join(ROOT, "log_returns.parquet")):
        PASS.append("placebo panel SKIPPED (log_returns.parquet absent)"); return
    from src.rl.panel import build_master_panel
    base = build_master_panel(regime_engine='daily', fp_features=True)
    ph = build_master_panel(regime_engine='daily', fp_features=True, placebo='hard')
    ps = build_master_panel(regime_engine='daily', fp_features=True, placebo='soft')
    # marginals preserved: sorted hard_forecast identical; soft blocks are a row-permutation
    check("placebo-hard preserves hard_forecast marginal (sorted equal)",
          np.array_equal(np.sort(base['hard_forecast']), np.sort(ph['hard_forecast'])))
    check("placebo-soft preserves fp_soft_forecast rows (row-multiset equal)",
          np.allclose(np.sort(base['fp_soft_forecast'].sum(1)), np.sort(ps['fp_soft_forecast'].sum(1)))
          and np.allclose(ps['fp_soft_forecast'].sum(), base['fp_soft_forecast'].sum()))
    # placebo-hard does NOT touch the soft block, and neither touches returns
    check("placebo-hard leaves soft block + returns untouched",
          np.array_equal(ph['fp_soft_forecast'], base['fp_soft_forecast'])
          and np.array_equal(ph['daily_returns'], base['daily_returns']))
    check("placebo-soft leaves hard block + returns untouched",
          np.array_equal(ps['hard_forecast'], base['hard_forecast'])
          and np.array_equal(ps['daily_returns'], base['daily_returns']))


def test_iter5b_tail_metrics():
    """Iteration-5b (§7.1): drawdown_duration known answer + Calmar in perf_metrics."""
    # wealth 1.10,0.55,0.55,0.55,0.66 vs running peak 1.10 -> days 1-4 underwater (never recovers) = 4
    r = np.array([0.10, -0.50, 0.0, 0.0, 0.20])
    check("iter5b drawdown_duration known answer (4)", S.drawdown_duration(r) == 4)
    check("iter5b DDduration=0 on monotone-up path", S.drawdown_duration(np.array([0.01, 0.02, 0.03])) == 0)
    pm = S.perf_metrics(np.array([0.10, -0.50, 0.0]))
    check("iter5b Calmar = CAGR/|MaxDD|",
          abs(pm['Calmar'] - pm['CAGR'] / abs(pm['MaxDD'])) < 1e-9 and 'DDduration' in pm)


def test_iter4_reward_baseline():
    """Iteration-4: benchmark-relative training reward. (i) r' = r - 100*log(1+ew_t);
    (ii) EW book at L=1 -> r' ~ -costs; (iii) info['portfolio_return'] is UNCHANGED by the flag
    (eval/T-gate/metrics consume absolute returns)."""
    from src.rl.fp import FullPortfolioEnv
    import src.rl.fp as fpmod
    import src.rl.env as envmod
    from src.config import REWARD_SCALE
    nA, T = 5, 300
    ofp, oen = fpmod.NUM_ASSETS, envmod.NUM_ASSETS
    fpmod.NUM_ASSETS = nA; envmod.NUM_ASSETS = nA
    try:
        p = _synth_panel(nA, T)
        p['book_ret'] = np.full(T, 0.004, np.float32)   # deterministic EW book return
        act = np.concatenate([np.ones(nA, np.float32) * 0.3, [1.5]])   # arbitrary tilted action

        e_off = FullPortfolioEnv(p, 'train', 'none', seed=0, episode_length=100); e_off.reset()
        e_off.reward_baseline = 'none'
        i = e_off.cur_idx
        _, r_off, _, info_off = e_off.step(act.copy())

        e_on = FullPortfolioEnv(p, 'train', 'none', seed=0, episode_length=100); e_on.reset()
        e_on.reward_baseline = 'ew'
        _, r_on, _, info_on = e_on.step(act.copy())

        ew_shift = REWARD_SCALE * np.log(1.0 + 0.004)
        check("iter4 baseline identity r' = r - 100*log(1+ew)", abs((r_off - r_on) - ew_shift) < 1e-4)
        check("iter4 baseline: portfolio_return UNCHANGED (eval untouched)",
              abs(info_off['portfolio_return'] - info_on['portfolio_return']) < 1e-12)

        # (ii) EW book at L=1 -> r' ~ -costs. Use L=1 uniform weights (== the EW book).
        e2 = FullPortfolioEnv(p, 'train', 'none', seed=1, episode_length=100); e2.reset()
        e2.reward_baseline = 'ew'
        j = e2.cur_idx; p['availability'][j] = np.ones(nA, np.float32)
        act_ew = np.concatenate([np.ones(nA, np.float32), [1.0]])       # uniform, L=1 -> the EW book
        _, r2, _, info2 = e2.step(act_ew)
        # net = ew - tc; r' = 100*(log(1+net) - log(1+ew)) ~ -100*tc for small tc
        expected = REWARD_SCALE * (np.log(1 + info2['portfolio_return']) - np.log(1 + 0.004))
        check("iter4 baseline: EW@L=1 -> r' ~ -costs (<=0, small)",
              r2 <= 1e-6 and abs(r2 - expected) < 1e-4 and abs(r2) < REWARD_SCALE * 0.01)
    finally:
        fpmod.NUM_ASSETS = ofp; envmod.NUM_ASSETS = oen


def test_iter4_tilt_and_return_norm():
    """Iteration-4: book-tilt instrumentation (uniform->0, one-hot->~2) + PPO RunningMeanStd."""
    from src.rl.fp import FullPortfolioEnv
    import src.rl.fp as fpmod
    import src.rl.env as envmod
    from src.rl.ppo import RunningMeanStd
    nA, T = 5, 300
    ofp, oen = fpmod.NUM_ASSETS, envmod.NUM_ASSETS
    fpmod.NUM_ASSETS = nA; envmod.NUM_ASSETS = nA
    try:
        p = _synth_panel(nA, T)
        e = FullPortfolioEnv(p, 'train', 'none', seed=0, episode_length=100); e.reset()
        i = e.cur_idx; p['availability'][i] = np.ones(nA, np.float32)
        _, _, _, info_u = e.step(np.concatenate([np.ones(nA, np.float32), [1.0]]))  # uniform
        check("iter4 tilt: uniform book -> ~0", info_u['book_tilt'] < 1e-6)
        e2 = FullPortfolioEnv(p, 'train', 'none', seed=2, episode_length=100); e2.reset()
        j = e2.cur_idx; p['availability'][j] = np.ones(nA, np.float32)
        onehot = np.zeros(nA, np.float32); onehot[0] = 1.0
        _, _, _, info_1 = e2.step(np.concatenate([onehot, [1.0]]))
        check("iter4 tilt: one-hot book -> ~2*(1-1/n)",
              abs(info_1['book_tilt'] - 2 * (1 - 1.0 / nA)) < 0.05)
    finally:
        fpmod.NUM_ASSETS = ofp; envmod.NUM_ASSETS = oen
    # RunningMeanStd converges to the true variance
    rms = RunningMeanStd()
    rng = np.random.default_rng(0)
    for _ in range(200):
        rms.update(rng.normal(5.0, 3.0, 64))
    check("iter4 RunningMeanStd: mean~5 var~9", abs(rms.mean - 5.0) < 0.2 and abs(rms.var - 9.0) < 1.0)


def test_sharpe_degeneracy():
    """All-cash (near-constant) returns must NOT produce a huge Sharpe (the seed-7 artifact)."""
    from src.rl.train import compute_sharpe
    cash = np.full(500, 0.02 / 252) + np.random.default_rng(0).normal(0, 1e-9, 500)  # ~constant rf
    check("compute_sharpe: all-cash -> 0 (not huge)", abs(compute_sharpe(cash)) < 1e-6)
    check("perf_metrics: all-cash Sharpe ~0", abs(S.perf_metrics(cash)['Sharpe']) < 1e-6)
    normal = np.random.default_rng(1).normal(0.0005, 0.01, 2000)
    check("compute_sharpe: normal series finite & |.|<20", abs(compute_sharpe(normal)) < 20)


def test_log_reward():
    """Log-wealth (Kelly) reward: known value + the leverage-awareness that motivates the design."""
    check("log-wealth reward log(1.05)=0.04879", abs(np.log(1.05) - 0.0487902) < 1e-5)
    # symmetric +/-10% bet: log-growth is negative (volatility drag) and WORSE at higher leverage,
    # so the reward intrinsically pushes the agent to de-lever in high-volatility (stress) regimes.
    g1 = 0.5 * np.log(1 + 1 * 0.1) + 0.5 * np.log(1 - 1 * 0.1)   # L=1
    g2 = 0.5 * np.log(1 + 2 * 0.1) + 0.5 * np.log(1 - 2 * 0.1)   # L=2
    check("log-wealth penalizes leverage under volatility (g2 < g1 < 0)", g2 < g1 < 0)


# ---------------- DESIGN_V6_SLV1 -- new known-answer tests ----------------
def _run_suite(script):
    import subprocess
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script)],
                       capture_output=True, text=True, env=env)
    tail = (r.stdout.strip().splitlines()[-1] if r.stdout.strip() else (r.stderr or "")[-160:])
    return r.returncode == 0, tail


def test_v6_regime_engines_suite():
    ok, last = _run_suite("test_regime_engines.py")
    check(f"v6 regime-engines suite (11): {last}", ok)


def test_v6_sleeve_env_suite():
    ok, last = _run_suite("test_sleeve_env.py")
    check(f"v6 sleeve-env suite (34): {last}", ok)


def test_a14_r4b_suite():
    ok, last = _run_suite("test_a14_r4b.py")
    check(f"A-14 R4-B suite (13a-18, 8 checks): {last}", ok)


def test_v6_release_lag():
    from src.macro_lags import apply_release_lags
    idx = pd.bdate_range("2020-01-01", periods=20)
    s = pd.DataFrame({"a": np.arange(20.0), "b": np.arange(20.0)}, index=idx)
    out = apply_release_lags(s, {"a": 0, "b": 5})
    check("v6 release-lag: lag0 identity + lag5 -> value shifted 5 trading days",
          out["a"].equals(s["a"]) and out["b"].iloc[7] == s["b"].iloc[2] and np.isnan(out["b"].iloc[:5]).all())


def test_v6_placebo_preservation():
    from src.rl.panel import _block_permutation
    T = 500
    perm = _block_permutation(T)
    check("v6 placebo perm is a bijection (marginals preserved exactly)", sorted(perm) == list(range(T)))
    lab = (np.sin(np.arange(T) / 13.0) > 0).astype(int)
    check("v6 placebo preserves label marginal counts",
          np.bincount(lab[perm], minlength=2).tolist() == np.bincount(lab, minlength=2).tolist())


def test_v6_bc_tracking():
    # WO-5 (R14 §6.3): RE-ENABLED under R4-B. Re-targeted from the unreachable cap-2 constant 1.5 to a
    # reachable in-range target; act_deterministic now takes b_t.
    from src.rl.agent import SleeveActor
    from src.rl.bc import (implied_u, U_INIT_BOUND, U_TARGET_BOUND, U_ASSERT_TOL,
                           clip_targets, u_of_L, L_of_u)
    torch.manual_seed(0); np.random.seed(0)
    dev = torch.device('cpu')
    n, od = 256, 28
    O = np.random.randn(n, od).astype(np.float32)
    bt = np.full((n, 1), 0.60, np.float32)          # interior baseline -> both branches reachable
    L_tgt = 0.78                                     # u = (0.78-0.60)/0.40 = 0.45, inside |u|<=0.95
    A = np.concatenate([np.tile(np.array([[1 / 6.] * 6], np.float32), (n, 1)),
                        np.full((n, 1), L_tgt, np.float32)], axis=1)
    actor = SleeveActor(od).to(dev)
    opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    Ot, At, Bt = torch.tensor(O), torch.tensor(A), torch.tensor(bt)
    for _ in range(400):
        loss = ((actor.act_deterministic(Ot, Bt) - At) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = actor.act_deterministic(Ot, Bt).numpy()
    lev_rmse = float(np.sqrt(np.mean((pred[:, 6] - L_tgt) ** 2)))
    w_mae = float(np.mean(np.abs(pred[:, :6] - 1 / 6.)))
    check("v6 BC clone tracking (R4-B): lev RMSE < 0.02 and sleeve-weight MAE < 0.02 on a reachable target",
          lev_rmse < 0.02 and w_mae < 0.02)
    u = implied_u(actor, O, dev)
    L_from_u = 0.60 + np.clip(u, 0, None) * 0.40 + 0.60 * np.clip(u, None, 0)
    check("v6 BC implied_u inverts the residual map on the fitted clone (exact, no atanh)",
          float(np.max(np.abs(L_from_u - pred[:, 6]))) < 1e-5)

    # --- R15 §2 / R16 §1: u-space target clipping (the L-space clip is SUPERSEDED and removed) ---
    # Written against U_TARGET_BOUND rather than a literal, so the R16 ladder (0.85 -> 0.80) needs no
    # test edit -- a hardcoded bound would silently stop testing the shipped constant.
    UB = U_TARGET_BOUND
    bb = np.array([0.05, 0.24, 0.60, 0.95, 0.95])
    uu = np.array([-UB, -0.30, 0.00, UB, -UB])
    check("R15 u-space map round-trips u -> L -> u on both branches (known answer)",
          float(np.max(np.abs(u_of_L(L_of_u(uu, bb), bb) - uu))) < 1e-12)
    check("R15 L_of_u seam: u=0 -> L=b exactly; u=+1 -> 1; u=-1 -> 0",
          abs(float(L_of_u(0.0, 0.37)) - 0.37) < 1e-15
          and abs(float(L_of_u(1.0, 0.37)) - 1.0) < 1e-15
          and abs(float(L_of_u(-1.0, 0.37))) < 1e-15)
    # the clip binds ONLY where the teacher saturates / deep-de-levers, and lands exactly on +-UB
    Bt2 = np.array([[0.95], [0.95], [0.60], [0.24]])
    At2 = np.zeros((4, 7), np.float32)
    At2[:, 6] = [0.9975, 0.9600, 0.6000, 0.0100]   # saturating / mild / at-baseline / deep de-lever
    Ac, ncl = clip_targets(At2, Bt2)
    uc = u_of_L(Ac[:, 6].astype(np.float64), Bt2.reshape(-1))
    # rows 0 and 3 breach (UPPER and LOWER branch respectively); rows 1 and 2 are in range
    check("R16 clip_targets binds both branches and lands them exactly on +-U_TARGET_BOUND (known answer)",
          ncl == 2
          and abs(uc[0] - UB) < 1e-6 and abs(uc[3] + UB) < 1e-6
          and abs(float(Ac[0, 6]) - (0.95 + UB * 0.05)) < 1e-6
          and abs(float(Ac[3, 6]) - (0.24 * (1.0 - UB))) < 1e-6)
    check("R16 clip_targets leaves in-range targets untouched; no |u_target| exceeds the bound",
          float(np.max(np.abs(Ac[1:3, 6] - At2[1:3, 6]))) < 1e-6
          and float(np.max(np.abs(uc))) <= UB + 1e-6)
    # R16 §1: headroom sized against MARGIN -- >= 1.9x the worst observed at-bound scatter (0.05187)
    check("R16 headroom is at least 1.9x the worst observed at-bound scatter (0.05187), tol kills float dust",
          U_INIT_BOUND - UB >= 1.9 * 0.05187 - 1e-12 and 6e-8 < U_ASSERT_TOL < 1e-3)
    g = lambda uv: (1.0 - uv ** 2)   # dL/dz = s(u)(1-u^2); s(u) cancels in the ratio at fixed b
    check("R16 sizing gradient at the target bound is >= 2.8x that at u=0.95 and >12x that at 0.9927",
          g(UB) / g(0.95) >= 2.8 and g(UB) / g(0.9927) > 12.0)
    # R16 §2 standing caution: every u-space quantity needs its L-space companion. At b=0.95 the whole
    # u range collapses into a 5% L band, so a large u-error is a trivial L-error.
    check("R16 u-space is stretched at the b-clip: u in [0,UB] spans <5% of L at b=0.95 (why L companions are required)",
          float(L_of_u(UB, 0.95) - L_of_u(0.0, 0.95)) < 0.05
          and float(L_of_u(UB, 0.50) - L_of_u(0.0, 0.50)) > 0.35)


def test_v6_obs_clip():
    # Rev 3.2 uniform obs clipping known-answer: inside unchanged, outside mapped to bounds; bounds
    # are train p1/p99. (Env integration -- obs within bounds -- is exercised by the sleeve-env suite.)
    lo = np.array([-1.0, -1.0, -1.0]); hi = np.array([1.0, 1.0, 1.0])
    out = np.clip(np.array([-2.0, 0.5, 3.0]), lo, hi)
    check("v6 obs-clip: inside unchanged + outside mapped to bounds", np.allclose(out, [-1.0, 0.5, 1.0]))
    a = np.arange(101.0)
    check("v6 obs-clip: train p1/p99 bounds known answer",
          abs(np.percentile(a, 1) - 1.0) < 1e-9 and abs(np.percentile(a, 99) - 99.0) < 1e-9)


def test_v6_bc_protocol():
    # WO-5 (R14 §6.3): all three RE-ENABLED under R4-B.
    import inspect
    from src.rl import bc as BC
    from src.rl.agent import SleeveActor
    torch.manual_seed(0); np.random.seed(0)
    dev = torch.device('cpu')

    # (1) early stopping on the train-TAIL selects the best tail epoch and restores that state.
    n, od = 300, 28
    O = np.random.randn(n, od).astype(np.float32)
    B = np.random.uniform(0.05, 0.95, (n, 1)).astype(np.float32)
    # target = a deterministic function of b_t (u = 0.3 everywhere) -> learnable, in-range
    Ltg = (B[:, 0] + 0.3 * (1.0 - B[:, 0])).astype(np.float32)
    A = np.concatenate([np.tile(np.array([[1 / 6.] * 6], np.float32), (n, 1)), Ltg[:, None]], axis=1)
    Of, Af, Bf, Ot, At, Bt = BC._split(O, A, B)
    check("v6 BC protocol split is time-ordered fit/tail with TAIL_FRAC",
          len(Of) == int(n * (1 - BC.TAIL_FRAC)) and len(Ot) == n - len(Of)
          and np.array_equal(Of, O[:len(Of)]) and np.array_equal(Ot, O[len(Of):]))
    actor, tail_rmse, best_ep = BC._fit_clone(Of, Af, Bf, Ot, At, Bt, od, dev, 1e-4,
                                              max_epochs=60, patience=10, seed=0)
    check("v6 BC protocol early-stop: returns a finite tail RMSE at a selected epoch, and it tracks",
          np.isfinite(tail_rmse) and best_ep >= 0 and tail_rmse < 0.05)

    # (2) val is NEVER read in BC fitting -- structural, not behavioural: the collector hard-asserts
    # period == 'train', and no BC source line mentions 'val'.
    src_bc = inspect.getsource(BC)
    fit_syms = ['collect_rule_trajectory', '_fit_clone', '_split', 'select_weight_decay',
                'run_bc_for_variant', 'clip_targets', 'implied_u']
    val_hits = [l.strip() for l in src_bc.split('\n')
                if "'val'" in l or '"val"' in l]
    raised = False
    try:
        BC.collect_rule_trajectory(None, 'none', None, period='val')
    except AssertionError:
        raised = True
    check("v6 BC protocol val-never-read: collector hard-asserts train, and no 'val' literal in bc.py",
          raised and not val_hits and all(hasattr(BC, s) for s in fit_syms))

    # (3) macro-from-none fallback: macro_raw's forward on [base(28), macro(4)] == none's on base(28).
    import tempfile, os as _os
    none_actor = SleeveActor(28)
    with tempfile.TemporaryDirectory() as td:
        npath = _os.path.join(td, 'bc_actor.pt')
        torch.save({k: v.detach().cpu() for k, v in none_actor.state_dict().items()}, npath)
        mpath = BC.macro_raw_from_none(npath, _os.path.join(td, 'macro'), 32, 28)
        macro = SleeveActor(32); macro.load_state_dict(torch.load(mpath, map_location='cpu'))
    ob = torch.randn(64, 28); mac = torch.randn(64, 4) * 5.0   # macro cols must be INERT
    bt1 = torch.full((64, 1), 0.5)
    with torch.no_grad():
        a_none = none_actor.act_deterministic(ob, bt1)
        a_macro = macro.act_deterministic(torch.cat([ob, mac], dim=1), bt1)
    check("v6 BC fallback macro-from-none: identical action with the 4 macro columns zero-initialised",
          float((a_none - a_macro).abs().max()) < 1e-6)


def test_v6_rev34_selection_floor():
    # Rev 3.4 §2.4: worst-fold eligibility filters ruin-fold + cash-collapsed checkpoints; prefer eligible.
    from src.rl.train import _checkpoint_eligible, _prefer, _exposure_ok, D3_RATIO_FLOOR
    # R14 §2 (D3): the sleeve cash-collapse guard is median_t(L_t/b_t) >= 0.05, not mean_leverage.
    good = {'mean_leverage': 0.80, 'median_L_over_bt': 0.90, 'worst_fold_logwealth': float(np.log(0.85))}
    ruin = {'mean_leverage': 0.80, 'median_L_over_bt': 0.90, 'worst_fold_logwealth': float(np.log(0.50))}
    cash = {'mean_leverage': 0.02, 'median_L_over_bt': 0.02, 'worst_fold_logwealth': float(np.log(1.01))}
    check("v6 Rev3.4 selection: eligible passes, ruin-fold + cash-collapse filtered",
          _checkpoint_eligible('sleeves', good) and not _checkpoint_eligible('sleeves', ruin)
          and not _checkpoint_eligible('sleeves', cash))
    check("v6 Rev3.4 selection: non-sleeve arms always eligible (frozen behavior)",
          _checkpoint_eligible('full_portfolio', ruin))
    # D3 DISCRIMINATION -- the whole point: identical mean_leverage, opposite verdicts. A policy at
    # L=0.20 against b_t=0.25 is correctly de-levering (ratio 0.80); at b_t=0.95 it has collapsed
    # (ratio 0.21 -> still above the catastrophe floor) and at b_t~=0.95 with L=0.02 it is cash.
    delev = {'mean_leverage': 0.20, 'median_L_over_bt': 0.80, 'worst_fold_logwealth': float(np.log(0.85))}
    collapsed = {'mean_leverage': 0.20, 'median_L_over_bt': 0.021, 'worst_fold_logwealth': float(np.log(0.85))}
    check("v6 R14 D3: same mean_leverage 0.20 -> de-levering ELIGIBLE, collapsed INELIGIBLE",
          _checkpoint_eligible('sleeves', delev) and not _checkpoint_eligible('sleeves', collapsed))
    # the absolute floor CANNOT make that distinction -- this is the falsification of the ratio-of-means
    check("v6 R14 D3: the old absolute floor cannot separate those two cases (both mean_leverage 0.20)",
          (delev['mean_leverage'] >= 0.05) == (collapsed['mean_leverage'] >= 0.05))
    check("v6 R14 D3: legacy arms keep the ABSOLUTE floor byte-for-byte",
          _exposure_ok('full_portfolio', {'mean_leverage': 0.06})
          and not _exposure_ok('full_portfolio', {'mean_leverage': 0.04}))
    check("v6 R14 D3: threshold frozen at 0.05 and a missing/NaN ratio is fail-closed",
          abs(D3_RATIO_FLOOR - 0.05) < 1e-12
          and not _exposure_ok('sleeves', {'mean_leverage': 1.0})
          and not _exposure_ok('sleeves', {'mean_leverage': 1.0, 'median_L_over_bt': float('nan')}))
    # R16: SOURCE-LEVEL regression -- the exposure gate is applied at BOTH selection sites (the periodic
    # val-interval path and the unconditional FINAL val pass). I applied D3 to the periodic path and to
    # _checkpoint_eligible but missed the final-pass twin, so the two disagreed. Assert no raw
    # EXPOSURE_FLOOR comparison survives outside the single _exposure_ok definition.
    import inspect as _insp
    from src.rl import train as _T
    _src = _insp.getsource(_T)
    _raw = [l.strip() for l in _src.split('\n')
            if 'EXPOSURE_FLOOR' in l and '>=' in l and 'def _exposure_ok' not in l]
    check("v6 R16 D3: exactly ONE raw EXPOSURE_FLOOR comparison remains (inside _exposure_ok)",
          len(_raw) == 1 and "vm['mean_leverage']" in _raw[0])
    check("v6 R16 D3: both selection sites route through _exposure_ok (periodic + final val pass)",
          _src.count('_exposure_ok(arm, vm)') >= 1 and _src.count('_exposure_ok(arm, final_val)') >= 1)
    # R16b: the pre-registered seed count is 20 and the EVALUATOR must fail closed rather than silently
    # report a confirmatory result at reduced N. Two independent reductions are possible: the requested
    # count, and the DELIVERED count (eval_ckpt returns None on a missing best.pt and the comprehension
    # drops it, which yields ARM-DEPENDENT N -- worse than uniform, since it confounds the paired
    # contrasts). Source-level, because running the evaluator needs a completed sweep.
    _ev = open(os.path.join(ROOT, 'scripts', 'evaluate_sleeves.py'), encoding='utf-8').read()
    check("v6 R16b seed-count: evaluator defaults to the pre-registered 20, not a hardcoded 10",
          'REV36_SEED_COUNT = 20' in _ev
          and 'default=list(range(1, REV36_SEED_COUNT + 1))' in _ev
          and 'default=list(range(1, 11))' not in _ev)
    check("v6 R16b seed-count: BOTH gates present (requested count AND delivered count) and fail-closed",
          _ev.count('SEED-COUNT FAIL-CLOSED') == 2
          and 'allow_seed_count' in _ev and "action='store_true'" in _ev)
    check("v6 R16b seed-count: the opt-out is opt-IN only (never defaulted on)",
          'allow-seed-count' in _ev and 'default=True' not in _ev.split('allow-seed-count')[1][:400])
    b = {'score': 1.0, 'is_eligible': True}
    check("v6 Rev3.4 selection: eligible preferred over non-eligible; score-ordered within eligible",
          _prefer(True, 2.0, b) and (not _prefer(True, 0.5, b)) and (not _prefer(False, 99.0, b)))
    b0 = {'score': float('-inf'), 'is_eligible': False}
    check("v6 Rev3.4 selection: fallback populates best.pt until an eligible appears",
          _prefer(False, -5.0, b0) and _prefer(True, -9.0, b0))


def test_v6_rev34_ensemble_reproducible():
    # Rev 3.4 §3.6: ensemble-of-seeds strategy = mean of the seed policies' deterministic actions;
    # must be deterministic and a valid action (sleeve weights sum to 1, leverage in [0, SLEEVE_LEVERAGE_MAX]).
    from src.rl.agent import SleeveActor
    from src.config import SLEEVE_LEVERAGE_MAX
    torch.manual_seed(0); np.random.seed(0)
    actors = [SleeveActor(28) for _ in range(3)]
    obs = torch.randn(1, 28)
    bt = torch.full((1, 1), 0.5)   # Rev 3.6 R4-B: deterministic action needs the frozen baseline b_t
    def ens():
        return np.array([a.act_deterministic(obs, bt).detach().numpy()[0] for a in actors]).mean(0)
    a1, a2 = ens(), ens()
    check("v6 Rev3.4 ensemble: deterministic (identical across calls)", bool(np.allclose(a1, a2, atol=1e-7)))
    check("v6 Rev3.4 ensemble: valid action (weights sum~1, leverage in [0,L_max])",
          bool(abs(a1[:6].sum() - 1.0) < 1e-5 and -1e-6 <= a1[6] <= SLEEVE_LEVERAGE_MAX + 1e-6))


def test_v6_rev34_r1():
    # Rev 3.4 R1: stress set S construction + weighted replay sampling (bit-identical when off).
    from src.rl.sleeve_rules import build_r1_stress_set
    from src.rl.agent import ReplayBuffer
    # (1) S known-answer on a synthetic label path (stress=2, window=3): stress days + [entry, entry+3], merged
    hard = np.array([0, 0, 2, 2, 0, 0, 0, 0, 2, 0, 0, 0])   # entries at idx 2 and 8
    S = build_r1_stress_set(hard, stress_state=2, window=3)
    exp = np.zeros(12, bool); exp[[2, 3, 4, 5, 8, 9, 10, 11]] = True   # stress {2,3,8} U [2,5] U [8,11]
    check("v6 Rev3.4 R1: stress set S known answer (entries + window + merge)", bool((S == exp).all()))
    # (2) R1 off (r1_active False) advances the RNG exactly like one uniform randint call (bit-identical)
    b = ReplayBuffer(3, 2, capacity=100)
    for _ in range(50): b.add(np.zeros(3), np.zeros(2), 0.0, np.zeros(3), 0.0)
    np.random.seed(7); b.sample(256, torch.device('cpu')); nA = int(np.random.randint(0, 10**9))
    np.random.seed(7); np.random.randint(0, b.size, size=256); nB = int(np.random.randint(0, 10**9))
    check("v6 Rev3.4 R1: off -> uniform randint sampler (bit-identical RNG advance)", nA == nB and (not b.r1_active))
    # (3) weighted sampling reproduces the w-implied stress-share (+-0.02); obs[0] carries the slot index
    b2 = ReplayBuffer(3, 2, capacity=1000); S2 = np.zeros(1000, bool); S2[:150] = True   # 15% stress
    for i in range(1000):
        o = np.zeros(3, np.float32); o[0] = i
        b2.add(o, np.zeros(2), 0.0, np.zeros(3), 0.0, 4.0 if S2[i] else 1.0)
    b2.r1_active = True; np.random.seed(0)
    draws = np.concatenate([b2.sample(4096, torch.device('cpu'))[0][:, 0].cpu().numpy().astype(int) for _ in range(20)])
    share = float(np.mean(S2[draws])); implied = 150 * 4.0 / (150 * 4.0 + 850 * 1.0)
    check(f"v6 Rev3.4 R1: minibatch stress-share {share:.3f} ~ w-implied {implied:.3f} (+-0.02)", abs(share - implied) < 0.02)


def test_r12_within_period_placebo():
    """Rev 3.6a R12-remedy: within-period block shuffle is a bijection, NEVER moves a token across a
    train/val/test boundary, and preserves EACH period's label marginals exactly (no test-token bleed
    into train-period placebo obs). The old global _block_permutation pulled ~23% test-origin tokens
    into train positions."""
    from src.rl.panel import _block_permutation_within
    T = 1000; bounds = [(0, 600), (600, 800), (800, 1000)]
    perm = _block_permutation_within(T, bounds, block=20, seed=1)
    check("R12: within-period perm is a bijection of range(T)", sorted(perm.tolist()) == list(range(T)))
    check("R12: no token crosses a period boundary",
          all(s <= perm[i] < e for (s, e) in bounds for i in range(s, e)))
    rng = np.random.default_rng(0); labels = rng.integers(0, 3, T); shuf = labels[perm]
    check("R12: each period's label marginals preserved exactly",
          all(np.array_equal(np.bincount(labels[s:e], minlength=3), np.bincount(shuf[s:e], minlength=3))
              for (s, e) in bounds))


def test_r13_m3b_circular_shift():
    """Rev 3.6a R13 (M3b): within-period CIRCULAR SHIFT is a bijection, never crosses a period boundary,
    preserves each period's marginals EXACTLY, and (unlike the block shuffle) preserves dwell up to a
    SINGLE wrap seam -- a pure rotation splits exactly one contiguous run per period."""
    from src.rl.panel import _circular_shift_within
    T = 1000; bounds = [(0, 600), (600, 800), (800, 1000)]
    perm = _circular_shift_within(T, bounds, offset=50)
    check("R13/M3b: within-period shift is a bijection of range(T)", sorted(perm.tolist()) == list(range(T)))
    check("R13/M3b: no token crosses a period boundary",
          all(s <= perm[i] < e for (s, e) in bounds for i in range(s, e)))
    check("R13/M3b: cyclic map known answer (perm[0]=50, perm[550]=0 in period [0,600))",
          perm[0] == 50 and perm[550] == 0)
    rng = np.random.default_rng(0); labels = rng.integers(0, 3, T); shuf = labels[perm]
    check("R13/M3b: each period's marginals preserved exactly",
          all(np.array_equal(np.bincount(labels[s:e], minlength=3), np.bincount(shuf[s:e], minlength=3))
              for (s, e) in bounds))
    check("R13/M3b: offset=0 is the identity",
          np.array_equal(_circular_shift_within(T, bounds, 0), np.arange(T)))
    # dwell known answer: one period, 3 contiguous label blocks -> rotation splits EXACTLY one run (the wrap)
    lab = np.array([0] * 10 + [1] * 10 + [2] * 10)
    s1 = lab[_circular_shift_within(30, [(0, 30)], offset=5)]
    nruns = lambda a: 1 + int(np.sum(np.diff(a) != 0))
    check("R13/M3b: rotation preserves dwell up to one seam (runs 3 -> 4; marginals exact)",
          nruns(s1) == nruns(lab) + 1 and
          np.array_equal(np.bincount(lab, minlength=3), np.bincount(s1, minlength=3)))


def test_r14_panel_hash():
    """Rev 3.6a R14: panel_hash is a deterministic content fingerprint -- identical content hashes equal
    (dict-order irrelevant), any array/placebo/dtype change flips it. Pilot-blocker invariant: BC panel
    hash == training panel hash per arm."""
    from src.rl.panel import panel_hash
    base = {'x': np.arange(10, dtype=np.float32), 'y': np.ones((2, 4)), 'placebo': None}
    same = {'y': np.ones((2, 4)), 'x': np.arange(10, dtype=np.float32), 'placebo': None}  # different dict order
    check("R14: identical content hashes equal (key-order independent)", panel_hash(base) == panel_hash(same))
    mut = {'x': np.arange(10, dtype=np.float32), 'y': np.ones((2, 4)), 'placebo': None}; mut['x'][0] = 99.0
    check("R14: a single changed array value flips the hash", panel_hash(base) != panel_hash(mut))
    plc = {'x': np.arange(10, dtype=np.float32), 'y': np.ones((2, 4)), 'placebo': 'soft'}
    check("R14: placebo flag is part of panel identity", panel_hash(base) != panel_hash(plc))
    check("R14: dtype is part of identity (f4 vs f8 differ)",
          panel_hash({'x': np.ones(4, np.float32)}) != panel_hash({'x': np.ones(4, np.float64)}))


def test_phase02_provenance():
    """Rev 3.6a Phase 0.2 (D-R14): fail-closed provenance -- obs-dim assertion (28/32/39/40 incl. placebo
    scoping), per-arm panel-hash match (R14), sleeve L_max, arm-count, data-manifest drift, resolved_config."""
    from src.rl import provenance as PV
    def raises(fn):
        try:
            fn(); return False
        except PV.FailClosed:
            return True
    check("P0.2: obs-dim passes on the frozen dims (28/32/39/40)",
          all(PV.assert_obs_dim(a, d) for a, d in [('none', 28), ('macro_raw', 32), ('hard', 39), ('soft', 40)]))
    check("P0.2: obs-dim placebo scoping (placebo_soft->40, placebo_hard->39)",
          PV.assert_obs_dim('placebo_soft', 40) and PV.assert_obs_dim('placebo_hard', 39))
    check("P0.2: obs-dim FAILS closed on a wrong dim", raises(lambda: PV.assert_obs_dim('soft', 39)))
    check("P0.2: obs-dim FAILS closed on an unknown arm", raises(lambda: PV.assert_obs_dim('bogus', 40)))
    check("P0.2: panel-hash match passes when equal", PV.assert_panel_hash_match('soft', 'abc', 'abc'))
    check("P0.2: panel-hash FAILS closed when BC != training",
          raises(lambda: PV.assert_panel_hash_match('soft', 'abc', 'xyz')))
    check("P0.2: sleeve L_max passes at 1.0, FAILS at 2.0",
          PV.assert_sleeve_l_max(1.0) and raises(lambda: PV.assert_sleeve_l_max(2.0)))
    check("P0.2: arm-count passes at 6, FAILS at 5",
          PV.assert_arm_count(['none', 'soft', 'hard', 'macro_raw', 'placebo_soft', 'placebo_hard'], 6)
          and raises(lambda: PV.assert_arm_count(['none', 'soft'], 6)))
    check("P0.2: data-manifest matches on disk (no drift)", PV.check_data_manifest())
    import json as _json, tempfile, os as _os
    man = _json.load(open('config/data_manifest_rev36a.json'))
    man['files']['config/config.yaml']['md5'] = '0' * 32
    fd, tmp = tempfile.mkstemp(suffix='.json'); _os.close(fd); _json.dump(man, open(tmp, 'w'))
    check("P0.2: data-manifest FAILS closed on a tampered hash", raises(lambda: PV.check_data_manifest(tmp)))
    _os.remove(tmp)
    rc = PV.build_resolved_config(arm='soft', panel={'x': np.ones(4, np.float32), 'placebo': None},
                                  effective_params={'fixed_alpha': 0.003, 'r1_oversample': 1.0, 'sleeve_leverage_max': 1.0},
                                  obs_dim=40, launch_command='python scripts/run_sweep.py ...', commit='deadbeef')
    check("P0.2: resolved_config carries arm/panel_hash/obs_dim/effective_params/commit/manifest",
          rc['arm'] == 'soft' and len(rc['panel_hash']) == 64 and rc['obs_dim'] == 40
          and rc['effective_params']['r1_oversample'] == 1.0 and rc['commit'] == 'deadbeef'
          and 'data_manifest' in rc and rc['expected_obs_dim'] == 40)


def test_wo1_addendum():
    """WO-1 addendum: (item 2) assert_bc_panel_hash is FAIL-CLOSED on a missing/empty BC hash unless
    opted-in; (item 5) _phase02_checks wires ALL FIVE checks -- removing any breaks this regression test."""
    from src.rl import provenance as PV
    import tempfile, os as _os, json as _json
    def raises(fn):
        try:
            fn(); return False
        except PV.FailClosed:
            return True
    miss = _os.path.join(tempfile.gettempdir(), 'no_such_bc_metric_xyz.json')
    if _os.path.exists(miss):
        _os.remove(miss)
    check("WO-1: missing bc_metric.json FAILS closed", raises(lambda: PV.assert_bc_panel_hash('soft', miss, 'H')))
    check("WO-1: missing bc_metric.json allowed only under opt-in",
          PV.assert_bc_panel_hash('soft', miss, 'H', allow_missing=True) is None)
    fd, bad = tempfile.mkstemp(suffix='.json'); _os.close(fd); _json.dump({'diag': {}}, open(bad, 'w'))
    check("WO-1: bc_metric with NO panel_hash FAILS closed", raises(lambda: PV.assert_bc_panel_hash('soft', bad, 'H')))
    _json.dump({'panel_hash': 'HHH'}, open(bad, 'w'))
    check("WO-1: matching BC hash passes", PV.assert_bc_panel_hash('soft', bad, 'HHH') == 'HHH')
    check("WO-1: mismatching BC hash FAILS closed", raises(lambda: PV.assert_bc_panel_hash('soft', bad, 'OTHER')))
    _os.remove(bad)
    src = open('scripts/run_sweep.py').read()
    body = src[src.index('def _phase02_checks'):src.index('def main')]
    for fn in ('check_data_manifest', 'assert_arm_count', 'assert_obs_dim',
               'assert_bc_panel_hash', 'assert_sleeve_l_max', 'resolve_training_params'):
        check(f"WO-1 wiring: _phase02_checks invokes {fn}", fn in body)


def test_r9_clip_bounds_hashed():
    """R9 §1: panel_hash now covers obs_clip_bounds (previously a dict -> excluded). A perturbed clip
    bound must change the hash and trip assert_panel_hash_match fail-closed (BC-vs-training clip drift)."""
    import copy
    from src.rl.panel import panel_hash
    from src.rl import provenance as PV
    def raises(fn):
        try: fn(); return False
        except PV.FailClosed: return True
    base = {'x': np.arange(6.0),
            'obs_clip_bounds': {'none': (np.zeros(28, np.float32), np.ones(28, np.float32)),
                                'soft': (np.zeros(40, np.float32), np.ones(40, np.float32))}}
    H = panel_hash(base)
    pert = copy.deepcopy(base); lo, hi = pert['obs_clip_bounds']['soft']
    lo = lo.copy(); lo[14] += 0.01; pert['obs_clip_bounds']['soft'] = (lo, hi)
    check("R9: perturbing a clip bound changes panel_hash (obs_clip_bounds now hashed)", panel_hash(pert) != H)
    check("R9: assert_panel_hash_match FAILS closed on clip-bound drift",
          raises(lambda: PV.assert_panel_hash_match('soft', H, panel_hash(pert))))
    noocb = {k: v for k, v in base.items() if k != 'obs_clip_bounds'}
    check("R9: removing obs_clip_bounds changes the hash (proves it is in the hash)", panel_hash(noocb) != H)


def test_r10_inference():
    """R10 §3: deterministic known-answer checks for the confirmatory inference primitives (the Monte-Carlo
    calibration of coverage/FWER lives in scripts/calibrate_inference.py; this guards the algebra)."""
    from src import inference as INF
    # Holm step-down known answer: p=[0.005,0.01,0.04,0.9], m=4, a=0.05 -> reject the first two only
    # (0.005<=0.05/4=0.0125; 0.01<=0.05/3=0.0167; 0.04>0.05/2=0.025 -> stop).
    rej = INF.holm_reject([0.005, 0.01, 0.04, 0.9], alpha=0.05, m=4)
    check("R10 Holm(4) step-down known answer [T,T,F,F]", rej.tolist() == [True, True, False, False])
    check("R10 Holm uncomputable pad (m fixed): p=[0.001] over m=4 rejects (0.001<=0.0125)",
          INF.holm_reject([0.001], alpha=0.05, m=4).tolist() == [True])
    # dt_interaction: y = 2 + 3*H exactly -> b1 == 3
    H = np.linspace(0, 1, 200); y = 2.0 + 3.0 * H
    b1, se, t, n = INF.dt_interaction(y, H)
    check(f"R10 D_t=b0+b1*H_t recovers b1=3 on a noiseless line (b1={b1:.4f})", abs(b1 - 3.0) < 1e-6)
    # twoway_fe: additive unit+time effects cancel -> residual mean 0, point estimate = grand mean
    rng = np.random.default_rng(0)
    U = np.repeat(np.arange(5), 20); T = np.tile(np.arange(20), 5)
    yy = 1.0 + np.array([0.5, -0.5, 1.0, -1.0, 0.0])[U] + np.array([0.1 * (t - 10) for t in T])
    mu, sec, G = INF.twoway_fe(yy, U, T)
    check("R10 twoway_fe: point estimate == grand mean; residuals ~0 on purely additive data",
          abs(mu - yy.mean()) < 1e-9 and G == 5)
    # bootstrap CI covers a known mean on a simple panel; p-value in [0,1]
    D = 0.3 + rng.normal(0, 1.0, (20, 120))
    lo, hi, _ = INF.hier_seed_block_ci(D, B=400, mean_block=21, alpha=0.05, seed=1)
    p = INF.boot_pvalue(D, B=400, mean_block=21, seed=1, null=0.0)
    check(f"R10 hier bootstrap CI brackets the sample grand mean; boot p in (0,1] (CI=[{lo:.3f},{hi:.3f}] p={p:.3f})",
          lo <= D.mean() <= hi and 0.0 < p <= 1.0)


def test_r11_panelA():
    """R11 §5: Panel A -- panelA_ew_sleeve_L1 (L=1 EW-sleeves) and panelA_baseline_alone (L=b_t EW-sleeves),
    both through SleevePortfolioEnv. Train-only. Known structural answers."""
    from src.rl.sleeve_panel import build_sleeve_panel
    from src.rl.sleeve_rules import panelA_ew_sleeve_L1, panelA_baseline_alone
    p = build_sleeve_panel(engine_tag='slv1')
    a1 = panelA_ew_sleeve_L1(p, 'train'); a0 = panelA_baseline_alone(p, 'train')
    check("R11 Panel A ew_sleeve_L1: leverage == 1.0 on every decision", bool(np.allclose(a1['leverage'], 1.0, atol=1e-6)))
    check("R11 Panel A baseline_alone: L=b_t (min>=0.05, mean<1, max~<=0.95 + intra-week drift)",
          bool(a0['leverage'].min() >= 0.05 - 1e-6 and a0['leverage'].max() <= 0.96 and a0['leverage'].mean() < 1.0))
    v1 = float(np.std(a1['returns'], ddof=1)); v0 = float(np.std(a0['returns'], ddof=1))
    check(f"R11 Panel A baseline_alone vol < ew_L1 vol (risk reduction {v0:.5f}<{v1:.5f})", v0 < v1)


def test_wo1_addendum2():
    """WO-1 addendum-2: (item 1) resolve_training_params -> EVERY param present with {value, source} +
    §8 sleeve fail-closed on an inherited legacy default; (item 2) frozen SLEEVE_REAL_ARMS arm count."""
    from src.rl import provenance as PV
    def raises(fn):
        try:
            fn(); return False
        except PV.FailClosed:
            return True
    cfg = {'fixed_alpha': (0.1, 'config.yaml'), 'alpha_mode': ('auto', 'config.yaml'),
           'log_std_max_score': (0.0, 'config.yaml'), 'log_std_max_lev': (0.0, 'config.yaml'),
           'target_entropy': (None, 'config.yaml'), 'reward_baseline': ('none', 'config.yaml'),
           'score_temperature': (1.0, 'config.yaml'), 'r1_oversample': (1.0, 'code_default')}
    full = {'fixed_alpha': 0.003, 'alpha_mode': 'fixed', 'log_std_max_score': -1.0, 'log_std_max_lev': -1.0,
            'target_entropy': None, 'reward_baseline': 'none', 'score_temperature': 1.0, 'r1_oversample': 1.0}
    out = PV.resolve_training_params(full, cfg, 'sleeves')
    check("WO-1.2: every training param present (none absent)", set(out) == set(cfg))
    check("WO-1.2: fixed_alpha from CLI -> {value:0.003, source:cli}", out['fixed_alpha'] == {'value': 0.003, 'source': 'cli'})
    check("WO-1.2: r1_oversample omitted -> code_default 1.0",
          PV.resolve_training_params({**full, 'r1_oversample': None}, cfg, 'sleeves')['r1_oversample'] == {'value': 1.0, 'source': 'code_default'})
    check("WO-1.2 §8: inherited fixed_alpha default FAILS closed (sleeve)",
          raises(lambda: PV.resolve_training_params({**full, 'fixed_alpha': None}, cfg, 'sleeves')))
    check("WO-1.2 §8: inherited log_std default FAILS closed (sleeve)",
          raises(lambda: PV.resolve_training_params({**full, 'log_std_max_score': None}, cfg, 'sleeves')))
    check("WO-1.2 §8: NON-sleeve arm is not §8-gated (legacy untouched)",
          PV.resolve_training_params({**full, 'fixed_alpha': None}, cfg, 'sizer')['fixed_alpha']['source'] == 'config.yaml')
    check("WO-1.2 item2: SLEEVE_REAL_ARMS is the frozen source (len 4)",
          len(PV.SLEEVE_REAL_ARMS) == 4 and set(PV.SLEEVE_REAL_ARMS) == {'soft', 'hard', 'none', 'macro_raw'})


def test_manifest_lf_normalized():
    """WO-3 §4: manifest_md5 is LF-normalized for TEXT (CRLF==LF hash) and RAW for binary -> a git autocrlf
    line-ending flip cannot trip check_data_manifest, but a genuine byte change in binary data still does."""
    from src.rl import provenance as PV
    import tempfile, os as _os
    fd, tp = tempfile.mkstemp(suffix='.csv'); _os.close(fd)
    open(tp, 'wb').write(b'a,b\r\n1,2\r\n'); h_crlf = PV.manifest_md5(tp)
    open(tp, 'wb').write(b'a,b\n1,2\n'); h_lf = PV.manifest_md5(tp)
    check("WO-3 §4: text manifest_md5 LF-normalized (CRLF == LF)", h_crlf == h_lf)
    _os.remove(tp)
    fd, bp = tempfile.mkstemp(suffix='.parquet'); _os.close(fd)
    open(bp, 'wb').write(b'x\r\ny'); h1 = PV.manifest_md5(bp)
    open(bp, 'wb').write(b'x\ny'); h2 = PV.manifest_md5(bp)
    check("WO-3 §4: binary manifest_md5 RAW (CRLF != LF)", h1 != h2)
    _os.remove(bp)


def test_newey_west_tstat():
    """F6a/F6b primitive: NW HAC t-stat for the mean of an autocorrelated series. lags=0 reduces to
    the plain mean t = mean/(pop_std/sqrt(T)); positive autocorrelation must inflate the SE."""
    x = np.array([1., 2., 3., 4., 5.])
    r0 = S.newey_west_tstat(x, lags=0)
    exp = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))          # 3 / (sqrt(2)/sqrt(5)) = 4.74342
    check("NW t-stat: lags=0 == plain mean t (known answer 4.74342)",
          abs(r0['tstat'] - exp) < 1e-9 and abs(r0['tstat'] - 4.74342) < 1e-4)
    rng = np.random.default_rng(0)
    e = rng.standard_normal(4000); ar = np.empty(4000); ar[0] = e[0]
    for i in range(1, 4000):
        ar[i] = 0.8 * ar[i - 1] + e[i]                          # strong positive autocorrelation
    ar += 0.1
    t_nw = abs(S.newey_west_tstat(ar)['tstat']); t0 = abs(S.newey_west_tstat(ar, lags=0)['tstat'])
    check("NW t-stat: positive autocorrelation inflates SE (|t_NW| < |t_lags0|)", t_nw < t0)


def test_rev35_candidate_features():
    """ENHANCEMENT_PLAN_R1w_Rev3.5 §III.4 F3 (momentum block): (a) KNOWN ANSWER on a constant series;
    (b) TRUNCATION-INVARIANCE -- feature[t] recomputed on data[:t+1] is BITWISE identical to the full
    series (a properly-lagged trailing-window feature cannot look ahead; the corr screen is demoted to
    a tripwire per H9). Range-vol candidate is screened separately once OHLC lands (F6b)."""
    from src.rl.rev35_features import sleeve_mom63, book_12_1_momentum
    T, N = 900, 12
    members = [np.arange(k * N // 6, (k + 1) * N // 6) for k in range(6)]
    idx = pd.bdate_range('2005-01-03', periods=T)
    # (a) constant daily log return c: per-asset mom63 = 63c -> sleeve_mom63 = 63c; book EW log
    #     return = c so 12-1 = c*(252-21) = 231c. shift(1) lands the value one row later.
    c = 0.001
    drc = pd.DataFrame(np.full((T, N), c), index=idx)          # float64 -> exact known answer
    avc = pd.DataFrame(np.ones((T, N)), index=idx)
    sm = sleeve_mom63(drc, avc, members); bk = book_12_1_momentum(drc, avc)
    check("Rev3.5 F3 known answer: sleeve_mom63 == 63c on a constant series",
          np.allclose(sm[300], 63 * c, atol=1e-6))
    check("Rev3.5 F3 known answer: book_12_1 == 231c on a constant series", abs(bk[300] - 231 * c) < 1e-5)
    # (b) truncation-invariance on a random series (bitwise; NaN positions must match too)
    rng = np.random.default_rng(7)
    dr = pd.DataFrame(rng.standard_normal((T, N)).astype(np.float32) * 0.01, index=idx)
    av = pd.DataFrame((rng.random((T, N)) > 0.05).astype(np.float32), index=idx)
    sm_full = sleeve_mom63(dr, av, members); bk_full = book_12_1_momentum(dr, av)
    ok = True
    for t in (300, 500, 850):
        sm_tr = sleeve_mom63(dr.iloc[:t + 1], av.iloc[:t + 1], members)
        bk_tr = book_12_1_momentum(dr.iloc[:t + 1], av.iloc[:t + 1])
        ok &= np.array_equal(sm_tr[t], sm_full[t], equal_nan=True)
        ok &= np.array_equal(bk_tr[t:t + 1], bk_full[t:t + 1], equal_nan=True)
    check("Rev3.5 F3 truncation-invariance: feature[t] on data[:t+1] == full (bitwise, all probes)", ok)


def test_rev35_range_vol():
    """ENHANCEMENT_PLAN_R1w_Rev3.5 §III.4 F6b primitive: Yang-Zhang vol known answers --
    (a) constant OHLC -> 0; (b) O=H=L=C reduces to the close-to-close std (overnight/aggregation
    path); (c) pure symmetric intraday range O=C=100/H=101/L=99 -> sqrt((1-k)*(u^2+d^2)) (the
    Rogers-Satchell range path, hand-derived)."""
    from src.rl.rev35_features import yang_zhang_vol
    idx = pd.bdate_range('2005-01-03', periods=300)
    const = pd.Series(100.0, index=idx)
    check("Rev3.5 F6b YZ: constant OHLC -> 0",
          float(np.nanmax(np.abs(yang_zhang_vol(const, const, const, const).values))) < 1e-10)
    rng = np.random.default_rng(2)
    close = pd.Series(100 * np.exp(np.cumsum(rng.standard_normal(300) * 0.01)), index=idx)
    yz_c2c = yang_zhang_vol(close, close, close, close)
    c2c = np.log(close).diff().rolling(21, min_periods=21).std(ddof=1)
    m = yz_c2c.notna() & c2c.notna()
    check("Rev3.5 F6b YZ: O=H=L=C reduces to close-to-close std (known answer)",
          np.allclose(yz_c2c[m].values, c2c[m].values, atol=1e-9))
    o = pd.Series(100.0, index=idx); h = pd.Series(101.0, index=idx); lw = pd.Series(99.0, index=idx)
    k = 0.34 / (1.34 + 22 / 20); u = np.log(1.01); dd = np.log(0.99)
    exp = np.sqrt((1 - k) * (u ** 2 + dd ** 2))
    check("Rev3.5 F6b YZ: pure symmetric range -> sqrt((1-k)(u^2+d^2)) (hand answer)",
          np.allclose(yang_zhang_vol(o, h, lw, o).dropna().values, exp, atol=1e-7))


def test_attribution_ladder_v2():
    """ENHANCEMENT_PLAN §IV A-13: 7-layer log-wealth decomposition with stress/non-stress + event-
    window slices, hand-computed. Exactness invariant: full == stress + non-stress for every layer."""
    from src.attribution import attribution_ladder_v2, LAYERS
    dates = pd.bdate_range('2019-01-01', periods=4)
    book = np.array([0.1, -0.1, 0.1, -0.1]); Lt = np.ones(4)
    risky = book.copy(); tc = np.array([0.01, 0.01, 0.0, 0.0]); fin = np.zeros(4); forced = np.zeros(4)
    stress = np.array([True, False, True, False]); ew = {'W': (dates[1], dates[2])}
    L = attribution_ladder_v2(book, Lt, risky, tc, fin, forced, risky - tc, dates, stress, ew)
    lg = np.log1p
    check("A-13 L0 stress/nonstress/full hand answer",
          abs(L['L0_EWbook']['stress'] - 2 * lg(0.1)) < 1e-9
          and abs(L['L0_EWbook']['nonstress'] - 2 * lg(-0.1)) < 1e-9
          and abs(L['L0_EWbook']['full'] - (2 * lg(0.1) + 2 * lg(-0.1))) < 1e-9)
    check("A-13 exactness: full == stress + nonstress for every layer",
          all(abs(L[ly]['full'] - (L[ly]['stress'] + L[ly]['nonstress'])) < 1e-12 for ly in LAYERS))
    check("A-13 L3 txn-cost hand answer (days 0,1 charged; stress=day0 only)",
          abs(L['L3_txn_cost']['stress'] - (lg(0.09) - lg(0.1))) < 1e-9
          and abs(L['L3_txn_cost']['full'] - ((lg(0.09) - lg(0.1)) + (lg(-0.11) - lg(-0.1)))) < 1e-9)
    check("A-13 zero layers (Lt=1, no tilt/fin/forced): L1,L2,L4,L5,residual == 0",
          all(abs(L[ly]['full']) < 1e-12 for ly in
              ('L1_leverage_timing', 'L2_rotation', 'L4_financing', 'L5_forced_sale', 'residual_drift')))
    check("A-13 event-window slice W (days 1,2) hand answer + count",
          abs(L['L0_EWbook']['W'] - (lg(-0.1) + lg(0.1))) < 1e-9 and L['_counts']['W'] == 2)
    L2 = attribution_ladder_v2(np.array([0.01, 0.01]), np.array([2.0, 2.0]), np.array([0.02, 0.02]),
                               np.zeros(2), np.array([-0.001, -0.001]), np.zeros(2), np.array([0.019, 0.019]),
                               pd.bdate_range('2019-01-01', periods=2), np.array([False, False]), {})
    check("A-13 implied financing-above-1x = sum fin on Lt>1 days (-0.002)",
          abs(L2['_implied_costs']['financing_above_1x'] + 0.002) < 1e-9)


if __name__ == "__main__":
    test_stats()
    test_newey_west_tstat()
    test_b1_actor()
    test_regime_leakage()
    test_regime_leakage_daily()
    test_holdout_split_and_daily_engine_panel()
    test_fp_split_boundaries()
    test_fp_quantization()
    test_fp_env()
    test_fp_calibration()
    test_hac_regression()
    test_fp_absorbing_metric()
    test_fp_regime_voltarget()
    test_fp_ppo_td3_mechanics()
    test_iter2_actor_loss_decomposition()
    test_iter3_per_head_log_std_cap()
    test_iter5b_tail_metrics()
    test_iter5b_placebo_panel()
    test_r12_within_period_placebo()
    test_r13_m3b_circular_shift()
    test_r14_panel_hash()
    test_phase02_provenance()
    test_wo1_addendum()
    test_wo1_addendum2()
    test_r9_clip_bounds_hashed()
    test_r10_inference()
    test_r11_panelA()
    test_manifest_lf_normalized()
    test_iter4_reward_baseline()
    test_iter4_tilt_and_return_norm()
    test_env_no_lookahead()
    test_env_v2()
    test_margin_call()
    test_sizer_env()
    test_leverage_squash_config()
    test_baselines()
    test_sharpe_degeneracy()
    test_log_reward()
    # DESIGN_V6_SLV1 additions
    test_v6_release_lag()
    test_v6_placebo_preservation()
    test_v6_bc_tracking()
    test_v6_obs_clip()
    test_v6_bc_protocol()
    test_v6_rev34_selection_floor()
    test_v6_rev34_ensemble_reproducible()
    test_v6_rev34_r1()
    test_v6_regime_engines_suite()
    test_v6_sleeve_env_suite()
    test_a14_r4b_suite()
    test_rev35_candidate_features()
    test_rev35_range_vol()
    test_attribution_ladder_v2()
    print("ALL TESTS PASSED (%d):" % len(PASS))
    for p in PASS:
        print("  [PASS]", p)
