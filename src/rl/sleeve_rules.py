"""DESIGN_V6_SLV1 §8 -- closed-form rules through SleevePortfolioEnv (identical costs/financing/
freeze/margin mechanics as the RL agents). Each rule sets the WEEKLY (sleeve weights, leverage) at
the decision day: sleeve weights = availability-EW (w_k = N_{k,t}/N_t, so the book = L x EW-112),
leverage = the rule's L_t. Rules are the non-RL anchors (Q1 information value) and the BC targets
(§7.2). Driven by the SLV-1 engine's frozen per-state moments (outputs/slv1_state_moments.json) and
the lagged SLV-1 forecast in the panel.

Pure leverage functions reused from src.baselines (kelly_leverage, vol_target_leverage,
soft_regime_kelly_leverage, regime_voltarget_hard/soft) -- same known-answer unit tests apply."""
import json
import numpy as np
from ..config import *
from ..baselines import (kelly_leverage, vol_target_leverage, soft_regime_kelly_leverage,
                         regime_voltarget_hard, regime_voltarget_soft)
from .sleeve_env import SleevePortfolioEnv, NUM_SLEEVES


def build_r1_stress_set(hard_labels, stress_state, window):
    """Rev 3.4 R1 stress set S (per-day boolean over the panel grid): a day is in S if its
    CONTEMPORANEOUS hard label == stress_state, OR it is within [entry, entry+window] of a stress
    ENTRY (a non-stress -> stress transition). Merged (boolean union). Torch-free; known-answer tested."""
    h = np.asarray(hard_labels).astype(int)
    S = (h == stress_state)
    is_entry = (h == stress_state) & np.r_[True, h[:-1] != stress_state]   # non-stress -> stress (t=0 counts if stress)
    for e in np.where(is_entry)[0]:
        S[e: e + int(window) + 1] = True
    return S


def ew_sleeve_weights(panel, day, members):
    """Availability-EW sleeve weights w_k = N_{k,t}/N_t (so per-name = 1/N_t = EW-112 book)."""
    av = panel['availability'][day]
    Ns = np.array([(av[m] > 0).sum() for m in members], float)
    tot = Ns.sum()
    return (Ns / tot) if tot > 0 else np.full(NUM_SLEEVES, 1.0 / NUM_SLEEVES)


def _train_book(panel):
    ti = panel['train_idx']; ti = ti[ti >= panel['valid_start_idx']]
    return np.asarray(panel['book_ret'], float)[ti]


def sleeve_calibration(panel, moments_path=None):
    """Train-only rule constants from the SLV-1 engine's per-state moments + train book."""
    moments_path = moments_path or panel.get('state_moments_path', 'outputs/slv1_state_moments.json')
    br = _train_book(panel)
    L_fixed = kelly_leverage(br.mean(), br.var())
    sigma_star = float(np.log1p(br).std(ddof=1))
    M = json.load(open(moments_path))['per_state']
    kelly_moments = {int(s): (M[str(s)]['mu_daily'], M[str(s)]['var_daily']) for s in range(REGIME_K)}
    kelly_table = {s: kelly_leverage(mu, var) for s, (mu, var) in kelly_moments.items()}
    vol_table = {int(s): M[str(s)]['sigma_s'] for s in range(REGIME_K)}
    return dict(L_fixed=float(L_fixed), sigma_star=sigma_star, kelly_moments=kelly_moments,
                kelly_table=kelly_table, vol_table=vol_table)


def matched_leverage_fn(variant, calib):
    """The arm's matched-rule leverage function (§7.2): soft->SoftRegimeVolTarget,
    hard->HardRegimeVolTarget, none/macro_raw->VolTarget. Torch-free (shared by BC + obs-clip bounds)."""
    ss, vt = calib['sigma_star'], calib['vol_table']
    # Rev 3.4 (D2): BC anchors cap at SLEEVE_LEVERAGE_MAX (=2) so the target matches the SleeveActor's
    # [0,2] squash. soft/hard (regime-VolTarget) are unchanged vs cap 3 (max L 1.97/1.98<2); the none/
    # macro_raw anchor (plain VolTarget) now caps at 2 on calm days (Item-4 edge case, ~1184 valid days).
    if variant == 'soft':
        return lambda p, i: regime_voltarget_soft(p['slv1_soft_fc'][i], vt, ss, hi=SLEEVE_LEVERAGE_MAX)
    if variant == 'hard':
        return lambda p, i: regime_voltarget_hard(int(p['slv1_hard_fc'][i]), vt, ss, hi=SLEEVE_LEVERAGE_MAX)
    return lambda p, i: vol_target_leverage(float(p['book_vol21'][i]), ss, hi=SLEEVE_LEVERAGE_MAX)


def run_sleeve_rule(panel, leverage_fn, period='val', regime_variant='none', decision_freq='weekly',
                    episode_length_weeks=52):
    """Step SleevePortfolioEnv with EW sleeve weights + L=leverage_fn(panel, decision_day), at the
    given cadence. Returns a DAILY return path + daily dates + a per-DAY leverage path (for the
    event studies), so metrics (ann=252) and contrasts align day-by-day. For 'val'/'test'/'holdout' the
    env runs the FULL period regardless of episode_length_weeks; on 'train' pass a large value (e.g.
    10**9, as the Panel A benchmarks do) to span the full train period rather than a random 52wk episode."""
    env = SleevePortfolioEnv(panel, period, regime_variant, seed=0, decision_freq=decision_freq,
                             episode_length_weeks=episode_length_weeks)
    env.reset()
    daily_ret, daily_dt, day_lev, step_lev = [], [], [], []
    ruined = False; n_freezes = 0; done = False
    while not done:
        day0 = env.weeks[env.week_ptr][0]
        L = float(leverage_fn(panel, day0))
        w = ew_sleeve_weights(panel, day0, env.members)
        _, _, done, info = env.step(np.concatenate([w, [L]]).astype(np.float32))
        daily_ret.append(info['daily_returns']); daily_dt.extend(info['daily_dates'])
        step_lev.append(info['leverage'])
        day_lev.extend([info['leverage']] * len(info['daily_returns']))   # per-day (week-mean broadcast)
        ruined = info['ruined']; n_freezes = info['n_freezes']
    dr = np.concatenate(daily_ret) if daily_ret else np.array([])
    return dict(returns=dr, dates=daily_dt, leverage=np.array(step_lev),
                day_leverage=np.array(day_lev), ruined=bool(ruined), n_freezes=int(n_freezes))


def _baseline_bt_rule(panel, i):
    """b_t = clip(clip(sigma*/book_vol21_i, 0, 1), 0.05, 0.95) -- the frozen R4-B baseline (same as the
    env's SleevePortfolioEnv._baseline_bt), computed from RAW (lagged) book_vol21 + SIGMA_STAR_SLEEVE."""
    s = float(panel['book_vol21'][i])
    vt = min(SIGMA_STAR_SLEEVE / s, 1.0) if s > 1e-12 else 1.0
    return float(np.clip(max(vt, 0.0), 0.05, 0.95))


def panelA_ew_sleeve_L1(panel, period='val', decision_freq='weekly'):
    """R8 §3.3 / R11 §5 Panel A object 1: the fully-invested (L=1), equal-weight-over-six-sleeves book,
    run THROUGH SleevePortfolioEnv (identical universe, cadence, transaction costs, availability masks,
    cash-rf, lags). Family B's confirmatory comparator. Returns the daily-return dict of run_sleeve_rule."""
    return run_sleeve_rule(panel, lambda p, i: 1.0, period, decision_freq=decision_freq, episode_length_weeks=10 ** 9)


def panelA_baseline_alone(panel, period='val', decision_freq='weekly'):
    """R8 §3.3 / R11 §5 Panel A object 2: the u==0 policy -- L = b_t (the frozen VolTarget baseline),
    equal-weight sleeves, through the SAME env. Reported at key-secondary ('did the agent add anything
    over the frozen vol-target rule')."""
    return run_sleeve_rule(panel, _baseline_bt_rule, period, decision_freq=decision_freq, episode_length_weeks=10 ** 9)


def smoothed_hard_probs(panel, span=5):
    """5-day causal EMA of the (lagged) hard one-hot labels -> a soft-like prob path. Isolates
    temporal SMOOTHING from genuine probability content (§8 smoothed-hard control)."""
    import pandas as pd
    h = np.asarray(panel['slv1_hard_t1'], int)
    onehot = np.eye(REGIME_K)[np.clip(h, 0, REGIME_K - 1)]
    ema = pd.DataFrame(onehot).ewm(span=span, adjust=False).mean().values
    return ema / ema.sum(1, keepdims=True)


def sleeve_rules_extended(panel, period='val', decision_freq='weekly'):
    """Full §8 rule set: 6 core + leverage-matched Soft/HardRegimeVolTarget (train-mean matched, so
    soft-hard reflects TIMING not level) + 5d-EMA smoothed-hard control. Returns (paths, calibration)."""
    c = sleeve_calibration(panel)
    ss, mom, kt, vt = c['sigma_star'], c['kelly_moments'], c['kelly_table'], c['vol_table']
    L_fixed = c['L_fixed']
    smooth = smoothed_hard_probs(panel)

    def soft_vt(p, i): return regime_voltarget_soft(p['slv1_soft_fc'][i], vt, ss)
    def hard_vt(p, i): return regime_voltarget_hard(int(p['slv1_hard_fc'][i]), vt, ss)

    # train-mean leverage of soft/hard VolTarget -> common target for leverage-matching (leakage-safe)
    ti = panel['train_idx']; ti = ti[ti >= panel['valid_start_idx']]
    soft_tr = np.array([soft_vt(panel, i) for i in ti]); hard_tr = np.array([hard_vt(panel, i) for i in ti])
    target = 0.5 * (soft_tr.mean() + hard_tr.mean())
    sc_soft = target / max(soft_tr.mean(), 1e-9); sc_hard = target / max(hard_tr.mean(), 1e-9)

    rules = {
        'FixedKelly': lambda p, i: L_fixed,
        'VolTarget': lambda p, i: vol_target_leverage(float(p['book_vol21'][i]), ss, hi=SLEEVE_LEVERAGE_MAX),
        'HardRegimeKelly': lambda p, i: kt[int(p['slv1_hard_fc'][i])],
        'SoftRegimeKelly': lambda p, i: soft_regime_kelly_leverage(p['slv1_soft_fc'][i], mom),
        'HardRegimeVolTarget': hard_vt,
        'SoftRegimeVolTarget': soft_vt,
        'SoftRegimeVolTarget_LM': lambda p, i: float(np.clip(sc_soft * soft_vt(p, i), LEVERAGE_MIN, SLEEVE_LEVERAGE_MAX)),
        'HardRegimeVolTarget_LM': lambda p, i: float(np.clip(sc_hard * hard_vt(p, i), LEVERAGE_MIN, SLEEVE_LEVERAGE_MAX)),
        'SmoothedHardVolTarget': lambda p, i: regime_voltarget_soft(smooth[i], vt, ss),
    }
    paths = {name: run_sleeve_rule(panel, fn, period, decision_freq=decision_freq)
             for name, fn in rules.items()}
    c['leverage_match_target'] = float(target)
    return paths, c


def sleeve_baseline_paths(panel, period='val'):
    """The §8 rule set through SleevePortfolioEnv. Returns (paths, calibration)."""
    c = sleeve_calibration(panel)
    L_fixed, ss, mom, kt, vt = (c['L_fixed'], c['sigma_star'], c['kelly_moments'],
                                c['kelly_table'], c['vol_table'])
    rules = {
        'FixedKelly': lambda p, i: L_fixed,
        'VolTarget': lambda p, i: vol_target_leverage(float(p['book_vol21'][i]), ss, hi=SLEEVE_LEVERAGE_MAX),
        'HardRegimeKelly': lambda p, i: kt[int(p['slv1_hard_fc'][i])],
        'SoftRegimeKelly': lambda p, i: soft_regime_kelly_leverage(p['slv1_soft_fc'][i], mom),
        'HardRegimeVolTarget': lambda p, i: regime_voltarget_hard(int(p['slv1_hard_fc'][i]), vt, ss),
        'SoftRegimeVolTarget': lambda p, i: regime_voltarget_soft(p['slv1_soft_fc'][i], vt, ss),
    }
    paths = {name: run_sleeve_rule(panel, fn, period) for name, fn in rules.items()}
    return paths, c
