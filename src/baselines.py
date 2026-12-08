"""v4 rule baselines (DESIGN_v4.md item 8) -- the non-RL anchors the sizer agents must beat.

All rules are calibrated on TRAIN ONLY and act on CAUSAL inputs (panel features are already
lagged; the regime signal is the same lagged HMM forecast the agents see). Each rule is
executed THROUGH SizerPortfolioEnv, so P&L mechanics (financing, transaction costs,
maintenance margin call, cumulative ruin) are IDENTICAL to the RL agents' -- any performance
difference is the leverage path itself, nothing else.

Rules (pre-registered):
  FixedKelly       L constant = KELLY_FRACTION * train full-Kelly on the EW book (MacLean-Thorp-Ziemba)
  VolTarget        L_t = clip(sigma* / sigma_hat_{t-1}, LEVERAGE_MIN, LEVERAGE_MAX)   (Moreira-Muir
                   2017; Harvey et al. 2018); sigma_hat = book_vol21 (lagged 1 day in the panel),
                   sigma* = TRAIN book daily log-return vol
  HardRegimeKelly  L_t = clip(KELLY_FRACTION * (mu_shat - rf) / sigma_shat^2, 0, 3), shat = argmax
                   of the lagged forecast state (Nystrup-style hard-label lookup;
                   Kritzman-Page-Turkington 2012); per-state (mu_s, sigma_s) from TRAIN days.
  SoftRegimeKelly  L_t = clip(KELLY_FRACTION * sum_s p_s(t) * (mu_s - rf) / sigma_s^2, 0, 3):
                   probability-weighted sum of the UNCLIPPED per-state Kelly terms (not a weighted
                   average of the already-clipped HardRegimeKelly table -- clipping applies once, to
                   the sum), using p_s(t) = the same lagged soft forecast the RL soft agent observes.
                   Same TRAIN per-state moments as HardRegimeKelly.
"""
import numpy as np
from .config import *
from .rl.env import SizerPortfolioEnv


# ---------- pure rule functions (known-answer unit tests in scripts/run_tests.py) ----------

def kelly_leverage(mu_daily, var_daily, rf_daily=RF_DAILY, fraction=KELLY_FRACTION,
                   lo=LEVERAGE_MIN, hi=LEVERAGE_MAX):
    """Fractional-Kelly leverage fraction*(mu-rf)/sigma^2, clipped to the leverage range.
    (The daily ratio equals the annualized ratio: both numerator and denominator scale by 252.)"""
    if var_daily <= 0:
        return float(lo)
    return float(np.clip(fraction * (mu_daily - rf_daily) / var_daily, lo, hi))


def vol_target_leverage(sigma_hat, sigma_star, lo=LEVERAGE_MIN, hi=LEVERAGE_MAX):
    """Vol targeting L = sigma*/sigma_hat, clipped. sigma_hat<=0 (feature burn-in rows) -> stay out."""
    if sigma_hat <= 0:
        return float(lo)
    return float(np.clip(sigma_star / sigma_hat, lo, hi))


# ---------- TRAIN-only calibration ----------

def _train_book(panel):
    ti = panel['train_idx']
    ti = ti[ti >= panel['valid_start_idx']]
    return ti, np.asarray(panel['book_ret'], float)[ti]


def calibrate_fixed_kelly(panel):
    """Constant L = KELLY_FRACTION * train full-Kelly on the EW book (~1.86 at fraction 0.5)."""
    _, br = _train_book(panel)
    return kelly_leverage(br.mean(), br.var())


def calibrate_sigma_star(panel):
    """sigma* = std of TRAIN book daily log returns (same units as the panel's book_vol21;
    ddof=1 to match pandas' rolling std convention used for book_vol21)."""
    _, br = _train_book(panel)
    return float(np.log1p(br).std(ddof=1))


def calibrate_regime_kelly_moments(panel, min_obs=30):
    """Per-state (mu_daily, var_daily) from TRAIN state-conditional book moments -- the shared
    calibration for BOTH HardRegimeKelly and SoftRegimeKelly.

    States for ESTIMATION are the contemporaneous filtered hard labels restricted to TRAIN days
    (parameter estimation inside the train window -- frozen before val/test, standard in the
    regime-allocation literature). States with < min_obs train days fall back to the pooled
    moments. Returns {state: (mu_daily, var_daily)}."""
    ti, br = _train_book(panel)
    states = np.asarray(panel['contemporaneous_hard_regime'])[ti]
    pooled_mu, pooled_var = float(br.mean()), float(br.var())
    moments = {}
    for s in range(REGIME_K):
        m = states == s
        moments[s] = (float(br[m].mean()), float(br[m].var())) if m.sum() >= min_obs \
            else (pooled_mu, pooled_var)
    return moments


def calibrate_regime_kelly_table(panel, min_obs=30):
    """Per-state CLIPPED fractional-Kelly leverage lookup (HardRegimeKelly's table): the same
    moments as calibrate_regime_kelly_moments, each individually passed through kelly_leverage
    (clip applied per state, since Hard looks up ONE state's already-clipped value)."""
    moments = calibrate_regime_kelly_moments(panel, min_obs)
    return {s: kelly_leverage(mu, var) for s, (mu, var) in moments.items()}


def soft_regime_kelly_leverage(probs, moments, rf_daily=RF_DAILY, fraction=KELLY_FRACTION,
                               lo=LEVERAGE_MIN, hi=LEVERAGE_MAX):
    """SoftRegimeKelly: clip(fraction * sum_s p_s*(mu_s-rf)/var_s, lo, hi). Unclipped per-state
    Kelly terms weighted by probability, summed, THEN clipped once -- distinct from averaging the
    already-clipped per-state table values."""
    raw = 0.0
    for s, (mu, var) in moments.items():
        if var > 0:
            raw += float(probs[s]) * fraction * (mu - rf_daily) / var
    return float(np.clip(raw, lo, hi))


# ---------- rule execution through the SIZER env (identical P&L mechanics) ----------

def run_leverage_rule(panel, leverage_fn, period='test'):
    """Steps SizerPortfolioEnv with L_t = leverage_fn(panel, day_index).
    Returns dict(returns, leverage, dates, ruined) over the deterministic full period."""
    env = SizerPortfolioEnv(panel, period, 'none', seed=0)
    env.reset()
    rets, levs, dates = [], [], []
    ruined = False
    done = False
    while not done:
        L = leverage_fn(panel, env.cur_idx)
        _, _, done, info = env.step(np.array([L], dtype=np.float32))
        rets.append(info['portfolio_return'])
        levs.append(info['leverage'])
        dates.append(info['date'])
        ruined = info['ruined']
    return dict(returns=np.array(rets), leverage=np.array(levs), dates=dates, ruined=bool(ruined))


def calibrate_regime_vol_table(panel, min_obs=30):
    """FP-1 RegimeVolTarget calibration: per-state TRAIN book daily log-return vol (ddof=1,
    matching book_vol21's convention). States < min_obs fall back to the pooled vol."""
    ti, br = _train_book(panel)
    lb = np.log1p(br)
    states = np.asarray(panel['contemporaneous_hard_regime'])[ti]
    pooled = float(lb.std(ddof=1))
    table = {}
    for s in range(REGIME_K):
        m = states == s
        table[s] = float(lb[m].std(ddof=1)) if m.sum() >= min_obs else pooled
    return table


def regime_voltarget_hard(state, vol_table, sigma_star, lo=LEVERAGE_MIN, hi=LEVERAGE_MAX):
    """HardRegimeVolTarget: vol targeting with the REGIME's train-estimated vol as the vol
    forecast, driven by the lagged forecast state: L = clip(sigma*/sigma_s_hat)."""
    return vol_target_leverage(vol_table[int(state)], sigma_star, lo, hi)


def regime_voltarget_soft(probs, vol_table, sigma_star, lo=LEVERAGE_MIN, hi=LEVERAGE_MAX):
    """SoftRegimeVolTarget: probability-weighted vol forecast in VARIANCE space,
    sigma_hat = sqrt(sum_s p_s * sigma_s^2), then L = clip(sigma*/sigma_hat)."""
    var = sum(float(probs[s]) * vol_table[s] ** 2 for s in range(len(vol_table)))
    return vol_target_leverage(float(np.sqrt(var)), sigma_star, lo, hi)


def run_leverage_rule_fp(panel, leverage_fn, period='test'):
    """FP-1: rule execution through FullPortfolioEnv (uniform scores -> availability-masked EW
    direction; env-side quantization, freeze rule and margin call all apply -- identical
    mechanics to the FP agents). Returns dict(returns, leverage, dates, ruined, n_freezes)."""
    from .rl.fp import FullPortfolioEnv
    env = FullPortfolioEnv(panel, period, 'none', seed=0)
    env.reset()
    rets, levs, dates = [], [], []
    ruined = False
    n_freezes = 0
    done = False
    ones = np.ones(NUM_ASSETS, dtype=np.float32)
    while not done:
        L = leverage_fn(panel, env.cur_idx)
        action = np.concatenate([ones, np.array([L], dtype=np.float32)])
        _, _, done, info = env.step(action)
        rets.append(info['portfolio_return'])
        levs.append(info['leverage'])
        dates.append(info['date'])
        ruined = info['ruined']
        n_freezes = info.get('n_freezes', 0)
    return dict(returns=np.array(rets), leverage=np.array(levs), dates=dates,
                ruined=bool(ruined), n_freezes=int(n_freezes))


def fp_baseline_paths(panel, period='test'):
    """FP-1 rule set (DESIGN_FP1.md §7): FixedKelly, VolTarget, Hard/SoftRegimeKelly,
    Hard/SoftRegimeVolTarget -- all train-calibrated, causal inputs, executed through
    FullPortfolioEnv. Soft rules consume the CALIBRATED forecast (fp_soft_forecast) the FP
    soft agent sees; falls back to the raw forecast if FP blocks are absent."""
    L_fixed = calibrate_fixed_kelly(panel)
    sigma_star = calibrate_sigma_star(panel)
    moments = calibrate_regime_kelly_moments(panel)
    kelly_table = {s: kelly_leverage(mu, var) for s, (mu, var) in moments.items()}
    vol_table = calibrate_regime_vol_table(panel)
    soft_key = 'fp_soft_forecast' if 'fp_soft_forecast' in panel else 'soft_forecast'

    rules = {
        'FixedKelly': lambda p, i: L_fixed,
        'VolTarget': lambda p, i: vol_target_leverage(float(p['book_vol21'][i]), sigma_star),
        'HardRegimeKelly': lambda p, i: kelly_table[int(p['hard_forecast'][i])],
        'SoftRegimeKelly': lambda p, i: soft_regime_kelly_leverage(p[soft_key][i], moments),
        'HardRegimeVolTarget': lambda p, i: regime_voltarget_hard(p['hard_forecast'][i],
                                                                  vol_table, sigma_star),
        'SoftRegimeVolTarget': lambda p, i: regime_voltarget_soft(p[soft_key][i],
                                                                  vol_table, sigma_star),
    }
    paths = {name: run_leverage_rule_fp(panel, fn, period) for name, fn in rules.items()}
    calibration = dict(kelly_fraction=KELLY_FRACTION, fixed_kelly_L=float(L_fixed),
                       sigma_star=float(sigma_star),
                       regime_kelly_moments={int(k): {'mu_daily': mu, 'var_daily': var}
                                            for k, (mu, var) in moments.items()},
                       hard_regime_kelly_table={int(k): float(v) for k, v in kelly_table.items()},
                       regime_vol_table={int(k): float(v) for k, v in vol_table.items()},
                       soft_prob_source=soft_key)
    return paths, calibration


def baseline_paths(panel, period='test'):
    """Runs the pre-registered rule set. Returns (paths, calibration):
    paths = {name: dict(returns, leverage, dates, ruined)}; calibration = the train-fit constants."""
    L_fixed = calibrate_fixed_kelly(panel)
    sigma_star = calibrate_sigma_star(panel)
    moments = calibrate_regime_kelly_moments(panel)
    kelly_table = {s: kelly_leverage(mu, var) for s, (mu, var) in moments.items()}

    rules = {
        'FixedKelly': lambda p, i: L_fixed,
        'VolTarget': lambda p, i: vol_target_leverage(float(p['book_vol21'][i]), sigma_star),
        'HardRegimeKelly': lambda p, i: kelly_table[int(p['hard_forecast'][i])],
        'SoftRegimeKelly': lambda p, i: soft_regime_kelly_leverage(p['soft_forecast'][i], moments),
    }
    paths = {name: run_leverage_rule(panel, fn, period) for name, fn in rules.items()}
    calibration = dict(kelly_fraction=KELLY_FRACTION,
                       fixed_kelly_L=float(L_fixed),
                       sigma_star=float(sigma_star),
                       regime_kelly_moments={int(k): {'mu_daily': mu, 'var_daily': var}
                                            for k, (mu, var) in moments.items()},
                       hard_regime_kelly_table={int(k): float(v) for k, v in kelly_table.items()})
    return paths, calibration
