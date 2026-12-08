"""Extracted from Final_Project_Code.ipynb (REVISION_PLAN.md Phase 6). Do not edit by hand;
edit the notebook or re-run scripts. Behavior-identical to the verified pipeline."""
import numpy as np
from ..config import *


def project_weights(direction, availability, leverage, max_weight=MAX_SINGLE_WEIGHT):
    """
    Turn the actor's (direction, leverage) intent into final portfolio weights for the
    risky assets, enforcing ONLY availability here.

    B1 fix (revision Phase 3): the per-asset `max_weight` cap is NO LONGER applied as a
    hard post-hoc clip. The actor already applies availability masking + renormalization
    inside its differentiable transform, so the executed weights are a smooth function of
    the sampled action whose density enters the SAC update. The 0.5 cap is instead enforced
    as a REWARD PENALTY in PortfolioEnv.step (proportional to the cap_excess returned here),
    which keeps the action->weights map differentiable and removes the log-prob / executed-
    action mismatch.

    Returns:
        final_weights:   (NUM_ASSETS,), zero where unavailable
        actual_leverage: float == final_weights.sum()
        cap_excess:      float, sum of per-asset weight above max_weight (>= 0)
    """
    d = direction * availability
    s = d.sum()
    if s <= 1e-12:
        # nothing tradable today -> 100% cash
        return np.zeros_like(direction), 0.0, 0.0
    d = d / s
    final_weights = d * leverage
    cap_excess = float(np.maximum(final_weights - max_weight, 0.0).sum())
    return final_weights, float(final_weights.sum()), cap_excess


def one_hot(idx_array, k):
    out = np.zeros((len(idx_array), k), dtype=np.float32)
    out[np.arange(len(idx_array)), np.clip(idx_array, 0, k - 1)] = 1.0
    return out


def margin_call_threshold(leverage, maintenance=MAINTENANCE_MARGIN):
    """v4 leverage-consistent ONE-DAY margin call (DESIGN_v4.md item 6).

    With gross leverage L on the book and a one-day book return x, equity per unit initial
    equity is (1 + L*x) and the position is worth L*(1 + x). A FINRA-style maintenance
    requirement equity/position >= m fires when
        (1 + L*x) < m * L * (1 + x)   <=>   x < -(1 - m*L) / ((1 - m) * L).
    Known answers (m=0.25): L=2 -> -1/3 (matches v3's fixed 65%-loss calibration at 2x);
    L=3 -> -1/9. Inactive (returns -inf) for L <= 1: no borrowing, no margin call.
    """
    L = float(leverage)
    if L <= 1.0:
        return -np.inf
    return -(1.0 - maintenance * L) / ((1.0 - maintenance) * L)


class PortfolioEnv:
    """
    Daily-stepping portfolio environment, weekly regime signal as part of the state.
    Real implementation replacing the dummy-data placeholder -- see handoff doc Section 5.

    period: 'train' | 'val' | 'test' -- which date range this instance draws from
    regime_variant: 'soft' | 'hard' | 'none'
    panel: the dict returned by build_master_panel() (shared across env instances --
           built once, not reloaded per seed)
    """

    def __init__(self, panel, period, regime_variant, seed,
                 episode_length=EPISODE_LENGTH_TRAIN):
        assert period in ('train', 'val', 'test', 'holdout')  # holdout: 3.1/4.4 confirmatory-only window
        assert regime_variant in ('soft', 'hard', 'none')
        self.panel = panel
        self.period = period
        self.regime_variant = regime_variant
        self.rng = np.random.RandomState(seed)
        self.episode_length = episode_length
        self.num_assets = NUM_ASSETS

        self.period_idx = panel[f'{period}_idx']
        self.period_idx = self.period_idx[self.period_idx >= panel['valid_start_idx']]
        assert len(self.period_idx) > 10, (
            f"Period '{period}' has almost no valid trading days after the feature "
            f"burn-in -- check TRAIN/VAL/TEST date constants against your actual data range.")

        # action_dim: 112 direction logits + 1 leverage scalar
        self.action_dim = self.num_assets + 1
        regime_extra = 0 if regime_variant == 'none' else 3 * REGIME_K
        macro_dim = 5 if USE_MACRO else 0   # v2: block_F (macro) dropped from the obs by default
        self.obs_dim = (self.num_assets * 6) + 1 + 4 + 2 + 1 + macro_dim + 5 + regime_extra

        self.start_idx = None
        self.end_idx = None
        self.cur_idx = None
        self.prev_weights = np.zeros(self.num_assets, dtype=np.float32)
        self.episode_equity = 1.0  # compounded net return, for margin-call / ruin termination

    def _episode_bounds(self):
        if self.period == 'train':
            max_start_pos = len(self.period_idx) - self.episode_length - 1
            if max_start_pos <= 0:
                start_pos = 0
                length = len(self.period_idx) - 1
            else:
                start_pos = self.rng.randint(0, max_start_pos)
                length = self.episode_length
            start_idx = self.period_idx[start_pos]
            end_idx = self.period_idx[min(start_pos + length, len(self.period_idx) - 1)]
        else:
            # val/test: deterministic, start to end of the period
            start_idx = self.period_idx[0]
            end_idx = self.period_idx[-1]
        return start_idx, end_idx

    def reset(self):
        self.start_idx, self.end_idx = self._episode_bounds()
        self.cur_idx = self.start_idx
        self.prev_weights[:] = 0.0
        self.episode_equity = 1.0
        return self._get_observation()

    def _get_observation(self):
        p = self.panel
        i = self.cur_idx
        cash_weight = 1.0 - self.prev_weights.sum()

        block_A = np.concatenate([
            p['mom21'][i], p['mom63'][i], p['vol21'][i], p['vol63'][i],
            p['availability'][i], self.prev_weights,
        ]).astype(np.float32)  # 112*6 = 672

        feat = [block_A, np.array([cash_weight], dtype=np.float32),  # B: 1
                p['block_C'][i], p['block_D'][i], p['block_E'][i]]   # 4 + 2 + 1
        if USE_MACRO:
            feat.append(p['block_F'][i])                              # 5 (v2: dropped by default)
        feat.append(p['dow_onehot'][i])                              # 5

        if self.regime_variant == 'soft':
            feat.append(p['soft_forecast'][i])                       # K
            feat.append(p['soft_regime_t1'][i])                      # K
            feat.append(p['soft_regime_t2'][i])                      # K
        elif self.regime_variant == 'hard':
            feat.append(one_hot(np.array([p['hard_forecast'][i]]), REGIME_K)[0])
            feat.append(one_hot(np.array([p['hard_regime_t1'][i]]), REGIME_K)[0])
            feat.append(one_hot(np.array([p['hard_regime_t2'][i]]), REGIME_K)[0])
        # 'none' -> H, I omitted entirely

        return np.concatenate(feat).astype(np.float32)

    def step(self, action):
        """
        action: (113,) = [direction (112, nonneg, sums≈1), leverage (1, in [LEVERAGE_MIN, LEVERAGE_MAX])]
        Both already produced by the actor's deterministic post-processing (softmax /
        scaled-sigmoid) -- this method only enforces the HARD constraints (availability,
        0.5 cap) via project_weights, since those depend on env state (today's
        availability mask) the policy network doesn't own.
        """
        p = self.panel
        i = self.cur_idx
        direction = np.clip(action[:self.num_assets], 0.0, None)
        d_sum = direction.sum()
        direction = direction / d_sum if d_sum > 1e-12 else np.ones(self.num_assets) / self.num_assets
        leverage = float(np.clip(action[self.num_assets], LEVERAGE_MIN, LEVERAGE_MAX))

        final_weights, actual_leverage, cap_excess = project_weights(direction, p['availability'][i], leverage)

        # --- P&L: SIMPLE returns; cash earns rf, leverage borrows at rf + margin spread (v2) ---
        simple_ret = np.expm1(p['daily_returns'][i])
        risky_pnl = float(np.dot(final_weights, simple_ret))
        cash_pos = 1.0 - actual_leverage
        cash_return = cash_pos * RF_DAILY if cash_pos >= 0 else cash_pos * MARGIN_RATE_DAILY
        portfolio_return = risky_pnl + cash_return            # gross-of-cost return on capital

        turnover = float(np.abs(final_weights - self.prev_weights).sum())
        tc = TRANSACTION_COST_RATE * turnover
        net_return = portfolio_return - tc                    # realized capital return after costs

        # --- v3 reward: LOG-WEALTH / Kelly (growth-optimal, leverage-aware, bankruptcy-averse) ---
        # log(1+L*r) is concave in leverage -> a finite optimal leverage whose value FALLS as
        # volatility rises, so the agent is intrinsically pushed to de-lever in high-vol (stress)
        # regimes. Floor the argument so a >100% loss is heavily (but finitely) penalized.
        growth = float(np.log(max(1.0 + net_return, 1e-6)))
        cap_penalty = REWARD_SCALE * LAMBDA_CAP * cap_excess  # gentle position-limit penalty
        reward = REWARD_SCALE * growth - cap_penalty

        # --- margin-call / ruin termination: leverage is already in net_return ---
        self.episode_equity *= max(1.0 + net_return, 1e-6)
        ruined = self.episode_equity <= RUIN_LEVEL
        if ruined:
            reward += RUIN_PENALTY

        self.prev_weights = final_weights
        info = {
            'date': p['dates'][i],
            'portfolio_return': net_return,                   # net capital return (compounds equity)
            'leverage': actual_leverage,
            'gross_exposure': float(final_weights.sum()),
            'turnover': turnover,
            'weights': final_weights.copy(),
            'cap_excess': cap_excess,
            'r_tc': tc,
            'r_cap_penalty': cap_penalty,
            'log_growth': growth,
            'reward': reward,
            'episode_equity': self.episode_equity,
            'ruined': bool(ruined),
            'hard_regime': int(p['contemporaneous_hard_regime'][i]),  # POST-HOC reporting only
        }

        done = (self.cur_idx >= self.end_idx) or ruined
        if not done:
            self.cur_idx += 1
            obs = self._get_observation()
        else:
            obs = np.zeros(self.obs_dim, dtype=np.float32)  # terminal -- not used downstream
        return obs, reward, done, info


class SizerPortfolioEnv:
    """
    v4 PRIMARY arm (DESIGN_v4.md): daily-stepping LEVERAGE-SIZING environment.

    The risky book is FIXED: the availability-aware EW-112 portfolio (weights avail_i/N_t),
    whose return is by construction identical to the EW-112 benchmark series. The agent's ONLY
    action is gross leverage L_t in [LEVERAGE_MIN, LEVERAGE_MAX] applied to that book, so
    soft/hard/none (which differ ONLY in the regime blocks of the observation) are compared on
    the exact decision the thesis is about: regime-informed leverage sizing.

    P&L, financing, transaction costs, log-wealth reward and episode mechanics mirror
    PortfolioEnv exactly. Ruin adds the leverage-consistent one-day maintenance margin call
    (margin_call_threshold) on top of the cumulative equity stop.
    """

    def __init__(self, panel, period, regime_variant, seed,
                 episode_length=EPISODE_LENGTH_TRAIN):
        assert period in ('train', 'val', 'test', 'holdout')  # holdout: 3.1/4.4 confirmatory-only window
        assert regime_variant in ('soft', 'hard', 'none')
        assert 'book_ret' in panel, (
            "panel has no 'book_ret' -- rebuild it with the v4 build_master_panel (book series added)")
        self.panel = panel
        self.period = period
        self.regime_variant = regime_variant
        self.rng = np.random.RandomState(seed)
        self.episode_length = episode_length
        self.num_assets = NUM_ASSETS

        self.period_idx = panel[f'{period}_idx']
        self.period_idx = self.period_idx[self.period_idx >= panel['valid_start_idx']]
        assert len(self.period_idx) > 10, (
            f"Period '{period}' has almost no valid trading days after the feature burn-in.")

        # action: 1 leverage scalar. obs: book(4) + C(4) + D(2) + E(1) + prev_L(1) + dow(5) = 17
        # (+ 3*K regime dims for soft/hard). Macro excluded (dormant in the panel, never observed).
        self.action_dim = 1
        regime_extra = 0 if regime_variant == 'none' else 3 * REGIME_K
        self.obs_dim = 4 + 4 + 2 + 1 + 1 + 5 + regime_extra

        self.start_idx = None
        self.end_idx = None
        self.cur_idx = None
        self.prev_weights = np.zeros(self.num_assets, dtype=np.float32)
        self.prev_leverage = 0.0
        self.episode_equity = 1.0

    _episode_bounds = PortfolioEnv._episode_bounds   # identical episode logic (train windows, val/test full)

    def reset(self):
        self.start_idx, self.end_idx = self._episode_bounds()
        self.cur_idx = self.start_idx
        self.prev_weights[:] = 0.0
        self.prev_leverage = 0.0
        self.episode_equity = 1.0
        return self._get_observation()

    def _get_observation(self):
        p = self.panel
        i = self.cur_idx
        feat = [np.array([p['book_mom21'][i], p['book_mom63'][i],
                          p['book_vol21'][i], p['book_vol63'][i]], dtype=np.float32),  # 4
                p['block_C'][i], p['block_D'][i], p['block_E'][i],                     # 4 + 2 + 1
                np.array([self.prev_leverage], dtype=np.float32),                      # 1
                p['dow_onehot'][i]]                                                    # 5
        if self.regime_variant == 'soft':
            feat.append(p['soft_forecast'][i])
            feat.append(p['soft_regime_t1'][i])
            feat.append(p['soft_regime_t2'][i])
        elif self.regime_variant == 'hard':
            feat.append(one_hot(np.array([p['hard_forecast'][i]]), REGIME_K)[0])
            feat.append(one_hot(np.array([p['hard_regime_t1'][i]]), REGIME_K)[0])
            feat.append(one_hot(np.array([p['hard_regime_t2'][i]]), REGIME_K)[0])
        return np.concatenate(feat).astype(np.float32)

    def step(self, action):
        """action: (1,) = [leverage in [LEVERAGE_MIN, LEVERAGE_MAX]] (actor's tanh-squash output)."""
        p = self.panel
        i = self.cur_idx
        leverage = float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0],
                                 LEVERAGE_MIN, LEVERAGE_MAX))

        avail = p['availability'][i]
        n_av = float(avail.sum())
        if n_av < 1.0:
            final_weights = np.zeros(self.num_assets, dtype=np.float32)   # nothing tradable -> cash
            actual_leverage = 0.0
        else:
            final_weights = (leverage * avail / n_av).astype(np.float32)
            actual_leverage = float(final_weights.sum())

        # --- P&L on the FIXED EW book: book_ret is the same-day book simple return (never observed) ---
        book_ret = float(p['book_ret'][i])
        risky_pnl = actual_leverage * book_ret
        cash_pos = 1.0 - actual_leverage
        cash_return = cash_pos * RF_DAILY if cash_pos >= 0 else cash_pos * MARGIN_RATE_DAILY
        portfolio_return = risky_pnl + cash_return

        turnover = float(np.abs(final_weights - self.prev_weights).sum())
        tc = TRANSACTION_COST_RATE * turnover
        net_return = portfolio_return - tc

        # --- v3 reward: LOG-WEALTH / Kelly (unchanged) ---
        growth = float(np.log(max(1.0 + net_return, 1e-6)))
        cap_excess = float(np.maximum(final_weights - MAX_SINGLE_WEIGHT, 0.0).sum())  # ~0 at L<=3, N~100
        cap_penalty = REWARD_SCALE * LAMBDA_CAP * cap_excess
        reward = REWARD_SCALE * growth - cap_penalty

        # --- ruin: leverage-consistent one-day margin call + cumulative equity stop ---
        margin_called = book_ret < margin_call_threshold(actual_leverage)
        self.episode_equity *= max(1.0 + net_return, 1e-6)
        ruined = (self.episode_equity <= RUIN_LEVEL) or margin_called
        if ruined:
            reward += RUIN_PENALTY

        self.prev_weights = final_weights
        self.prev_leverage = actual_leverage
        info = {
            'date': p['dates'][i],
            'portfolio_return': net_return,
            'leverage': actual_leverage,
            'gross_exposure': actual_leverage,
            'turnover': turnover,
            'weights': final_weights.copy(),
            'cap_excess': cap_excess,
            'r_tc': tc,
            'r_cap_penalty': cap_penalty,
            'log_growth': growth,
            'reward': reward,
            'episode_equity': self.episode_equity,
            'ruined': bool(ruined),
            'margin_called': bool(margin_called),
            'book_return': book_ret,
            'hard_regime': int(p['contemporaneous_hard_regime'][i]),  # POST-HOC reporting only
        }

        done = (self.cur_idx >= self.end_idx) or ruined
        if not done:
            self.cur_idx += 1
            obs = self._get_observation()
        else:
            obs = np.zeros(self.obs_dim, dtype=np.float32)
        return obs, reward, done, info
