"""FP-1 full-portfolio arm (DESIGN_FP1.md): daily per-asset weight optimization over the
112-name availability-aware universe with DISCRETE EXECUTION GRIDS and the forced-flat stop.

Execution quantization (§0, operator grids): the policy emits a CONTINUOUS action
[direction (112, availability-masked softmax inside the policy -- Phase-3 B1 machinery),
leverage L in [0,3]]; the ENVIRONMENT executes the quantized version:
    L_exec = round(L / 0.01) * 0.01
    w      = largest-remainder rounding of w_tilde = direction * L to the 0.001 grid,
             adjusted so that sum(w) == L_exec EXACTLY (both operator grids simultaneously).
The policy trains on its continuous action (the density in the SAC/PPO/TD3 update covers what
the policy actually emitted); the quantization is part of env DYNAMICS, with per-name deviation
bounded by the grid (< 0.001) -- standard practice for execution-quantized control (a joint
categorical action at ~201^112 is not representable by any discrete-action method; cf.
Tavakoli et al. 2018 on factorized actions).

Forced-flat stop (v5 §1.1 spec, operator-locked): equity <= 0.35 x reference -> leverage forced
to 0 for the next 20 trading days; agent actions during the freeze are recorded but NOT executed;
equity earns rf; reward = REWARD_SCALE * log(1 + rf_daily). Control then returns; the episode
continues; NO terminal penalty (the drawdown already penalizes log-wealth). Applies in training
AND evaluation. INTERPRETATION NOTE (documented design call): on resume the floor RE-ARMS at
0.35 x equity-at-resume. A literal static floor (0.35 x initial) would re-freeze immediately and
forever once breached -- contradicting the spec's own rationale ("agents learn from post-crash
experience"); re-arming makes re-triggering meaningful (another 65% loss from the resume level).
The one-day maintenance margin call REMAINS TERMINAL (realistic; has never fired in any run, 5.3).
"""
import numpy as np
from ..config import *
from .env import PortfolioEnv, project_weights, one_hot, margin_call_threshold


def quantize_weights(w_tilde, leverage, availability,
                     w_grid=FP_WEIGHT_GRID, l_grid=FP_LEVERAGE_GRID):
    """Largest-remainder quantization (DESIGN_FP1.md §0).

    L_exec = round(leverage/l_grid)*l_grid; per-asset w = floor(w_tilde/w_grid) units plus one
    extra unit to the largest fractional remainders (available names only) until
    sum(units) == round(L_exec/w_grid). Guarantees: every w on the w_grid, sum(w) == L_exec to
    float precision, |w_i - w_tilde_i| < w_grid per name, w_i > 0 only where available.

    Returns (w, L_exec). Known-answer unit test in scripts/run_tests.py.
    """
    w_tilde = np.asarray(w_tilde, dtype=np.float64)
    avail = np.asarray(availability, dtype=np.float64)
    L_exec = float(np.round(float(leverage) / l_grid) * l_grid)
    if L_exec <= 0 or avail.sum() < 1:
        return np.zeros_like(w_tilde, dtype=np.float64), 0.0
    units_total = int(round(L_exec / w_grid))
    base = np.floor(w_tilde / w_grid + 1e-9).astype(np.int64)   # eps guards float-exact multiples
    base[avail <= 0] = 0
    rem = w_tilde / w_grid - base
    rem[avail <= 0] = -1.0                                       # never receive an extra unit
    deficit = units_total - int(base.sum())
    if deficit > 0:
        # one extra unit each to the `deficit` largest remainders (deterministic tie-break by index)
        order = np.lexsort((np.arange(len(rem)), -rem))
        take = order[:deficit]
        base[take] += 1
    elif deficit < 0:
        # can only happen via the eps guard on exact grid multiples; remove from smallest remainders
        order = np.lexsort((np.arange(len(rem)), rem))
        gave = 0
        for j in order:
            if base[j] > 0:
                base[j] -= 1
                gave += 1
                if gave == -deficit:
                    break
    # float64 so sum(w) == L_exec holds to ~1e-14 (a float32 cast would break the identity at ~1e-7)
    w = base.astype(np.float64) * w_grid
    return w, L_exec


class FullPortfolioEnv:
    """FP-1 environment. Interface-compatible with PortfolioEnv/SizerPortfolioEnv (reset/step/
    info keys), so the training/eval loops are shared across arms.

    Observation (all lagged per the locked timing rules; macro dormant):
      per-asset (x112, in this order -- the availability slice [4N:5N] is what the B1 policy
      masking reads): mom21, mom63, vol21, vol63, availability, prev_weights, corr_book63
      aggregates: block_C (4) + block_D (2) + block_E (1) + avg_corr63 (1) + pc1_share63 (1)
                  + day-of-week (5)
      soft: + calibrated forecast (3) + calibrated filtered t-1 (3) + t-2 (3)
            + entropy_filtered (1) + ||dp||_1 (1)                      -> +11
      hard: + one-hot forecast/t-1/t-2 (9) + switch_flag (1)           -> +10
    """

    def __init__(self, panel, period, regime_variant, seed,
                 episode_length=EPISODE_LENGTH_TRAIN):
        assert period in ('train', 'val', 'test')
        assert regime_variant in ('soft', 'hard', 'none')
        for key in ('corr_book63', 'avg_corr63', 'pc1_share63', 'fp_soft_forecast'):
            assert key in panel, (
                f"panel has no '{key}' -- rebuild with build_master_panel(fp_features=True) "
                f"(config arm: full_portfolio)")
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

        self.action_dim = self.num_assets + 1
        regime_extra = 11 if regime_variant == 'soft' else (10 if regime_variant == 'hard' else 0)
        self.obs_dim = (self.num_assets * 7) + 4 + 2 + 1 + 1 + 1 + 5 + regime_extra

        self.start_idx = None
        self.end_idx = None
        self.cur_idx = None
        self.prev_weights = np.zeros(self.num_assets, dtype=np.float32)
        self.episode_equity = 1.0
        self.freeze_remaining = 0
        self.freeze_floor = RUIN_LEVEL          # 0.35 x initial on the first trigger (spec-literal)
        self.n_freezes = 0
        # Iteration-4: benchmark-relative TRAINING reward ('none'|'ew'); overridable post-construction
        # by train_single_seed. Only shifts the RL 'reward'; info['portfolio_return'] stays ABSOLUTE
        # so eval/T-gate/metrics are untouched (asserted by unit test).
        self.reward_baseline = REWARD_BASELINE

    _episode_bounds = PortfolioEnv._episode_bounds   # identical episode logic

    def reset(self):
        self.start_idx, self.end_idx = self._episode_bounds()
        self.cur_idx = self.start_idx
        self.prev_weights[:] = 0.0
        self.episode_equity = 1.0
        self.freeze_remaining = 0
        self.freeze_floor = RUIN_LEVEL
        self.n_freezes = 0
        return self._get_observation()

    def _get_observation(self):
        p = self.panel
        i = self.cur_idx
        block_A = np.concatenate([
            p['mom21'][i], p['mom63'][i], p['vol21'][i], p['vol63'][i],
            p['availability'][i], self.prev_weights, p['corr_book63'][i],
        ]).astype(np.float32)                                                  # 112*7 = 784
        feat = [block_A,
                p['block_C'][i], p['block_D'][i], p['block_E'][i],             # 4 + 2 + 1
                np.array([p['avg_corr63'][i], p['pc1_share63'][i]], np.float32),  # 2
                p['dow_onehot'][i]]                                            # 5
        if self.regime_variant == 'soft':
            feat.append(p['fp_soft_forecast'][i])                              # 3
            feat.append(p['fp_soft_t1'][i])                                    # 3
            feat.append(p['fp_soft_t2'][i])                                    # 3
            feat.append(np.array([p['fp_entropy_t1'][i], p['fp_dp_l1'][i]], np.float32))  # 2
        elif self.regime_variant == 'hard':
            feat.append(one_hot(np.array([p['hard_forecast'][i]]), REGIME_K)[0])
            feat.append(one_hot(np.array([p['hard_regime_t1'][i]]), REGIME_K)[0])
            feat.append(one_hot(np.array([p['hard_regime_t2'][i]]), REGIME_K)[0])
            feat.append(np.array([p['fp_switch_flag'][i]], np.float32))        # 1
        return np.concatenate(feat).astype(np.float32)

    def _frozen_step(self):
        """One forced-flat day (v5 1.1 spec): L=0, equity earns rf, reward = R*log(1+rf_daily)."""
        p = self.panel
        i = self.cur_idx
        self.freeze_remaining -= 1
        net_return = RF_DAILY
        growth = float(np.log(1.0 + net_return))
        reward = REWARD_SCALE * growth
        if self.reward_baseline == 'ew':   # Iteration-4: per-day exogenous EW shift (training only)
            reward -= REWARD_SCALE * float(np.log(max(1.0 + float(p['book_ret'][i]), 1e-6)))
        self.episode_equity *= (1.0 + net_return)
        self.prev_weights = np.zeros(self.num_assets, dtype=np.float32)
        resumed = self.freeze_remaining == 0
        if resumed:
            # re-arm the floor at ruin_level x equity-at-resume (interpretation note, module docstring)
            self.freeze_floor = RUIN_LEVEL * self.episode_equity
        info = {
            'date': p['dates'][i], 'portfolio_return': net_return, 'leverage': 0.0,
            'gross_exposure': 0.0, 'turnover': 0.0,
            'weights': np.zeros(self.num_assets, dtype=np.float32), 'cap_excess': 0.0,
            'r_tc': 0.0, 'r_cap_penalty': 0.0, 'log_growth': growth, 'reward': reward,
            'episode_equity': self.episode_equity, 'ruined': False, 'margin_called': False,
            'frozen': True, 'freeze_triggered': False, 'n_freezes': self.n_freezes,
            'book_tilt': 0.0, 'book_ret_unit': 0.0,   # Iteration-4 instrumentation (flat during freeze)
            'hard_regime': int(p['contemporaneous_hard_regime'][i]),
        }
        done = self.cur_idx >= self.end_idx
        if not done:
            self.cur_idx += 1
            obs = self._get_observation()
        else:
            obs = np.zeros(self.obs_dim, dtype=np.float32)
        return obs, reward, done, info

    def step(self, action):
        """action: (113,) = [direction (112), leverage (1)] -- the policy's CONTINUOUS output.
        During a freeze the action is recorded by the caller but not executed here."""
        if self.freeze_remaining > 0:
            return self._frozen_step()

        p = self.panel
        i = self.cur_idx
        direction = np.clip(np.asarray(action[:self.num_assets], dtype=np.float64), 0.0, None)
        d_sum = direction.sum()
        direction = direction / d_sum if d_sum > 1e-12 else np.ones(self.num_assets) / self.num_assets
        leverage = float(np.clip(action[self.num_assets], LEVERAGE_MIN, LEVERAGE_MAX))

        # continuous intent (cap penalty is PRE-quantization per spec), then discrete execution
        w_tilde, cont_leverage, cap_excess = project_weights(direction, p['availability'][i], leverage)
        final_weights, L_exec = quantize_weights(w_tilde, cont_leverage, p['availability'][i])
        actual_leverage = float(final_weights.sum())        # == L_exec (unit-tested identity)
        final_weights = final_weights.astype(np.float32)    # storage dtype (P&L already summed above)

        simple_ret = np.expm1(p['daily_returns'][i])
        risky_pnl = float(np.dot(final_weights, simple_ret))
        cash_pos = 1.0 - actual_leverage
        cash_return = cash_pos * RF_DAILY if cash_pos >= 0 else cash_pos * MARGIN_RATE_DAILY
        portfolio_return = risky_pnl + cash_return

        turnover = float(np.abs(final_weights - self.prev_weights).sum())
        tc = TRANSACTION_COST_RATE * turnover
        net_return = portfolio_return - tc

        growth = float(np.log(max(1.0 + net_return, 1e-6)))
        cap_penalty = REWARD_SCALE * LAMBDA_CAP * cap_excess
        reward = REWARD_SCALE * growth - cap_penalty
        if self.reward_baseline == 'ew':   # Iteration-4: subtract the exogenous EW log-return (training only)
            reward -= REWARD_SCALE * float(np.log(max(1.0 + float(p['book_ret'][i]), 1e-6)))

        # Iteration-4 instrumentation: deterministic book tilt ||w/L - u||_1 + per-unit book return
        if actual_leverage > 1e-9:
            avail = p['availability'][i]
            n_av = max(float(avail.sum()), 1.0)
            u = avail / n_av
            book_tilt = float(np.abs(final_weights / actual_leverage - u).sum())
            book_ret_unit = risky_pnl / actual_leverage
        else:
            book_tilt = 0.0
            book_ret_unit = 0.0

        # one-day maintenance margin call on the POSITION-side return (terminal, unchanged)
        pos_ret = risky_pnl / actual_leverage if actual_leverage > 1e-9 else 0.0
        margin_called = pos_ret < margin_call_threshold(actual_leverage)
        if margin_called:
            reward += RUIN_PENALTY

        self.episode_equity *= max(1.0 + net_return, 1e-6)

        # forced-flat stop (NON-terminal): trigger when equity crosses the armed floor
        freeze_triggered = (not margin_called) and (self.episode_equity <= self.freeze_floor)
        if freeze_triggered:
            self.freeze_remaining = FP_FREEZE_DAYS
            self.n_freezes += 1
            # positions assumed liquidated at the trigger-day close (modeling simplification --
            # the liquidation turnover is not separately charged; disclosed limitation)
            final_weights = np.zeros(self.num_assets, dtype=np.float32)

        self.prev_weights = final_weights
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
            'ruined': bool(margin_called),           # terminal ruin = margin call ONLY (FP-1)
            'margin_called': bool(margin_called),
            'frozen': False,
            'freeze_triggered': bool(freeze_triggered),
            'n_freezes': self.n_freezes,
            'book_tilt': book_tilt,               # Iteration-4: ||w/L - u||_1 (0=EW, ~2=one-hot)
            'book_ret_unit': book_ret_unit,       # per-unit-leverage tilted-book return
            'hard_regime': int(p['contemporaneous_hard_regime'][i]),
        }

        done = (self.cur_idx >= self.end_idx) or margin_called
        if not done:
            self.cur_idx += 1
            obs = self._get_observation()
        else:
            obs = np.zeros(self.obs_dim, dtype=np.float32)
        return obs, reward, done, info
