"""DESIGN_V6_SLV1 §5 -- SleevePortfolioEnv: regime-aware sleeve allocation, WEEKLY decisions with
internal daily buy-and-hold simulation.

One env step = one trading week. At the week's first trading day the agent sets (sleeve weights w in
the 6-simplex, leverage L in [0,3]); per-name target = L*w_k/N_{k,t} (equal weight within sleeve over
LIVE names). The env then simulates the week's daily transitions internally (§5.3):
  - decision-day rebalance to target (turnover cost 10 bps x |trade|); positions buy-and-hold within
    the week (fraction-of-equity weights drift with prices);
  - availability change mid-week -> within-sleeve mechanical re-equal-weight at standard cost;
  - daily financing (cash earns rf; borrow at rf+spread for gross>1);
  - daily leverage-consistent maintenance breach -> forced partial deleveraging (Rev 3.4 D1:
    NON-terminal; liquidate a cost-adjusted delta back to L_max at 20bps, cost folded into that
    day's net_ret, proceeds -> cash, episode continues; RUIN_PENALTY removed);
  - daily forced-flat freeze (equity <= floor -> L=0 for 20 td, reward 100*log(1+rf/day), floor
    re-arms at 0.35*equity-at-resume; freezes span week boundaries; re-checked post-liquidation);
Step reward = sum over the week's days of 100*log(1+net_return_d) (log-additive). Concentration caps
w_k <= min(0.5, 0.2*N_{k,t}/L) enforced as a reward penalty lambda_CAP on the decision-day sleeve
weights (pre-execution). Absolute returns for eval/metrics; training-only reward_baseline none|ew.
Interface-compatible with the other envs (reset/step/info) so the training/eval loops are shared.
Known-answer unit tests: scripts/test_sleeve_env.py."""
import numpy as np
import pandas as pd
from ..config import *
from .env import margin_call_threshold, one_hot

NUM_SLEEVES = 6


class SleevePortfolioEnv:
    def __init__(self, panel, period, regime_variant, seed, episode_length_weeks=52,
                 decision_freq='weekly', trading_penalty=0.0):
        assert period in ('train', 'val', 'test', 'holdout', 'exploratory', 'confirmatory')
        assert regime_variant in ('soft', 'hard', 'none', 'macro_raw')
        assert decision_freq in ('weekly', 'daily')   # §5.3 fallback: daily decisions if it fires
        for k in ('sleeve_members', 'sleeve_mom21', 'slv1_soft_t1', 'dd_from_peak'):
            assert k in panel, f"panel missing '{k}' -- build with build_sleeve_panel()"
        self.panel = panel
        self.period = period
        self.regime_variant = regime_variant
        self.rng = np.random.RandomState(seed)
        self.episode_length_weeks = episode_length_weeks
        self.decision_freq = decision_freq
        self.trading_penalty = float(trading_penalty)   # reward-only churn penalty rho*|dw| (eval untouched)
        self.num_assets = NUM_ASSETS
        self.members = panel['sleeve_members']          # list of 6 int arrays (asset indices)
        self.reward_baseline = REWARD_BASELINE
        # Rev 3.2 uniform obs clipping: per-arm train p1/p99 bounds attached to the panel
        self.obs_clip = None
        _b = panel.get('obs_clip_bounds')
        if _b is not None and regime_variant in _b:
            lo, hi = _b[regime_variant]
            self.obs_clip = (np.asarray(lo, np.float32), np.asarray(hi, np.float32))

        # group the period's valid trading days into decision steps (ISO weeks, or single days if daily)
        pidx = panel[f'{period}_idx']
        pidx = pidx[pidx >= panel['valid_start_idx']]
        if decision_freq == 'daily':
            self.weeks = [pidx[i:i + 1] for i in range(len(pidx))]   # one decision per trading day
        else:
            dts = pd.DatetimeIndex(panel['dates'][pidx])
            wk_id = dts.isocalendar().year.values * 100 + dts.isocalendar().week.values
            self.weeks = []
            s = 0
            for i in range(1, len(pidx)):
                if wk_id[i] != wk_id[s]:
                    self.weeks.append(pidx[s:i]); s = i
            self.weeks.append(pidx[s:])
        assert len(self.weeks) > 5, f"period '{period}' has too few decision steps"

        self.action_dim = NUM_SLEEVES + 1
        regime_extra = {'soft': 12, 'hard': 11, 'none': 0, 'macro_raw': 4}[regime_variant]
        self.obs_dim = 28 + regime_extra

        self.week_ptr = None; self.end_week = None
        self.v = np.zeros(self.num_assets, dtype=np.float64)   # per-name fraction-of-equity weights
        self.equity = 1.0
        self.freeze_remaining = 0
        self.freeze_floor = RUIN_LEVEL
        self.n_freezes = 0
        self.n_forced_delev = 0
        self.prev_sleeve_w = np.zeros(NUM_SLEEVES, dtype=np.float32)
        self.prev_L = 0.0
        self.current_bt = 0.95   # Rev 3.6 R4-B: frozen sizing baseline at the current decision day (set in reset/step)

    def _baseline_bt(self, day_idx):
        """Rev 3.6 R4-B frozen sizing baseline b_t at a decision day = the volatility-targeted leverage
        the residual head is anchored to: VolTarget = clip(sigma*/book_vol21, 0, 1); b_t = clip(VolTarget,
        0.05, 0.95). Uses the RAW (unclipped, 1-td-lagged) panel book_vol21 -- NOT the clipped observation --
        so at replay it is recoverable ONLY from the STORED b_t (the buffer stores it; §2.3). sigma* is the
        FROZEN SIGMA_STAR_SLEEVE (config.py). Action- and seed-independent; identical across all six arms."""
        sig = float(self.panel['book_vol21'][day_idx])
        vt = min(SIGMA_STAR_SLEEVE / sig, 1.0) if sig > 1e-12 else 1.0
        return float(np.clip(max(vt, 0.0), 0.05, 0.95))

    def reset(self):
        if self.period == 'train':
            max_start = len(self.weeks) - self.episode_length_weeks - 1
            start = self.rng.randint(0, max_start) if max_start > 0 else 0
            self.week_ptr = start
            self.end_week = min(start + self.episode_length_weeks, len(self.weeks))
        else:
            self.week_ptr = 0
            self.end_week = len(self.weeks)
        self.v[:] = 0.0
        self.equity = 1.0
        self.freeze_remaining = 0
        self.freeze_floor = RUIN_LEVEL
        self.n_freezes = 0
        self.n_forced_delev = 0
        self.prev_sleeve_w[:] = 0.0
        self.prev_L = 0.0
        self.current_bt = self._baseline_bt(self.weeks[self.week_ptr][0])   # Rev 3.6 R4-B baseline at decision day
        return self._get_observation()

    # ----- weight construction -----
    def _target_weights(self, w_sleeve, L, avail):
        """Per-name target = L*w_k/N_{k,t}, equal weight within sleeve over live names."""
        v = np.zeros(self.num_assets, dtype=np.float64)
        for k in range(NUM_SLEEVES):
            live = self.members[k][avail[self.members[k]] > 0]
            if len(live) > 0 and w_sleeve[k] > 0:
                v[live] = L * float(w_sleeve[k]) / len(live)
        return v

    def _reequal_on_avail_change(self, v, avail_prev, avail):
        """On a within-week availability change, re-equal-weight each AFFECTED sleeve's current total
        weight over its live names (preserving the sleeve allocation). Returns (v_new, turnover)."""
        v_new = v.copy()
        for k in range(NUM_SLEEVES):
            mem = self.members[k]
            if np.array_equal(avail_prev[mem] > 0, avail[mem] > 0):
                continue                                       # this sleeve's live set unchanged
            live = mem[avail[mem] > 0]
            tot = float(v[mem].sum())                          # sleeve's current (drifted) total weight
            v_new[mem] = 0.0
            if len(live) > 0 and tot > 0:
                v_new[live] = tot / len(live)
        return v_new, float(np.abs(v_new - v).sum())

    def _cap_penalty(self, w_sleeve, L, avail):
        """lambda_CAP * sum_k max(w_k - min(0.5, 0.2*N_{k,t}/L), 0), on the decision-day sleeve weights."""
        if L <= 1e-9:
            return 0.0, 0.0
        excess = 0.0
        for k in range(NUM_SLEEVES):
            Nk = int((avail[self.members[k]] > 0).sum())
            cap_k = min(0.5, 0.2 * Nk / L) if Nk > 0 else 0.0
            excess += max(float(w_sleeve[k]) - cap_k, 0.0)
        return REWARD_SCALE * LAMBDA_CAP * excess, excess

    # ----- one trading week -----
    def step(self, action):
        w_sleeve = np.asarray(action[:NUM_SLEEVES], dtype=np.float64)
        w_sleeve = np.clip(w_sleeve, 0.0, None)
        sw = w_sleeve.sum()
        w_sleeve = w_sleeve / sw if sw > 1e-12 else np.full(NUM_SLEEVES, 1.0 / NUM_SLEEVES)
        L = float(np.clip(action[NUM_SLEEVES], LEVERAGE_MIN, SLEEVE_LEVERAGE_MAX))   # Rev 3.4 (D2): sleeve cap

        p = self.panel
        week = self.weeks[self.week_ptr]
        step_reward = 0.0
        days_ret, days_lev, days_dates = [], [], []
        days_risky, days_tc_d, days_fin_d, days_forced_d = [], [], [], []   # Rev 3.4 §3.5 daily attribution
        n_frozen_days = 0
        n_forced_delev_step = 0
        avail_prev = None
        cap_excess_step = 0.0
        week_turnover = 0.0
        week_cost_tc = week_cost_fin = week_cost_forced = 0.0

        for di, day in enumerate(week):
            # ---- frozen day (forced flat) ----
            if self.freeze_remaining > 0:
                r = RF_DAILY
                growth = np.log(1.0 + r)
                rd = REWARD_SCALE * growth
                if self.reward_baseline == 'ew':
                    rd -= REWARD_SCALE * float(np.log(max(1.0 + float(p['book_ret'][day]), 1e-6)))
                self.equity *= (1.0 + r)
                self.v[:] = 0.0
                self.freeze_remaining -= 1
                if self.freeze_remaining == 0:
                    self.freeze_floor = RUIN_LEVEL * self.equity
                step_reward += rd
                days_ret.append(r); days_lev.append(0.0); days_dates.append(p['dates'][day]); n_frozen_days += 1
                days_risky.append(0.0); days_tc_d.append(0.0); days_fin_d.append(r); days_forced_d.append(0.0)  # frozen: all cash earns rf
                avail_prev = p['availability'][day]
                continue

            avail = p['availability'][day]
            # ---- rebalance ----
            turnover = 0.0
            cap_pen = 0.0
            if di == 0 or avail_prev is None:
                v_target = self._target_weights(w_sleeve, L, avail)
                turnover = float(np.abs(v_target - self.v).sum())
                self.v = v_target
                cap_pen, cap_excess_step = self._cap_penalty(w_sleeve, L, avail)
            elif not np.array_equal(avail_prev > 0, avail > 0):
                self.v, turnover = self._reequal_on_avail_change(self.v, avail_prev, avail)

            tc = TRANSACTION_COST_RATE * turnover
            week_turnover += turnover

            # ---- P&L ----
            simple = np.expm1(p['daily_returns'][day])
            risky_pnl = float(np.dot(self.v, simple))
            gross = float(self.v.sum())
            cash = 1.0 - gross
            cash_ret = cash * RF_DAILY if cash >= 0 else cash * MARGIN_RATE_DAILY
            port_ret = risky_pnl + cash_ret
            net_ret = port_ret - tc

            # ---- forced partial deleveraging (Rev 3.4 D1; replaces the terminal margin call) ----
            # On a maintenance breach (post-loss equity/position < m) the episode CONTINUES: liquidate a
            # cost-adjusted fraction delta that restores the post-cost equity/position ratio to e*=1/L_max
            # (i.e. delevers the intra-week-drifted book back to exactly L_max). The 20bps forced-sale cost
            # is folded into this day's net_ret BEFORE the equity update and days_ret.append; proceeds -> cash.
            pos_ret = risky_pnl / gross if gross > 1e-9 else 0.0
            breach = pos_ret < margin_call_threshold(gross)
            delev_frac = 0.0; forced_cost = 0.0
            if breach:
                pos_val = gross + risky_pnl                        # risky position value after the move (per unit start equity)
                e_ratio = (1.0 + net_ret) / pos_val if pos_val > 1e-12 else DELEV_TARGET_RATIO
                delev_frac = float(np.clip((DELEV_TARGET_RATIO - e_ratio) / (DELEV_TARGET_RATIO - FORCED_SALE_COST), 0.0, 1.0))
                forced_cost = FORCED_SALE_COST * delev_frac * pos_val
                self.n_forced_delev += 1; n_forced_delev_step += 1

            net_ret_final = net_ret - forced_cost
            growth = np.log(max(1.0 + net_ret_final, 1e-6))
            rd = REWARD_SCALE * growth - cap_pen
            if self.trading_penalty > 0.0:   # §5.3 daily-cadence churn penalty (reward only; net_ret has the 10bps tc)
                rd -= REWARD_SCALE * self.trading_penalty * turnover
            if self.reward_baseline == 'ew':
                rd -= REWARD_SCALE * float(np.log(max(1.0 + float(p['book_ret'][day]), 1e-6)))

            self.equity *= max(1.0 + net_ret_final, 1e-6)
            step_reward += rd
            days_ret.append(net_ret_final); days_lev.append(gross); days_dates.append(p['dates'][day])
            days_risky.append(risky_pnl); days_tc_d.append(tc); days_fin_d.append(cash_ret); days_forced_d.append(forced_cost)
            week_cost_tc += tc; week_cost_fin += (cash_ret if cash < 0 else 0.0); week_cost_forced += forced_cost

            # ---- forced-flat freeze (non-terminal), re-checked AFTER any liquidation ----
            if self.equity <= self.freeze_floor:
                self.freeze_remaining = FP_FREEZE_DAYS
                self.n_freezes += 1
                self.v[:] = 0.0
            elif breach:
                # post-liquidation book as fraction of the NEW equity -> sum(v) == L_max exactly (net of cost)
                self.v = (1.0 - delev_frac) * self.v * (1.0 + simple) / max(1.0 + net_ret_final, 1e-6)
            else:
                # buy-and-hold drift to next day: v_i <- v_i*(1+r_i)/(1+port_ret)  (unchanged non-breach convention)
                self.v = self.v * (1.0 + simple) / max(1.0 + port_ret, 1e-6)

            avail_prev = avail

        self.prev_sleeve_w = w_sleeve.astype(np.float32)
        self.prev_L = L
        self.week_ptr += 1
        done = (self.week_ptr >= self.end_week)   # Rev 3.4: no terminal ruin -> episodes run the full period
        info = {
            'date': p['dates'][week[-1]],
            'portfolio_return': float(np.prod([1 + r for r in days_ret]) - 1),   # weekly compounded net
            'daily_returns': np.array(days_ret),
            'daily_dates': list(days_dates),
            'daily_leverage': np.array(days_lev),                    # Rev 3.4 §3.5: per-day gross for P&L attribution
            'daily_risky_pnl': np.array(days_risky),                 # per-day agent gross risky return (with sleeve tilts)
            'daily_tc': np.array(days_tc_d), 'daily_financing': np.array(days_fin_d),
            'daily_forced': np.array(days_forced_d),                 # per-day cost components (ladder L3/L4/L5)
            'leverage': float(np.mean(days_lev)) if days_lev else 0.0,
            'gross_exposure': float(np.mean(days_lev)) if days_lev else 0.0,
            'turnover': float(week_turnover),
            'reward': step_reward,
            'episode_equity': self.equity,
            'ruined': False,                                         # Rev 3.4: no terminal ruin (forced delev is non-terminal)
            'margin_called': False,                                  # kept for evaluator compat; terminal margin call removed
            'forced_delev_step': int(n_forced_delev_step),          # Rev 3.4 §3.4: breach->delever events this step
            'n_forced_delev': int(self.n_forced_delev),             # cumulative episode count
            'wiped_out': bool(self.n_freezes > 0),                  # Rev 3.4 §3.4: ever hit the 0.35 freeze floor
            'n_freezes': self.n_freezes,
            'n_frozen_days': n_frozen_days,
            'cost_tc': float(week_cost_tc),                         # Rev 3.4 2.3: per-week cost components (attribution)
            'cost_financing': float(week_cost_fin),
            'cost_forced_sale': float(week_cost_forced),
            'cap_excess': cap_excess_step,
            'hard_regime': int(p['contemporaneous_hard_regime'][week[0]]),
            'dp_l1': float(p['slv1_dp_l1'][week[0]]),   # T3: transition-day flag (||dp||_1 > 0)
        }
        if not done:   # Rev 3.6 R4-B: advance the frozen baseline to the NEXT decision day (b_t2 source)
            self.current_bt = self._baseline_bt(self.weeks[self.week_ptr][0])
        obs = self._get_observation() if not done else np.zeros(self.obs_dim, dtype=np.float32)
        return obs, step_reward, done, info

    # ----- observation at the current week's decision day -----
    def _get_base_observation(self):
        """Return the historical 28-feature sleeve observation before any regime block or clipping.

        Kept as a separate method so the isolated four-cell environment can reuse the exact base
        feature construction while appending equal-sized zero/posterior treatment channels.
        """
        p = self.panel
        i = self.weeks[self.week_ptr][0]          # decision day of the upcoming week
        return np.concatenate([
            p['sleeve_mom21'][i], p['sleeve_vol21'][i],                                 # 6 + 6
            np.array([p['book_mom21'][i], p['book_mom63'][i], p['book_vol21'][i],
                      p['book_vol63'][i], p['garch_sigma'][i], p['avg_corr63'][i],
                      p['pc1_share63'][i]], np.float32),                                 # 7
            np.array([p['dd_from_peak'][i], p['days_under_water'][i]], np.float32),      # 2
            np.array([self.prev_L], np.float32), self.prev_sleeve_w,                     # 1 + 6
        ]).astype(np.float32)

    def _get_observation(self):
        p = self.panel
        i = self.weeks[self.week_ptr][0]          # decision day of the upcoming week
        base = self._get_base_observation()
        if self.regime_variant == 'soft':
            extra = np.concatenate([
                p['slv1_soft_fc'][i], p['slv1_soft_t1'][i], p['slv1_soft_t2'][i],
                np.array([p['slv1_entropy'][i], p['slv1_dp_l1'][i], p['slv1_sigma_mix'][i]], np.float32),
            ])
        elif self.regime_variant == 'hard':
            extra = np.concatenate([
                one_hot(np.array([p['slv1_hard_fc'][i]]), REGIME_K)[0],
                one_hot(np.array([p['slv1_hard_t1'][i]]), REGIME_K)[0],
                one_hot(np.array([p['slv1_hard_t2'][i]]), REGIME_K)[0],
                np.array([p['slv1_switch'][i], p['slv1_sigma_argmax'][i]], np.float32),
            ])
        elif self.regime_variant == 'macro_raw':
            extra = p['macro_raw'][i].astype(np.float32)
        else:
            extra = np.zeros(0, dtype=np.float32)
        obs = np.concatenate([base, extra]).astype(np.float32)
        if self.obs_clip is not None:                    # Rev 3.2 uniform train p1/p99 clip
            obs = np.clip(obs, self.obs_clip[0], self.obs_clip[1])
        return obs
