"""Isolated R0/R1 environment for four_cell_v2.

Built clean rather than stripped from `sleeve_env.py`: the 12 French industry
portfolios have no constituent layer, no availability mask, no within-sleeve
rebalancing, and — with exposure bounded in [0, 1] and no borrowing — no margin
events. ``done`` is nevertheless true on the 52nd decision because that boundary
defines the finite optimization horizon. It is an algorithmic terminal, not a
bankruptcy, liquidation, or market terminal. ``truncated`` is reserved for an
external interruption and is never emitted by the ordinary environment path.

Never imports torch.
"""
from __future__ import annotations

import numpy as np

from .four_cell_v2_panel import (
    OBS_DIM, N_SLEEVES, N_MARKET, BASE_SLICE, TREATMENT_SLICE, PREV_SLICE,
)

RL_CELLS = ("R0", "R1")
ACTION_DIM = N_SLEEVES + 1
EPISODE_DECISIONS = 52
COST_RATE = 0.001
REWARD_GAMMA = 5.0


class FourCellV2Env:
    """Weekly allocation over 12 industry sleeves; direct simplex weights and exposure."""

    def __init__(self, panel, cell, seed=0, partition="train",
                 episode_decisions=EPISODE_DECISIONS,
                 cost_rate=COST_RATE, reward_gamma=REWARD_GAMMA):
        if cell not in RL_CELLS:
            raise ValueError(f"cell must be R0 or R1, got {cell!r}")
        self.panel = panel
        self.cell = cell
        self.rng = np.random.default_rng(seed)
        self.partition = partition
        self.episode_decisions = int(episode_decisions)
        self.cost_rate = float(cost_rate)
        self.reward_gamma = float(reward_gamma)
        self.obs_dim = OBS_DIM
        self.action_dim = ACTION_DIM
        idx = (panel["train_decisions"] if partition == "train"
               else panel["validation_decisions"])
        self.decision_ids = np.asarray(idx, int)
        if len(self.decision_ids) < 2:
            raise ValueError("partition has too few decisions")
        self._reset_state()

    # ---------------------------------------------------------------- helpers
    def _reset_state(self):
        self.prev_w = np.full(N_SLEEVES, 1.0 / N_SLEEVES, dtype=np.float64)
        self.prev_e = 0.0
        self.ptr = 0
        self.offset = 0

    def _treatment(self, row):
        if self.cell == "R0":
            return np.zeros(6, dtype=np.float32)
        p = self.panel["treatment_obs"][row].astype(np.float32)
        tri = p.reshape(2, 3).sum(axis=1)
        if not np.allclose(tri, 1.0, atol=1e-5):
            raise AssertionError("treatment triples do not normalize at runtime")
        return p

    def _observation(self):
        row = self.decision_ids[self.offset + self.ptr]
        obs = np.empty(OBS_DIM, dtype=np.float32)
        obs[:N_MARKET] = self.panel["market_obs"][row]
        obs[PREV_SLICE] = np.concatenate([self.prev_w, [self.prev_e]]).astype(np.float32)
        obs[TREATMENT_SLICE] = self._treatment(row)
        if not np.isfinite(obs).all():
            raise AssertionError("non-finite observation")
        return obs

    # ------------------------------------------------------------------- API
    def reset(self, start=None):
        self._reset_state()
        n = len(self.decision_ids)
        span = min(self.episode_decisions, n)
        if start is None:
            hi = max(n - span, 0)
            self.offset = int(self.rng.integers(0, hi + 1)) if hi > 0 else 0
        else:
            self.offset = int(start)
        self.span = min(self.episode_decisions, n - self.offset)
        return self._observation()

    def step(self, action):
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape[0] != ACTION_DIM:
            raise ValueError(f"action must have {ACTION_DIM} entries")
        w = a[:N_SLEEVES]
        if np.any(w < -1e-8):
            raise ValueError("negative sleeve weight")
        w = np.clip(w, 0.0, None)
        s = w.sum()
        w = w / s if s > 1e-12 else np.full(N_SLEEVES, 1.0 / N_SLEEVES)
        e = float(np.clip(a[N_SLEEVES], 0.0, 1.0))

        row = self.decision_ids[self.offset + self.ptr]
        start = int(self.panel["starts"][row])
        end = int(self.panel["ends"][row])
        rets = self.panel["returns"][start:end]
        rf = self.panel["rf"][start:end]

        turnover = float(np.abs(e * w - self.prev_e * self.prev_w).sum())
        net = e * (rets @ w) + (1.0 - e) * rf
        net = net.copy()
        net[0] -= self.cost_rate * turnover
        if np.any(1.0 + net <= 0.0):
            raise ValueError("nonpositive gross wealth")
        reward = float(np.sum(np.log1p(net) - 0.5 * self.reward_gamma * net ** 2))

        self.prev_w, self.prev_e = w, e
        self.ptr += 1
        done = self.ptr >= self.span or (self.offset + self.ptr) >= len(self.decision_ids)
        truncated = False
        # A terminal next observation is a non-state sentinel and is never bootstrapped.
        # This avoids storing the repeated current state that the old truncation path emitted.
        obs = self._observation() if not done else np.zeros(OBS_DIM, dtype=np.float32)
        info = {"turnover": turnover, "exposure": e, "weights": w.copy(),
                "net_returns": net, "n_days": len(net),
                "log_wealth": float(np.sum(np.log1p(net))),
                 "penalty": float(np.sum(0.5 * self.reward_gamma * net ** 2)),
                 "algorithmic_horizon_terminal": bool(done)}
        return obs, reward, done, truncated, info

    def _last_observation(self):
        self.ptr -= 1
        obs = self._observation()
        self.ptr += 1
        return obs

    # ------------------------------------------------------- evaluation paths
    def evaluate_policy(self, action_fn):
        """Deterministic sweep over the whole partition. Returns daily net returns."""
        self._reset_state()
        self.offset, self.span = 0, len(self.decision_ids)
        obs = self._observation()
        daily, rewards, exposures, turnovers, penalties, actions = [], [], [], [], [], []
        while True:
            action = action_fn(obs)
            obs, reward, done, truncated, info = self.step(action)
            daily.append(info["net_returns"])
            rewards.append(reward)
            exposures.append(info["exposure"])
            turnovers.append(info["turnover"])
            penalties.append(info["penalty"])
            actions.append(np.concatenate([info["weights"], [info["exposure"]]]))
            if done or truncated:
                break
        r = np.concatenate(daily)
        action_array = np.asarray(actions, dtype=np.float64)
        effective_assets = 1.0 / np.square(action_array[:, :N_SLEEVES]).sum(axis=1)
        exposure_saturation = np.logical_or(action_array[:, -1] <= 0.01,
                                            action_array[:, -1] >= 0.99)
        return {"daily_net_returns": r, "log_wealth": float(np.sum(np.log1p(r))),
                 "rewards": np.asarray(rewards), "mean_exposure": float(np.mean(exposures)),
                 "total_turnover": float(np.sum(turnovers)),
                 "penalty_fraction": float(np.sum(penalties) / max(abs(np.sum(rewards)), 1e-18)),
                 "mean_penalty": float(np.mean(penalties)),
                 "actions": action_array,
                 "exposure_saturation_fraction": float(exposure_saturation.mean()),
                 "minimum_sleeve_weight": float(action_array[:, :N_SLEEVES].min()),
                 "mean_effective_assets": float(effective_assets.mean()),
                 "minimum_effective_assets": float(effective_assets.min()),
                 "n_days": int(len(r)), "n_decisions": int(len(rewards))}


def assert_cell_parity(panel, seed=0, partition="validation"):
    """Element-wise observation parity across cells for dims 1-30. Not a digest compare."""
    # Parity is a panel invariant, so inspect the complete partition rather than one
    # 52-decision training episode.
    e0 = FourCellV2Env(panel, "R0", seed=seed, partition=partition,
                       episode_decisions=10 ** 9)
    e1 = FourCellV2Env(panel, "R1", seed=seed, partition=partition,
                       episode_decisions=10 ** 9)
    o0, o1 = e0.reset(start=0), e1.reset(start=0)
    checked = 0
    while True:
        if not np.array_equal(o0[BASE_SLICE], o1[BASE_SLICE]):
            bad = np.flatnonzero(o0[BASE_SLICE] != o1[BASE_SLICE])
            raise AssertionError(f"base observation differs at dims {bad.tolist()}")
        if np.count_nonzero(o0[TREATMENT_SLICE]) != 0:
            raise AssertionError("R0 treatment block is not zero")
        tri = o1[TREATMENT_SLICE].reshape(2, 3).sum(axis=1)
        if not np.allclose(tri, 1.0, atol=1e-5):
            raise AssertionError("R1 treatment triples do not normalize")
        checked += 1
        # identical deterministic action in both cells keeps the trajectories aligned
        act = np.concatenate([np.full(N_SLEEVES, 1.0 / N_SLEEVES), [0.5]])
        o0, _, d0, t0, _ = e0.step(act)
        o1, _, d1, t1, _ = e1.step(act)
        if d0 != d1 or t0 != t1:
            raise AssertionError("cells disagree on episode boundary")
        if t0 or d0:
            break
    return {"decisions_checked": checked, "obs_dim": int(e0.obs_dim),
            "base_dims_compared": int(BASE_SLICE.stop - BASE_SLICE.start)}
