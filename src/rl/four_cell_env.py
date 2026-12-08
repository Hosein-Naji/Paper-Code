"""Isolated R0/R1 environment for the conference four-cell experiment.

R0 and R1 reuse SleevePortfolioEnv's execution and economics. Their observations have identical
shape and preprocessing; only the final three columns differ.
"""
import numpy as np

from ..config import (REWARD_BASELINE, REWARD_SCALE, REWARD_TYPE, SLEEVE_LEVERAGE_MAX,
                      TRANSACTION_COST_RATE)
from .four_cell_config import FREEZE, economic_signature
from .sleeve_env import SleevePortfolioEnv


RL_CELLS = ("R0", "R1")
BASE_DIM = 28
POSTERIOR_DIM = 3
OBS_DIM = BASE_DIM + POSTERIOR_DIM


class FourCellPortfolioEnv(SleevePortfolioEnv):
    """Sleeve environment with a controlled posterior-only R0/R1 observation treatment."""

    def __init__(self, panel, period, regime_variant, seed, episode_length_weeks=52,
                 decision_freq="weekly", trading_penalty=0.0):
        assert regime_variant in RL_CELLS, f"four-cell RL variant must be R0 or R1, got {regime_variant!r}"
        self.four_cell_variant = regime_variant
        # Initialize the unchanged execution environment through its regime-agnostic historical path.
        super().__init__(panel, period, "none", seed, episode_length_weeks=episode_length_weeks,
                         decision_freq=decision_freq, trading_penalty=trading_penalty)
        self.regime_variant = regime_variant
        self.obs_dim = OBS_DIM
        self.obs_clip = None
        if panel.get("four_cell_obs_clip_bounds") is not None:
            lo, hi = panel["four_cell_obs_clip_bounds"]
            self.obs_clip = (np.asarray(lo, np.float32), np.asarray(hi, np.float32))
        self._assert_economics()

    @staticmethod
    def runtime_economic_signature():
        return {
            "reward_type": str(REWARD_TYPE),
            "reward_scale": float(REWARD_SCALE),
            "reward_baseline": str(REWARD_BASELINE),
            "transaction_cost_rate": float(TRANSACTION_COST_RATE),
            "sleeve_leverage_max": float(SLEEVE_LEVERAGE_MAX),
        }

    def _assert_economics(self):
        expected = economic_signature()
        actual = self.runtime_economic_signature()
        assert actual == expected, f"four-cell reward/cost/constraint config drift: {actual} != {expected}"
        assert self.reward_baseline == expected["reward_baseline"]

    def _posterior_columns(self, day_idx):
        if self.four_cell_variant == "R0":
            return np.zeros(POSTERIOR_DIM, dtype=np.float32)
        p = np.asarray(self.panel["slv1_soft_fc"][day_idx], dtype=np.float32)
        assert p.shape == (POSTERIOR_DIM,)
        assert np.isfinite(p).all() and np.all(p >= -1e-6) and np.all(p <= 1.0 + 1e-6)
        assert abs(float(p.sum()) - 1.0) < 1e-4
        return p

    def _get_observation(self):
        i = self.weeks[self.week_ptr][0]
        base = self._get_base_observation()
        assert base.shape == (BASE_DIM,)
        obs = np.concatenate([base, self._posterior_columns(i)]).astype(np.float32)
        if self.obs_clip is not None:
            obs = np.clip(obs, self.obs_clip[0], self.obs_clip[1])
        assert obs.shape == (OBS_DIM,)
        return obs


def assert_environment_parity(panel, period="val"):
    """Fail closed on any R0/R1 difference outside the three posterior columns."""
    e0 = FourCellPortfolioEnv(panel, period, "R0", seed=0)
    e1 = FourCellPortfolioEnv(panel, period, "R1", seed=0)
    o0, o1 = e0.reset(), e1.reset()
    assert np.array_equal(o0[:BASE_DIM], o1[:BASE_DIM]), "R0/R1 base observations differ"
    changed = np.flatnonzero(~np.isclose(o0, o1, atol=0.0, rtol=0.0))
    assert set(changed).issubset(set(range(BASE_DIM, OBS_DIM))), \
        f"R0/R1 differ outside posterior columns: {changed.tolist()}"
    assert np.array_equal(e0.obs_clip[0], e1.obs_clip[0]), "R0/R1 clipping lower bounds differ"
    assert np.array_equal(e0.obs_clip[1], e1.obs_clip[1]), "R0/R1 clipping upper bounds differ"
    assert e0.runtime_economic_signature() == e1.runtime_economic_signature(), \
        "R0/R1 reward, transaction-cost, or constraint config differs"
    assert e0.action_dim == e1.action_dim == 7 and e0.obs_dim == e1.obs_dim == OBS_DIM
    return True

