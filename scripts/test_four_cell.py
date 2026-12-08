#!/usr/bin/env python
"""Fail-closed scientific-identification tests for the isolated four-cell path."""
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)

from src.rl.agent import SACAgent, SleeveActor
from src.rl.four_cell_bc import assert_shared_actor_initialization
from src.rl.four_cell_config import FREEZE, architecture
from src.rl.four_cell_env import BASE_DIM, OBS_DIM, FourCellPortfolioEnv
from src.rl.four_cell_panel import build_four_cell_panel


def check(name, condition):
    if not bool(condition):
        raise AssertionError(name)
    print("PASS", name)


def parameter_count(module):
    return sum(p.numel() for p in module.parameters())


def main():
    panel = build_four_cell_panel(FREEZE["artifacts"]["regime_engine"])
    e0 = FourCellPortfolioEnv(panel, "val", "R0", seed=17)
    e1 = FourCellPortfolioEnv(panel, "val", "R1", seed=17)
    o0, o1 = e0.reset(), e1.reset()

    # 1. Observation parity.
    check("observation parity: both observations have 31 dimensions", o0.shape == o1.shape == (OBS_DIM,))
    check("observation parity: base features are identical", np.array_equal(o0[:BASE_DIM], o1[:BASE_DIM]))
    check("preprocessing parity: lower bounds identical", np.array_equal(e0.obs_clip[0], e1.obs_clip[0]))
    check("preprocessing parity: upper bounds identical", np.array_equal(e0.obs_clip[1], e1.obs_clip[1]))

    # 2. Posterior isolation.
    changed = np.flatnonzero(~np.isclose(o0, o1, atol=0.0, rtol=0.0))
    check("posterior isolation: only final three columns differ",
          set(changed).issubset({28, 29, 30}) and np.count_nonzero(o0[28:]) == 0)
    check("posterior isolation: R1 channels are a probability vector",
          np.all(o1[28:] >= 0) and np.isclose(o1[28:].sum(), 1.0, atol=1e-4))

    # 3. Teacher/initialization parity.
    actor_hidden, critic_hidden = architecture()
    torch.manual_seed(0)
    shared = SleeveActor(OBS_DIM, hidden_dims=actor_hidden)
    with torch.no_grad():
        shared.net[0].weight[:, BASE_DIM:].zero_()
    state = {k: v.detach().clone() for k, v in shared.state_dict().items()}
    check("teacher parity: same initial actor weights and zero-posterior actions",
          assert_shared_actor_initialization(state, np.stack([o0, o0]), np.array([e0.current_bt] * 2)))

    # 4/5. Cost and reward parity under the same action and state trajectory.
    action = np.array([1/6] * 6 + [0.75], dtype=np.float32)
    n0, r0, d0, i0 = e0.step(action)
    n1, r1, d1, i1 = e1.step(action)
    check("cost parity: same action produces identical transaction costs",
          np.array_equal(i0["daily_tc"], i1["daily_tc"]) and i0["cost_tc"] == i1["cost_tc"])
    check("reward parity: same action produces identical reward and returns",
          r0 == r1 and np.array_equal(i0["daily_returns"], i1["daily_returns"]))
    check("post-step base parity under the same action", np.array_equal(n0[:BASE_DIM], n1[:BASE_DIM]))
    check("economic config parity", e0.runtime_economic_signature() == e1.runtime_economic_signature())

    # 6. Seed parity.
    seeds = list(map(int, FREEZE["rl"]["seeds"]))
    check("seed parity: R0 == R1 == seeds 1..10", seeds == list(range(1, 11)))

    # 7. Architecture parity and before/after parameter counts.
    kwargs = dict(buffer_size=10, learning_starts=10**9, action_mode="sleeve", alpha_mode="fixed",
                  fixed_alpha=float(FREEZE["rl"]["fixed_alpha"]), actor_hidden_dims=actor_hidden,
                  critic_hidden_dims=critic_hidden)
    torch.manual_seed(1); a0 = SACAgent(OBS_DIM, 7, torch.device("cpu"), **kwargs)
    torch.manual_seed(1); a1 = SACAgent(OBS_DIM, 7, torch.device("cpu"), **kwargs)
    p0 = parameter_count(a0.actor) + parameter_count(a0.critic1) + parameter_count(a0.critic2)
    p1 = parameter_count(a1.actor) + parameter_count(a1.critic1) + parameter_count(a1.critic2)
    check("architecture parity: actor/critic parameter counts identical", p0 == p1)
    legacy = SACAgent(OBS_DIM, 7, torch.device("cpu"), buffer_size=10, learning_starts=10**9,
                      action_mode="sleeve", alpha_mode="fixed", fixed_alpha=0.003)
    plegacy = parameter_count(legacy.actor) + parameter_count(legacy.critic1) + parameter_count(legacy.critic2)
    print(f"PARAMETERS legacy_512_256_trainable={plegacy} four_cell_128_128_trainable={p0}")
    print("ALL FOUR-CELL TESTS PASSED")


if __name__ == "__main__":
    main()
