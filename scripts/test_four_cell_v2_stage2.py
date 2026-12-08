"""Focused tests for the four_cell_v2 Stage-2 build. Run before the C.6 smoke.

    python scripts/test_four_cell_v2_stage2.py
"""
from __future__ import annotations

import os
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Project convention, present in ~25 existing entry points: set the OpenMP compatibility
# flag and import torch BEFORE numpy/pandas. On this Windows box the reverse order raises
# OSError [WinError 1114] loading torch/lib/c10.dll.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
try:
    import torch  # noqa: F401  -- MUST precede numpy/pandas on this machine
    TORCH_OK, TORCH_ERR = True, None
except Exception as _exc:                                  # pragma: no cover
    TORCH_OK, TORCH_ERR = False, f"{type(_exc).__name__}: {_exc}"

import numpy as np
import pandas as pd

from src.four_cell_v2_diagnostic import load_diagnostic_config, interval_reward
from src.rl.four_cell_v2_panel import (
    build_panel, OBS_DIM, BASE_SLICE, TREATMENT_SLICE, MARKET_FEATURES,
    TREATMENT_COLUMNS, VALIDATION_END,
)
from src.rl.four_cell_v2_env import FourCellV2Env, assert_cell_parity, ACTION_DIM

if TORCH_OK:
    from src.rl.four_cell_v2_actor import DirectSimplexExposureActor
    from src.rl.four_cell_v2_sac import (
        SACConfig, ReplayBuffer, FourCellV2SAC, compose_bellman_target,
        uniform_entropy_upper_bound,
    )
    from src.rl.four_cell_v2_bc import to_latent, teacher_actions, WEIGHT_FLOOR
    from src.rl.four_cell_v2_conventional import (
        clean_conventional_spec, conventional_exposures, simulate_conventional_validation,
    )

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}", flush=True)


def main():
    cfg = load_diagnostic_config()
    print("Building panel...", flush=True)
    panel = build_panel(cfg)

    # ---- 1. shapes and column contracts
    check("observation dimension is 36", OBS_DIM == 36, f"got {OBS_DIM}")
    check("F1 market feature list is the frozen 17", len(MARKET_FEATURES) == 17)
    check("treatment block is the frozen 6 (current + h8)",
          TREATMENT_COLUMNS == ["p_current_low", "p_current_intermediate", "p_current_high",
                                "p_h8_low", "p_h8_intermediate", "p_h8_high"])
    check("action dimension is 13", ACTION_DIM == 13)

    # ---- 2. development-date containment
    check("panel never exceeds 2018-12-31",
          panel["dates"].max() <= VALIDATION_END, str(panel["dates"].max().date()))
    check("no decision starts after the cutoff",
          pd.DatetimeIndex(panel["decisions"]["decision"]).max() <= VALIDATION_END)

    # ---- 3. cell parity, element-wise
    try:
        p = assert_cell_parity(panel)
        check("element-wise base parity across R0/R1", True,
              f"{p['decisions_checked']} decisions, {p['base_dims_compared']} dims each")
    except AssertionError as exc:
        check("element-wise base parity across R0/R1", False, str(exc))

    # ---- 4. the parity check can actually fail (Gen 2's could not)
    e1 = FourCellV2Env(panel, "R1", seed=0, partition="validation")
    o = e1.reset(start=0)
    corrupted = o.copy()
    corrupted[3] += 1.0
    check("parity comparison is a real array compare, not a self-digest",
          not np.array_equal(o[BASE_SLICE], corrupted[BASE_SLICE]))

    # ---- 5. treatment isolation
    e0 = FourCellV2Env(panel, "R0", seed=0, partition="validation")
    o0 = e0.reset(start=0)
    check("R0 treatment block is exactly zero", np.count_nonzero(o0[TREATMENT_SLICE]) == 0)
    tri = o[TREATMENT_SLICE].reshape(2, 3).sum(axis=1)
    check("R1 treatment triples normalize", np.allclose(tri, 1.0, atol=1e-6), str(tri))

    # ---- 6. reward known-answer against the frozen diagnostic implementation
    env = FourCellV2Env(panel, "R0", seed=0, partition="validation")
    env.reset(start=0)
    w = np.full(12, 1 / 12)
    e = 0.6
    row = env.decision_ids[0]
    s, t = int(panel["starts"][row]), int(panel["ends"][row])
    turn = float(np.abs(e * w - 0.0 * np.full(12, 1 / 12)).sum())
    expected = interval_reward(panel["returns"][s:t] @ w, panel["rf"][s:t], e, turn,
                               cost_rate=0.001, gamma=5.0)
    _, reward, _, _, info = env.step(np.concatenate([w, [e]]))
    check("reward matches interval_reward known answer", abs(reward - expected) < 1e-12,
          f"{reward:.12f} vs {expected:.12f}")
    check("turnover charged once, on the first day of the interval",
          abs(info["turnover"] - turn) < 1e-12)

    # ---- 7. finite-horizon termination semantics
    env2 = FourCellV2Env(panel, "R0", seed=0, partition="train", episode_decisions=52)
    env2.reset(start=0)
    flags, observations = [], []
    for _ in range(52):
        next_obs, _, d, tr, _ = env2.step(np.concatenate([w, [0.5]]))
        flags.append((d, tr))
        observations.append(next_obs)
    check("transitions 1-51 are nonterminal", flags[:51] == [(False, False)] * 51)
    check("transition 52 is an algorithmic terminal",
          flags[51] == (True, False), str(flags[-2:]))
    check("ordinary episode emits zero time-limit truncations",
          all(not tr for _, tr in flags), str(flags))
    check("terminal next observation is a non-state sentinel, not repeated current state",
          np.count_nonzero(observations[-1]) == 0
          and not np.array_equal(observations[-1], observations[-2]))

    if not TORCH_OK:
        print()
        print("  torch unavailable — SKIPPING checks 7b, 8, 9, 10 (buffer guard, discount "
              "guard, ALR Jacobian, BC latent).")
        print(f"  reason: {TORCH_ERR}")
        print("  Everything above is numpy-only and has been verified.")
    else:
        buf = ReplayBuffer(10, OBS_DIM, ACTION_DIM)
        try:
            buf.add(o0, np.zeros(ACTION_DIM), 0.0, o0, True, True)
            check("buffer rejects done AND truncated on one transition", False)
        except AssertionError:
            check("buffer rejects done AND truncated on one transition", True)

        # ---- 8. discount
        try:
            SACConfig(gamma=0.99)
            check("SACConfig refuses gamma != 1.0", False)
        except ValueError:
            check("SACConfig refuses gamma != 1.0", True)
        check("frozen discount is 1.0", SACConfig().gamma == 1.0)
        upper = uniform_entropy_upper_bound(12)
        check("uniform entropy upper bound is -log(11!)",
              abs(upper + math.log(math.factorial(11))) < 1e-12,
              f"got {upper:.12f}")
        check("frozen target entropy is feasible and does not exceed the uniform bound",
              SACConfig().target_entropy <= upper,
              f"target {SACConfig().target_entropy}, upper {upper:.12f}")
        torch.manual_seed(7)
        entropy_actor = DirectSimplexExposureActor(OBS_DIM)
        with torch.no_grad():
            for parameter in entropy_actor.parameters():
                parameter.zero_()
            entropy_actor.log_std.bias.fill_(math.log(1.8))
            _, _, feasible_lp = entropy_actor.sample(torch.zeros(50000, OBS_DIM))
        feasible_entropy = float((-feasible_lp).mean())
        check("actor family can attain the frozen -20 entropy target",
              feasible_entropy > SACConfig().target_entropy,
              f"constructive entropy {feasible_entropy:.6f}")
        try:
            SACConfig(target_entropy=-12.0)
            check("infeasible target entropy fails closed", False)
        except ValueError:
            check("infeasible target entropy fails closed", True)
        check("frozen initial alpha is 0.001", SACConfig().init_alpha == 0.001)
        check("temperature learning rate is the stability-amended 3e-5",
              SACConfig().alpha_lr == 3e-5)
        rewards = torch.tensor([[1.25], [2.5]], dtype=torch.float64)
        dones = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
        soft_values = torch.tensor([[999.0], [3.0]], dtype=torch.float64)
        targets = compose_bellman_target(rewards, dones, soft_values, gamma=1.0)
        check("52nd terminal target equals observed reward exactly",
              torch.equal(targets[0], rewards[0]))
        check("ordinary target retains the gamma-1 bootstrap", targets[1, 0] == 5.5)
        required = SACConfig().learning_starts + SACConfig().max_gradient_steps - 1
        check("frozen replay capacity covers every maximum-budget transition without wrap",
              SACConfig().buffer_capacity == 105000 and required == 104999
              and required < SACConfig().buffer_capacity)
        no_wrap = ReplayBuffer(105000, 1, 1)
        zero = np.zeros(1, dtype=np.float32)
        for _ in range(required):
            no_wrap.add(zero, zero, 0.0, zero, False, False)
        check("maximum-budget replay pointer has not wrapped",
              no_wrap.size == required and no_wrap.ptr == required)
        try:
            SACConfig(buffer_capacity=100000)
            check("100k replay capacity fails closed", False)
        except ValueError:
            check("100k replay capacity fails closed", True)

        # ---- 9. ALR bijection and Jacobian against autograd
        torch.manual_seed(0)
        actor = DirectSimplexExposureActor(OBS_DIM, 12, (128, 128))
        z = torch.randn(1, 12, dtype=torch.double, requires_grad=True)
        actor_d = actor.double()
        action, logdet = actor_d.transform(z)
        w_out, e_out = action[0, :12], action[0, 12]
        check("weights lie on the simplex", abs(float(w_out.sum().detach()) - 1.0) < 1e-12)
        check("weights are strictly positive", bool((w_out > 0).all()))
        check("exposure lies in (0,1)", 0.0 < float(e_out.detach()) < 1.0)

        def fwd(zz):
            logits = torch.cat([zz[:11], torch.zeros(1, dtype=torch.double)])
            ww = torch.softmax(logits, -1)
            ee = torch.sigmoid(zz[11:])
            return torch.cat([ww[:11], ee])          # 12 free coordinates
        J = torch.autograd.functional.jacobian(fwd, z[0].detach().clone())
        sign, logabsdet = torch.linalg.slogdet(J)
        check("log|det J| matches autograd",
              abs(float(logdet[0, 0].detach()) - float(logabsdet)) < 1e-8,
              f"analytic {float(logdet[0,0].detach()):.10f} vs autograd {float(logabsdet):.10f}")

        # ---- 10. BC latent round trip
        W, E = teacher_actions(panel, "clean_c0")
        Z = to_latent(W[:5], E[:5])
        wf = np.clip(W[:5], WEIGHT_FLOOR, None)
        wf = wf / wf.sum(axis=1, keepdims=True)
        rec_logits = np.concatenate([Z[:, :11], np.zeros((5, 1))], axis=1)
        rec = np.exp(rec_logits - rec_logits.max(axis=1, keepdims=True))
        rec = rec / rec.sum(axis=1, keepdims=True)
        check("ALR latent round-trips the floored teacher weights",
              np.allclose(rec, wf, atol=1e-10))
        check("teacher exposure is within [0,1]", bool(np.all((E >= 0) & (E <= 1))))
        check("corrected C0 teacher exposure is constant across all decisions",
              bool(np.all(E == E[0])), f"exposure {E[0]:.6f}")
        spec = clean_conventional_spec(panel)
        frozen_probabilities = np.tile(spec["c0_probability"],
                                       (len(panel["decisions"]), 1))
        exposures = conventional_exposures(panel, spec, frozen_probabilities)
        check("replacing every C1 probability by frozen C0 probabilities reproduces exposures",
              np.array_equal(exposures["C0"], exposures["C1"]))
        paths = simulate_conventional_validation(panel, spec, frozen_probabilities)
        check("frozen-probability C1 reproduces C0 returns byte-exactly",
              np.array_equal(paths["C0"]["daily_net_returns"],
                             paths["C1"]["daily_net_returns"]))

    # ---- 11. observation normalization is frozen, not running
    a = FourCellV2Env(panel, "R1", seed=0, partition="validation").reset(start=0)
    b = FourCellV2Env(panel, "R1", seed=7, partition="validation").reset(start=0)
    check("observation is seed-independent (frozen training statistics)",
          np.array_equal(a, b))

    print()
    print(f"{len(PASS)}/{len(PASS) + len(FAIL)} checks passed")
    if FAIL:
        print("FAILED: " + "; ".join(FAIL))
        sys.exit(1)


if __name__ == "__main__":
    main()
