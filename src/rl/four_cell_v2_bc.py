"""One shared conventional teacher cloned into both R0 and R1, in ALR space.

The teacher is fitted on training decisions only, its targets are expressed in the
actor's own latent coordinates (additive log-ratio for weights, logit for exposure),
and the treatment input weights are explicitly zeroed after cloning so R0 and R1
start from a bit-identical deterministic policy.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from .four_cell_v2_actor import DirectSimplexExposureActor
from .four_cell_v2_panel import (
    N_SLEEVES, OBS_DIM, TREATMENT_SLICE, TRAIN_END,
)

WEIGHT_FLOOR = 1e-3          # ALR needs strictly positive weights; GMV produces exact zeros
EXPOSURE_EPS = 1e-4
TEACHERS = ("clean_c0", "ew_full", "ew_voltarget", "gmv_cap20_full", "gmv_cap20_voltarget")


def _gmv_capped(cov, cap=0.20):
    c = np.asarray(cov, float)
    c = c / max(float(np.mean(np.diag(c))), 1e-18)
    n = len(c)
    res = minimize(lambda w: float(w @ c @ w), np.full(n, 1 / n), method="SLSQP",
                   bounds=[(0.0, cap)] * n,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   options={"ftol": 1e-12, "maxiter": 1000})
    if not res.success:
        raise RuntimeError(f"teacher GMV failed: {res.message}")
    w = np.clip(res.x, 0.0, cap)
    return w / w.sum()


def teacher_actions(panel, kind="clean_c0", target_vol=0.10):
    """Conventional teacher evaluated at every decision. Fitted on training only."""
    if kind not in TEACHERS:
        raise ValueError(f"unknown teacher {kind!r}")
    if kind == "clean_c0":
        from .four_cell_v2_conventional import clean_conventional_spec
        spec = clean_conventional_spec(panel, target_vol)
        n = len(panel["decisions"])
        return (np.tile(spec["weights"], (n, 1)),
                np.full(n, spec["c0_exposure"], dtype=np.float64))
    dates = panel["dates"]
    rets = panel["returns"]
    train_days = dates <= TRAIN_END
    cov_static = LedoitWolf().fit(rets[train_days]).covariance_
    cov_static = (cov_static + cov_static.T) / 2
    w_fixed = (np.full(N_SLEEVES, 1.0 / N_SLEEVES) if kind.startswith("ew")
               else _gmv_capped(cov_static, 0.20))

    dec = panel["decisions"]
    # ``dates`` is a DatetimeIndex, while the old lookup converted the signals to
    # numpy.datetime64 objects.  Although those values compare equal to pandas
    # Timestamps, their hashes are not guaranteed to match, so a dict lookup can
    # raise KeyError.  Let the DatetimeIndex perform a normalized vector lookup.
    signal_pos = dates.get_indexer(dec["signal"])
    if np.any(signal_pos < 0):
        missing = dec.loc[signal_pos < 0, "signal"].iloc[0]
        raise ValueError(f"teacher signal date is absent from panel dates: {missing}")
    n = len(dec)
    W = np.tile(w_fixed, (n, 1))
    E = np.ones(n)
    if kind.endswith("voltarget"):
        # W4 is static: one training-only Ledoit-Wolf covariance, one capped GMV vector,
        # and one constant exposure that targets 10% annualized volatility.
        var = float(w_fixed @ cov_static @ w_fixed)
        ann = float(np.sqrt(252.0 * max(var, 1e-24)))
        E.fill(float(np.clip(target_vol / max(ann, 1e-12), 0.0, 1.0)))
    return W, E


def to_latent(W, E):
    """Actor latent coordinates: ALR on weights (reference = last sleeve) plus logit exposure."""
    w = np.clip(np.asarray(W, float), WEIGHT_FLOOR, None)
    w = w / w.sum(axis=1, keepdims=True)
    z_w = np.log(w[:, :N_SLEEVES - 1]) - np.log(w[:, [N_SLEEVES - 1]])
    e = np.clip(np.asarray(E, float), EXPOSURE_EPS, 1.0 - EXPOSURE_EPS)
    z_e = np.log(e / (1.0 - e)).reshape(-1, 1)
    return np.concatenate([z_w, z_e], axis=1).astype(np.float32)


def collect_teacher_dataset(panel, cell_env_cls, kind):
    """Observations with the treatment block zeroed, paired with latent teacher targets."""
    from .four_cell_v2_env import FourCellV2Env
    env = FourCellV2Env(panel, "R0", seed=0, partition="train",
                        episode_decisions=10 ** 9)
    W, E = teacher_actions(panel, kind)
    train_ids = panel["train_decisions"]
    obs = env.reset(start=0)
    O, Z = [], []
    step = 0
    while True:
        row = train_ids[step]
        O.append(obs.copy())
        Z.append(to_latent(W[row:row + 1], E[row:row + 1])[0])
        action = np.concatenate([W[row], [E[row]]])
        obs, _, done, truncated, _ = env.step(action)
        step += 1
        if truncated or done:
            break
    O = np.asarray(O, np.float32)
    Z = np.asarray(Z, np.float32)
    if np.count_nonzero(O[:, TREATMENT_SLICE]) != 0:
        raise AssertionError("teacher trajectory has non-zero treatment channels")
    n_floored = int(np.sum(np.asarray(W)[train_ids] < WEIGHT_FLOOR))
    return O, Z, {"n_samples": int(len(O)), "n_weights_floored": n_floored,
                  "teacher": kind}


def zero_treatment_input_weights(actor):
    first = next(m for m in actor.trunk if isinstance(m, nn.Linear))
    with torch.no_grad():
        first.weight[:, TREATMENT_SLICE].zero_()
    if torch.count_nonzero(first.weight[:, TREATMENT_SLICE]).item() != 0:
        raise AssertionError("treatment input weights are not zero")
    return actor


def fit_shared_teacher(panel, out_path, kind="clean_c0", device=None,
                       hidden=(128, 128), max_epochs=800, patience=40,
                       tail_fraction=0.18, weight_decay=1e-4, seed=0, smoke=False):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    O, Z, meta = collect_teacher_dataset(panel, None, kind)
    cut = int(len(O) * (1 - tail_fraction))
    Of, Zf, Ot, Zt = O[:cut], Z[:cut], O[cut:], Z[cut:]
    actor = DirectSimplexExposureActor(OBS_DIM, N_SLEEVES, hidden).to(device)
    opt = torch.optim.Adam(actor.parameters(), lr=1e-3, weight_decay=weight_decay)
    tf = lambda x: torch.as_tensor(x, device=device)
    Of_t, Zf_t, Ot_t, Zt_t = tf(Of), tf(Zf), tf(Ot), tf(Zt)
    if smoke:
        max_epochs, patience = 25, 5
    best, best_state, best_epoch, bad = np.inf, None, 0, 0
    for epoch in range(max_epochs):
        actor.train()
        mu, _ = actor.distribution(Of_t)
        loss = nn.functional.mse_loss(mu, Zf_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        actor.eval()
        with torch.no_grad():
            mu_t, _ = actor.distribution(Ot_t)
            tail = float(nn.functional.mse_loss(mu_t, Zt_t))
        if tail < best - 1e-9:
            best, best_epoch, bad = tail, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    actor.load_state_dict(best_state)
    zero_treatment_input_weights(actor)
    state = {k: v.detach().cpu() for k, v in actor.state_dict().items()}

    parity = assert_step0_parity(state, O[:min(256, len(O))], hidden)
    fidelity = deterministic_teacher_fidelity(actor, panel)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tmp = str(out_path) + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, out_path)
    meta.update({"schema": "four_cell_v2_bc/v1", "shared_between": ["R0", "R1"],
                 "obs_dim": OBS_DIM, "hidden": list(hidden), "best_epoch": int(best_epoch),
                 "tail_mse": float(best), "n_fit": int(len(Of)), "n_tail": int(len(Ot)),
                 "weight_floor": WEIGHT_FLOOR, "exposure_eps": EXPOSURE_EPS,
                  "treatment_input_weights_zero": True, "step0_action_parity": parity,
                  "smoke": bool(smoke), "panel_signature": panel["signature"],
                  "deterministic_teacher_fidelity": fidelity})
    mp = os.path.splitext(str(out_path))[0] + "_metric.json"
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return out_path, meta


@torch.no_grad()
def deterministic_teacher_fidelity(actor, panel):
    """Compare the cloned deterministic policy with the exact corrected C0 rule."""
    from .four_cell_v2_conventional import clean_conventional_spec, simulate_conventional_validation
    from .four_cell_v2_env import FourCellV2Env

    spec = clean_conventional_spec(panel)
    exact = simulate_conventional_validation(panel, spec)["C0"]
    env = FourCellV2Env(panel, "R0", seed=0, partition="validation",
                        episode_decisions=10 ** 9)
    obs = env.reset(start=0)
    device = next(actor.parameters()).device
    actions, daily = [], []
    while True:
        tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        action, _, _ = actor.sample(tensor, deterministic=True)
        action = action[0].detach().cpu().numpy()
        obs, _, done, truncated, info = env.step(action)
        actions.append(action)
        daily.append(info["net_returns"])
        if done or truncated:
            break
    actions = np.asarray(actions, dtype=np.float64)
    exact_actions = np.asarray(exact["actions"], dtype=np.float64)
    actor_log_wealth = float(np.log1p(np.concatenate(daily)).sum())
    actor_effective = 1.0 / np.square(actions[:, :N_SLEEVES]).sum(axis=1)
    exact_effective = 1.0 / np.square(exact_actions[:, :N_SLEEVES]).sum(axis=1)
    return {
        "mean_absolute_exposure_error": float(np.mean(np.abs(actions[:, -1] - exact_actions[:, -1]))),
        "maximum_absolute_exposure_error": float(np.max(np.abs(actions[:, -1] - exact_actions[:, -1]))),
        "mean_sleeve_weight_L1_error": float(np.mean(
            np.abs(actions[:, :N_SLEEVES] - exact_actions[:, :N_SLEEVES]).sum(axis=1))),
        "actor_mean_effective_assets": float(actor_effective.mean()),
        "exact_mean_effective_assets": float(exact_effective.mean()),
        "actor_validation_log_wealth": actor_log_wealth,
        "exact_C0_validation_log_wealth": float(exact["log_wealth"]),
        "validation_log_wealth_difference_actor_minus_exact": float(
            actor_log_wealth - exact["log_wealth"]),
    }


@torch.no_grad()
def assert_step0_parity(state_dict, observations, hidden=(128, 128)):
    """Two independently constructed actors must give bit-identical deterministic actions."""
    r0 = DirectSimplexExposureActor(OBS_DIM, N_SLEEVES, hidden)
    r1 = DirectSimplexExposureActor(OBS_DIM, N_SLEEVES, hidden)
    r0.load_state_dict(state_dict)
    r1.load_state_dict(state_dict)
    for k in r0.state_dict():
        if not torch.equal(r0.state_dict()[k], r1.state_dict()[k]):
            raise AssertionError(f"teacher weight mismatch at {k}")
    o = np.asarray(observations, np.float32).copy()
    o0 = torch.as_tensor(o)
    o1 = torch.as_tensor(o.copy())
    # R1 sees live posteriors where R0 sees zeros; with the treatment weights zeroed the
    # deterministic actions must still agree exactly.
    o1[:, TREATMENT_SLICE] = torch.as_tensor(
        np.tile(np.array([0.2, 0.3, 0.5, 0.25, 0.35, 0.40], np.float32), (len(o), 1)))
    a0, _, _ = r0.sample(o0, deterministic=True)
    a1, _, _ = r1.sample(o1, deterministic=True)
    if not torch.equal(a0, a1):
        raise AssertionError(
            f"step-0 actions differ; max |diff| = {float((a0 - a1).abs().max()):.3e}")
    return True
