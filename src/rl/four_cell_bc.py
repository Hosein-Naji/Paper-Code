"""One shared C0 behavior-cloning initialization for R0 and R1."""
import json
import os

import numpy as np
import torch

from .agent import SleeveActor
from .bc import _fit_clone, _split, clip_targets
from .four_cell_config import FREEZE, architecture
from .four_cell_env import BASE_DIM, OBS_DIM, FourCellPortfolioEnv
from .four_cell_panel import four_cell_panel_signature
from .sleeve_rules import ew_sleeve_weights, matched_leverage_fn, sleeve_calibration


def collect_shared_c0_trajectory(panel):
    """Collect full-train C0 actions with the final three observation channels fixed at zero."""
    env = FourCellPortfolioEnv(panel, "train", "R0", seed=0, episode_length_weeks=10 ** 9)
    teacher = matched_leverage_fn("none", sleeve_calibration(panel))
    obs = env.reset(); done = False
    O, A, B = [], [], []
    while not done:
        day = env.weeks[env.week_ptr][0]
        assert np.count_nonzero(obs[BASE_DIM:]) == 0
        w = ew_sleeve_weights(panel, day, env.members)
        L = float(teacher(panel, day))
        action = np.concatenate([w, [L]]).astype(np.float32)
        O.append(obs.copy()); A.append(action); B.append(env.current_bt)
        obs, _, done, _ = env.step(action)
    O = np.asarray(O, np.float32)
    assert O.shape[1] == OBS_DIM and np.count_nonzero(O[:, BASE_DIM:]) == 0
    return O, np.asarray(A, np.float32), np.asarray(B, np.float32).reshape(-1, 1)


def zero_posterior_input_weights(actor):
    with torch.no_grad():
        actor.net[0].weight[:, BASE_DIM:OBS_DIM].zero_()
    assert torch.count_nonzero(actor.net[0].weight[:, BASE_DIM:OBS_DIM]).item() == 0


@torch.no_grad()
def assert_shared_actor_initialization(state_dict, observations, baselines, device=None):
    """Instantiate the two arms independently and prove identical weights/actions at zero posterior."""
    device = device or torch.device("cpu")
    actor_hidden, _ = architecture()
    r0 = SleeveActor(OBS_DIM, score_temperature=float(FREEZE["rl"]["score_temperature"]),
                     hidden_dims=actor_hidden).to(device)
    r1 = SleeveActor(OBS_DIM, score_temperature=float(FREEZE["rl"]["score_temperature"]),
                     hidden_dims=actor_hidden).to(device)
    r0.load_state_dict(state_dict); r1.load_state_dict(state_dict)
    for key in r0.state_dict():
        assert torch.equal(r0.state_dict()[key], r1.state_dict()[key]), f"teacher weight mismatch: {key}"
    O = np.asarray(observations, np.float32).copy()
    O[:, BASE_DIM:] = 0.0
    B = np.asarray(baselines, np.float32).reshape(-1, 1)
    ot = torch.tensor(O, device=device); bt = torch.tensor(B, device=device)
    a0 = r0.act_deterministic(ot, bt)
    a1 = r1.act_deterministic(ot, bt)
    if not torch.equal(a0, a1):
        raise AssertionError(f"R0_action != R1_action at shared zero-posterior initialization; "
                             f"max diff={float((a0-a1).abs().max()):.3e}")
    return True


def train_shared_c0_clone(panel, out_path, device=None, smoke=False):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor_hidden, _ = architecture()
    O, A_raw, B = collect_shared_c0_trajectory(panel)
    A, n_clipped = clip_targets(A_raw, B)
    Of, Af, Bf, Ot, At, Bt = _split(O, A, B, tail_frac=float(FREEZE["teacher"]["train_tail_fraction"]))
    max_epochs, patience = ((25, 5) if smoke else (800, 40))
    actor, tail_rmse, best_epoch = _fit_clone(
        Of, Af, Bf, Ot, At, Bt, OBS_DIM, device,
        float(FREEZE["teacher"]["weight_decay"]),
        score_temperature=float(FREEZE["rl"]["score_temperature"]),
        max_epochs=max_epochs, patience=patience, seed=0, actor_hidden_dims=actor_hidden,
    )
    zero_posterior_input_weights(actor)
    state = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
    assert_shared_actor_initialization(state, O[:min(64, len(O))], B[:min(64, len(B))])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp"; torch.save(state, tmp); os.replace(tmp, out_path)
    metric = {
        "schema": "four_cell_bc/v1", "teacher": "C0_VolTarget", "shared_between": ["R0", "R1"],
        "obs_dim": OBS_DIM, "actor_hidden": list(actor_hidden), "n_samples": int(len(O)),
        "n_fit": int(len(Of)), "n_tail": int(len(Ot)), "n_targets_clipped": int(n_clipped),
        "train_tail_leverage_rmse": float(tail_rmse), "best_epoch": int(best_epoch),
        "smoke": bool(smoke), "posterior_columns_zero_in_training": True,
        "posterior_input_weights_zero": True, "step0_action_parity": True,
        "panel_signature": four_cell_panel_signature(panel),
    }
    metric_path = os.path.splitext(out_path)[0] + "_metric.json"
    with open(metric_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(metric, f, indent=2)
    os.replace(metric_path + ".tmp", metric_path)
    return out_path, metric
