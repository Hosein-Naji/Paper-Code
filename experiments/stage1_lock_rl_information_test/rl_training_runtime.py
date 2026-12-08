"""User-launched SAC training runtime. Importing this module loads Torch."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from experiments.stage1_lock_rl_information_test.information_runtime import InformationEnv
from src.rl.four_cell_v2_actor import DirectSimplexExposureActor
from src.rl.four_cell_v2_sac import FourCellV2SAC, SACConfig

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "stage1_lock_rl_information_test"
RUNS = OUT / "rl_runs"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(value, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch(value, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp); os.replace(tmp, path)


def frozen_sac(registry: dict, seed: int) -> SACConfig:
    r = registry["hyperparameters"]
    return SACConfig(obs_dim=49, sleeves=13, hidden=tuple(r["hidden"]), gamma=r["gamma"],
                     tau=r["tau"], actor_lr=r["actor_lr"], critic_lr=r["critic_lr"],
                     alpha_lr=r["alpha_lr"], alpha_mode=r["alpha_mode"], init_alpha=r["init_alpha"],
                     target_entropy=r["target_entropy"], alpha_min=r["alpha_min"], alpha_max=r["alpha_max"],
                     batch_size=r["batch_size"], buffer_capacity=r["replay_capacity"],
                     learning_starts=r["learning_starts"], updates_per_env_step=r["updates_per_environment_step"],
                     max_gradient_steps=r["max_gradient_steps"], validation_interval=r["validation_interval"],
                     early_stop_from=r["early_stop_armed_at"], patience=r["patience"], seed=int(seed))


def _gmv(cov: np.ndarray, caps: np.ndarray) -> np.ndarray:
    scale = max(float(np.diag(cov).mean()), 1e-18)
    x0 = np.minimum(np.full(len(caps), 1 / len(caps)), caps); x0 /= x0.sum()
    res = minimize(lambda w: float(w @ (cov / scale) @ w), x0, method="SLSQP",
                   bounds=list(zip(np.zeros(len(caps)), caps)),
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   options={"ftol": 1e-12, "maxiter": 1500})
    if not res.success:
        raise RuntimeError(f"teacher GMV failed: {res.message}")
    w = np.clip(res.x, 0, caps); return w / w.sum()


def teacher_dataset(panel: dict):
    learning = panel["learning_decisions"]
    last_day = int(panel["ends"][learning[-1]])
    cov = LedoitWolf().fit(panel["returns"][:last_day]).covariance_
    weights = _gmv(cov, np.r_[np.full(12, 0.20), 1.0])
    vol = np.sqrt(max(float(weights @ cov @ weights) * 252, 1e-18))
    exposure = float(np.clip(0.10 / vol, 0, 1))
    env = InformationEnv(panel, "R0_BASE", seed=0, partition="learning", episode_decisions=10**9)
    obs = env.reset(start=0); observations = []
    while True:
        observations.append(obs.copy())
        obs, _, done, truncated, _ = env.step(np.r_[weights, exposure])
        if done or truncated:
            break
    w = np.clip(weights, 1e-3, None); w /= w.sum()
    latent_w = np.log(w[:-1]) - np.log(w[-1])
    e = np.clip(exposure, 1e-4, 1 - 1e-4); latent_e = np.log(e / (1 - e))
    latent = np.tile(np.r_[latent_w, latent_e], (len(observations), 1)).astype(np.float32)
    return np.asarray(observations, np.float32), latent, weights, exposure


def prepare_teacher(panel: dict, registry: dict, lock_sha: str, resume: bool) -> Path:
    path = OUT / "teacher" / "U1_common_teacher.pt"
    meta_path = path.with_name("U1_common_teacher_metric.json")
    if path.exists() or meta_path.exists():
        if not resume or not (path.exists() and meta_path.exists()):
            raise ValueError("teacher artifact exists or is incomplete; use --resume only after inspection")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta.get("lock_sha256") != lock_sha or meta.get("panel_signature") != panel["signature"]
                or meta.get("teacher_sha256") != digest(path) or meta.get("obs_dim") != 49
                or meta.get("action_dim") != 14):
            raise ValueError("teacher integrity/configuration mismatch")
        return path
    torch.manual_seed(0); np.random.seed(0)
    observations, latent, exact_weights, exact_exposure = teacher_dataset(panel)
    cut = int(len(observations) * 0.82)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = DirectSimplexExposureActor(49, 13, (128, 128)).to(device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=1e-3, weight_decay=1e-4)
    of = torch.as_tensor(observations[:cut], device=device); zf = torch.as_tensor(latent[:cut], device=device)
    ot = torch.as_tensor(observations[cut:], device=device); zt = torch.as_tensor(latent[cut:], device=device)
    best, state, epoch_best, bad = np.inf, None, 0, 0
    for epoch in range(800):
        actor.train(); mean, _ = actor.distribution(of); loss = nn.functional.mse_loss(mean, zf)
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        actor.eval()
        with torch.no_grad():
            mean_tail, _ = actor.distribution(ot); tail = float(nn.functional.mse_loss(mean_tail, zt))
        if tail < best - 1e-9:
            best, epoch_best, bad = tail, epoch, 0
            state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        else:
            bad += 1
            if bad >= 40:
                break
    if state is None:
        raise RuntimeError("teacher fit selected no state")
    actor.load_state_dict(state)
    first = next(layer for layer in actor.trunk if isinstance(layer, nn.Linear))
    with torch.no_grad():
        first.weight[:, 17:35].zero_()
    if torch.count_nonzero(first.weight[:, 17:35]).item() != 0:
        raise AssertionError("teacher X/z input weights are not zero")
    state = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
    atomic_torch(state, path)
    atomic_json({"schema": "rl_information_common_teacher/v1", "lock_sha256": lock_sha,
                 "panel_signature": panel["signature"], "obs_dim": 49, "action_dim": 14,
                 "sleeves": 13, "n_samples": len(observations), "n_fit": cut,
                 "n_tail": len(observations) - cut, "best_epoch": epoch_best,
                 "tail_mse": best, "seed": 0, "hidden": [128, 128],
                 "X_z_first_layer_weights_zero": True,
                 "exact_teacher_weights": exact_weights.tolist(),
                 "exact_teacher_exposure": exact_exposure,
                 "teacher_sha256": digest(path)}, meta_path)
    return path


def agent_state(agent):
    b = agent.buffer
    return {"actor": agent.actor.state_dict(), "q1": agent.q1.state_dict(), "q2": agent.q2.state_dict(),
            "t1": agent.t1.state_dict(), "t2": agent.t2.state_dict(),
            "actor_opt": agent.actor_opt.state_dict(), "critic_opt": agent.critic_opt.state_dict(),
            "log_alpha": agent.log_alpha.detach(), "alpha_opt": agent.alpha_opt.state_dict(),
            "gradient_steps": agent.gradient_steps,
            "buffer": {k: getattr(b, k) for k in ("obs", "act", "rew", "obs2", "done", "trunc")} |
                      {"ptr": b.ptr, "size": b.size},
            "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_agent(agent, saved):
    for name in ("actor", "q1", "q2", "t1", "t2"):
        getattr(agent, name).load_state_dict(saved[name])
    agent.actor_opt.load_state_dict(saved["actor_opt"]); agent.critic_opt.load_state_dict(saved["critic_opt"])
    agent.log_alpha.data.copy_(saved["log_alpha"].to(agent.device)); agent.alpha_opt.load_state_dict(saved["alpha_opt"])
    agent.gradient_steps = int(saved["gradient_steps"])
    for key in ("obs", "act", "rew", "obs2", "done", "trunc"):
        getattr(agent.buffer, key)[:] = saved["buffer"][key]
    agent.buffer.ptr, agent.buffer.size = int(saved["buffer"]["ptr"]), int(saved["buffer"]["size"])
    np.random.set_state(saved["numpy_rng"]); torch.set_rng_state(saved["torch_rng"].cpu())
    if torch.cuda.is_available() and saved["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all(saved["cuda_rng"])


def env_state(env):
    return {"prev_w": env.prev_w, "prev_e": env.prev_e, "ptr": env.ptr,
            "offset": env.offset, "span": env.span, "rng": env.rng.bit_generator.state}


def restore_env(env, saved):
    env.prev_w = np.asarray(saved["prev_w"]); env.prev_e = float(saved["prev_e"])
    env.ptr, env.offset, env.span = int(saved["ptr"]), int(saved["offset"]), int(saved["span"])
    env.rng.bit_generator.state = saved["rng"]


def metric_values(result: dict) -> dict:
    r, rf = result["daily_net_returns"], result["daily_rf"]
    excess = r - rf; log = np.log1p(r); years = len(r) / 252
    wealth = np.exp(np.cumsum(log)); peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    dd = wealth / peak - 1; q = np.quantile(r, 0.05)
    ddev = np.sqrt(np.mean(np.square(np.minimum(excess, 0)))) * np.sqrt(252)
    actions = result["actions"]; comp, exposure = actions[:, :13], actions[:, -1]
    effective = comp * exposure[:, None]
    return {"risk_free_excess_sharpe": float(excess.mean() / excess.std(ddof=1) * np.sqrt(252)),
            "sortino": float(excess.mean() * 252 / ddev),
            "cagr": float(np.exp(log.sum() / years) - 1),
            "annualized_return": float(r.mean() * 252),
            "annualized_volatility": float(r.std(ddof=1) * np.sqrt(252)),
            "maximum_drawdown": float(dd.min()), "cvar_5pct": float(r[r <= q].mean()),
            "downside_deviation": float(ddev),
            "annualized_turnover": float(result["turnovers"].sum() / years),
            "transaction_cost_drag": float(result["daily_costs"].sum()),
            "average_vustx_allocation": float(effective[:, 12].mean()),
            "average_cash_allocation": float((1 - exposure).mean()),
            "weight_hhi": float(np.square(effective).sum(axis=1).mean()),
            "average_risky_exposure": float(exposure.mean()),
            "terminal_wealth": float(wealth[-1])}


def save_result(result: dict, panel: dict, run_dir: Path):
    daily = pd.DataFrame({"date": result["daily_dates"], "net_return": result["daily_net_returns"],
                          "gross_return": result["daily_gross_returns"], "risk_free_return": result["daily_rf"],
                          "transaction_cost": result["daily_costs"]})
    daily.to_parquet(run_dir / "daily_path.parquet", index=False)
    rows = result["decision_rows"]
    weekly = pd.DataFrame({"signal_date": panel["signals"][rows], "execution_date": panel["executions"][rows],
                           "turnover": result["turnovers"], "exposure": result["actions"][:, -1],
                           "cash_weight": 1 - result["actions"][:, -1], "z_t": panel["z"][rows, 0]})
    for j, sleeve in enumerate(panel["sleeves"]):
        weekly[f"composition_{sleeve}"] = result["actions"][:, j]
        weekly[f"effective_weight_{sleeve}"] = result["actions"][:, j] * result["actions"][:, -1]
    weekly.to_parquet(run_dir / "weekly_actions.parquet", index=False)


def save_local_z_sensitivity(agent, panel: dict, arm: str, seed: int, run_dir: Path):
    env = InformationEnv(panel, arm, seed=seed, partition="validation", episode_decisions=10**9,
                         cost_rate=0.001, reward_gamma=5.0)
    obs = env.reset(start=0); rows = []
    while True:
        actual = agent.act(obs, deterministic=True)
        counterfactual_obs = obs.copy(); counterfactual_obs[34] = 0.0
        counterfactual = agent.act(counterfactual_obs, deterministic=True)
        row = env.decision_ids[env.offset + env.ptr]
        actual_effective = actual[:13] * actual[-1]
        cf_effective = counterfactual[:13] * counterfactual[-1]
        rows.append({"signal_date": panel["signals"][row], "execution_date": panel["executions"][row],
                     "z_t": float(panel["z"][row, 0]),
                     "effective_weight_L1_actual_minus_z_zero": float(np.abs(actual_effective - cf_effective).sum()),
                     "exposure_actual_minus_z_zero": float(actual[-1] - counterfactual[-1]),
                     "vustx_actual_minus_z_zero": float(actual_effective[12] - cf_effective[12])})
        obs, _, done, truncated, _ = env.step(actual)
        if done or truncated:
            break
    pd.DataFrame(rows).to_parquet(run_dir / "z_sensitivity.parquet", index=False)


def train_one(panel: dict, registry: dict, lock_sha: str, teacher_path: Path,
              arm: str, seed: int, resume: bool):
    torch.use_deterministic_algorithms(True)
    run_dir = RUNS / f"{arm}__seed{seed}"
    complete_path = run_dir / "run_complete.json"
    if run_dir.exists() and any(run_dir.iterdir()) and not resume:
        raise ValueError(f"run directory exists; refuse overwrite: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    if resume and complete_path.exists():
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        expected = {"actor_sha256": "best_actor.pt", "metric_sha256": "metric.json",
                    "daily_path_sha256": "daily_path.parquet", "weekly_actions_sha256": "weekly_actions.parquet"}
        expected.update({"z_sensitivity_sha256": "z_sensitivity.parquet",
                         "checkpoint_validation_metrics_sha256": "checkpoint_validation_metrics.csv"})
        if (complete.get("status") != "complete" or complete.get("lock_sha256") != lock_sha
                or complete.get("panel_signature") != panel["signature"] or complete.get("obs_dim") != 49
                or complete.get("action_dim") != 14 or any(
                    not (run_dir / name).exists() or complete.get(key) != digest(run_dir / name)
                    for key, name in expected.items())):
            raise ValueError(f"completed-run integrity failure: {run_dir.name}")
        return run_dir.name, "skipped_verified_complete"
    cfg = frozen_sac(registry, seed)
    run_hash = hashlib.sha256((lock_sha + panel["signature"] + json.dumps(dataclasses.asdict(cfg), sort_keys=True)
                              + arm + str(seed)).encode()).hexdigest()
    agent = FourCellV2SAC(cfg)
    agent.load_actor(torch.load(teacher_path, map_location=agent.device, weights_only=True))
    env = InformationEnv(panel, arm, seed=seed, partition="learning", episode_decisions=52,
                         cost_rate=0.001, reward_gamma=5.0)
    obs = env.reset(); loop = {"env_steps": 0, "best_log_wealth": -float("inf"), "best_step": 0,
                               "best_state": None, "bad": 0, "stopped_at": None, "history": [],
                               "elapsed": 0.0, "updates": 0, "actor_loss": 0.0,
                               "critic_loss": 0.0, "entropy": 0.0, "alpha_loss": 0.0}
    checkpoint = run_dir / "latest_checkpoint.pt"
    if resume and checkpoint.exists():
        saved = torch.load(checkpoint, map_location=agent.device, weights_only=False)
        if (saved.get("schema") != "rl_information_checkpoint/v1" or saved.get("run_hash") != run_hash
                or saved.get("lock_sha256") != lock_sha or saved.get("panel_signature") != panel["signature"]
                or saved.get("arm") != arm or saved.get("seed") != seed
                or saved.get("obs_dim") != 49 or saved.get("action_dim") != 14
                or saved.get("sac") != dataclasses.asdict(cfg)):
            raise ValueError("checkpoint is foreign, U0-incompatible, or configuration-mismatched")
        restore_agent(agent, saved["agent"]); restore_env(env, saved["env"])
        obs, loop = saved["obs"], saved["loop"]
    atomic_json({"schema": "rl_information_resolved/v1", "lock_sha256": lock_sha,
                 "run_hash": run_hash, "panel_signature": panel["signature"], "arm": arm, "seed": seed,
                 "obs_dim": 49, "action_dim": 14, "sleeves": panel["sleeves"],
                 "sac": dataclasses.asdict(cfg), "teacher_sha256": digest(teacher_path),
                 "device": "cuda" if torch.cuda.is_available() else "cpu",
                 "training_from_scratch_for_U1": True}, run_dir / "resolved_config.json")
    started = time.perf_counter()
    while agent.gradient_steps < cfg.max_gradient_steps and loop["stopped_at"] is None:
        action = agent.act(obs)
        nxt, reward, done, truncated, _ = env.step(action)
        agent.buffer.add(obs, action, reward, nxt, done, truncated)
        loop["env_steps"] += 1; obs = env.reset() if (done or truncated) else nxt
        if agent.buffer.size < cfg.learning_starts:
            continue
        stats = agent.update(); loop["updates"] += 1
        loop["actor_loss"] += stats["actor_loss"]; loop["critic_loss"] += stats["critic_loss"]
        loop["entropy"] += stats["realized_entropy"]; loop["alpha_loss"] += stats["alpha_loss"]
        if stats["alpha_at_clamp"]:
            raise RuntimeError("alpha reached fail-closed clamp")
        if agent.gradient_steps % cfg.validation_interval:
            continue
        selection = InformationEnv(panel, arm, seed=seed, partition="selection", episode_decisions=10**9,
                                   cost_rate=0.001, reward_gamma=5.0).evaluate_policy(agent.deterministic_action_fn())
        score = selection["log_wealth"]
        loop["history"].append({"step": agent.gradient_steps, "training_tail_log_wealth": score})
        if score > loop["best_log_wealth"] + 1e-12:
            loop["best_log_wealth"] = score; loop["best_step"] = agent.gradient_steps; loop["bad"] = 0
            loop["best_state"] = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}
            atomic_torch(loop["best_state"], run_dir / "best_actor.pt")
        elif agent.gradient_steps >= cfg.early_stop_from:
            loop["bad"] += 1
            if loop["bad"] >= cfg.patience:
                loop["stopped_at"] = agent.gradient_steps
        atomic_torch({k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()},
                     run_dir / "checkpoint_actors" / f"actor_step_{agent.gradient_steps:06d}.pt")
        loop["elapsed"] += time.perf_counter() - started
        atomic_torch({"schema": "rl_information_checkpoint/v1", "run_hash": run_hash,
                      "lock_sha256": lock_sha, "panel_signature": panel["signature"],
                      "arm": arm, "seed": seed, "obs_dim": 49, "action_dim": 14,
                      "sac": dataclasses.asdict(cfg), "agent": agent_state(agent),
                      "env": env_state(env), "obs": np.asarray(obs), "loop": loop}, checkpoint)
        started = time.perf_counter()
    loop["elapsed"] += time.perf_counter() - started
    if loop["best_state"] is None:
        raise RuntimeError("no training-tail checkpoint selected")
    agent.actor.load_state_dict(loop["best_state"])
    atomic_torch(loop["best_state"], run_dir / "best_actor.pt")
    final = InformationEnv(panel, arm, seed=seed, partition="validation", episode_decisions=10**9,
                           cost_rate=0.001, reward_gamma=5.0).evaluate_policy(agent.deterministic_action_fn())
    save_result(final, panel, run_dir)
    save_local_z_sensitivity(agent, panel, arm, seed, run_dir)
    checkpoint_rows = []
    selected_actions = final["actions"]
    for actor_path in sorted((run_dir / "checkpoint_actors").glob("actor_step_*.pt")):
        step = int(actor_path.stem.rsplit("_", 1)[1])
        agent.actor.load_state_dict(torch.load(actor_path, map_location=agent.device, weights_only=True))
        evaluated = InformationEnv(panel, arm, seed=seed, partition="validation", episode_decisions=10**9,
                                   cost_rate=0.001, reward_gamma=5.0).evaluate_policy(agent.deterministic_action_fn())
        effective = evaluated["actions"][:, :13] * evaluated["actions"][:, -1, None]
        selected_effective = selected_actions[:, :13] * selected_actions[:, -1, None]
        checkpoint_rows.append({"checkpoint_step": step, "is_selected": step == loop["best_step"],
                                "mean_effective_action_L1_vs_selected": float(np.abs(effective - selected_effective).sum(axis=1).mean()),
                                **metric_values(evaluated)})
    pd.DataFrame(checkpoint_rows).to_csv(run_dir / "checkpoint_validation_metrics.csv", index=False)
    metric = {"schema": "rl_information_metric/v1", "arm": arm, "seed": seed,
              "lock_sha256": lock_sha, "panel_signature": panel["signature"],
              "gradient_steps": agent.gradient_steps, "best_step": loop["best_step"],
              "stopped_at": loop["stopped_at"], "elapsed_seconds": loop["elapsed"],
              "history": loop["history"], **metric_values(final)}
    atomic_json(metric, run_dir / "metric.json")
    complete = {"status": "complete", "arm": arm, "seed": seed, "lock_sha256": lock_sha,
                "panel_signature": panel["signature"], "obs_dim": 49, "action_dim": 14,
                "actor_sha256": digest(run_dir / "best_actor.pt"),
                "metric_sha256": digest(run_dir / "metric.json"),
                "daily_path_sha256": digest(run_dir / "daily_path.parquet"),
                "weekly_actions_sha256": digest(run_dir / "weekly_actions.parquet"),
                "z_sensitivity_sha256": digest(run_dir / "z_sensitivity.parquet"),
                "checkpoint_validation_metrics_sha256": digest(run_dir / "checkpoint_validation_metrics.csv")}
    atomic_json(complete, complete_path)
    return run_dir.name, "complete"
