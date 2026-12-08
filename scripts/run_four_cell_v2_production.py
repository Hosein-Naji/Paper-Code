"""Serial, freeze-validated Generation-3 R0/R1 production launcher.

No hyperparameter, cell, seed, teacher, data-window, or output-root overrides are exposed.
Checkpoints are atomic and ``--resume`` restores the full optimizer/replay/RNG/environment state.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import os
import multiprocessing
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch

import numpy as np

from src.rl.four_cell_v2_env import FourCellV2Env
from src.rl.four_cell_v2_freeze import DEFAULT_FREEZE, validate_freeze
from src.rl.four_cell_v2_sac import FourCellV2SAC, SACConfig


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=str),
                         encoding="utf-8")
    os.replace(temporary, path)


def make_sac_config(freeze, seed):
    rl, training = freeze["rl"], freeze["training"]
    return SACConfig(
        obs_dim=rl["obs_dim"], sleeves=rl["sleeves"], hidden=tuple(rl["hidden"]),
        gamma=rl["gamma"], tau=rl["tau"], actor_lr=rl["actor_lr"],
        critic_lr=rl["critic_lr"], alpha_lr=rl["alpha_lr"],
        alpha_mode=rl["alpha_mode"], init_alpha=rl["init_alpha"],
        target_entropy=rl["target_entropy"], alpha_min=rl["alpha_min"],
        alpha_max=rl["alpha_max"], batch_size=rl["batch_size"],
        buffer_capacity=rl["replay_capacity"], learning_starts=rl["learning_starts"],
        updates_per_env_step=rl["updates_per_env_step"],
        max_gradient_steps=training["max_gradient_steps"],
        validation_interval=training["validation_interval"],
        early_stop_from=training["early_stop_armed_at"], patience=training["patience"],
        seed=int(seed),
    )


def evaluate(agent, panel, cell, seed):
    env = FourCellV2Env(panel, cell, seed=seed, partition="validation")
    return env.evaluate_policy(agent.deterministic_action_fn())


def empty_diagnostics(init_alpha):
    return {
        "updates": 0, "actor_loss_sum": 0.0, "critic_loss_sum": 0.0,
        "alpha_loss_sum": 0.0, "entropy_sum": 0.0, "alpha_start": float(init_alpha),
        "alpha_reached_clamp": False, "actions": 0, "exposure_saturated": 0,
        "minimum_sleeve_weight": 1.0, "effective_assets_sum": 0.0,
        "minimum_effective_assets": float("inf"),
    }


def update_diagnostics(diag, update=None, action=None):
    if update is not None:
        diag["updates"] += 1
        diag["actor_loss_sum"] += update["actor_loss"]
        diag["critic_loss_sum"] += update["critic_loss"]
        diag["alpha_loss_sum"] += update["alpha_loss"]
        diag["entropy_sum"] += update["realized_entropy"]
        diag["alpha_reached_clamp"] |= update["alpha_at_clamp"]
    if action is not None:
        value = np.asarray(action, dtype=np.float64)
        weights, exposure = value[:-1], float(value[-1])
        effective = float(1.0 / np.square(weights).sum())
        diag["actions"] += 1
        diag["exposure_saturated"] += int(exposure <= 0.01 or exposure >= 0.99)
        diag["minimum_sleeve_weight"] = min(diag["minimum_sleeve_weight"], float(weights.min()))
        diag["effective_assets_sum"] += effective
        diag["minimum_effective_assets"] = min(diag["minimum_effective_assets"], effective)


def agent_checkpoint(agent):
    buffer = agent.buffer
    return {
        "actor": agent.actor.state_dict(), "q1": agent.q1.state_dict(),
        "q2": agent.q2.state_dict(), "t1": agent.t1.state_dict(), "t2": agent.t2.state_dict(),
        "actor_opt": agent.actor_opt.state_dict(), "critic_opt": agent.critic_opt.state_dict(),
        "log_alpha": agent.log_alpha.detach(), "alpha_opt": agent.alpha_opt.state_dict(),
        "gradient_steps": agent.gradient_steps,
        "buffer": {
            "obs": buffer.obs, "act": buffer.act, "rew": buffer.rew, "obs2": buffer.obs2,
            "done": buffer.done, "trunc": buffer.trunc, "ptr": buffer.ptr, "size": buffer.size,
        },
        "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_agent(agent, saved):
    for name in ("actor", "q1", "q2", "t1", "t2"):
        getattr(agent, name).load_state_dict(saved[name])
    agent.actor_opt.load_state_dict(saved["actor_opt"])
    agent.critic_opt.load_state_dict(saved["critic_opt"])
    agent.log_alpha.data.copy_(saved["log_alpha"].to(agent.device))
    agent.alpha_opt.load_state_dict(saved["alpha_opt"])
    agent.gradient_steps = int(saved["gradient_steps"])
    for name in ("obs", "act", "rew", "obs2", "done", "trunc"):
        getattr(agent.buffer, name)[:] = saved["buffer"][name]
    agent.buffer.ptr = int(saved["buffer"]["ptr"])
    agent.buffer.size = int(saved["buffer"]["size"])
    np.random.set_state(saved["numpy_rng"])
    torch.set_rng_state(saved["torch_rng"].cpu())
    if torch.cuda.is_available() and saved["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all(saved["cuda_rng"])


def environment_checkpoint(env):
    return {
        "prev_w": env.prev_w, "prev_e": env.prev_e, "ptr": env.ptr,
        "offset": env.offset, "span": env.span, "rng_state": env.rng.bit_generator.state,
    }


def restore_environment(env, saved):
    env.prev_w = np.asarray(saved["prev_w"], dtype=np.float64)
    env.prev_e = float(saved["prev_e"])
    env.ptr = int(saved["ptr"])
    env.offset = int(saved["offset"])
    env.span = int(saved["span"])
    env.rng.bit_generator.state = saved["rng_state"]


def save_loop_checkpoint(path, freeze_sha, cell, seed, cfg, agent, env, obs, loop):
    payload = {
        "schema": "four_cell_v2_training_checkpoint/v1",
        "freeze_sha256": freeze_sha, "cell": cell, "seed": int(seed),
        "sac_config": dataclasses.asdict(cfg), "agent": agent_checkpoint(agent),
        "environment": environment_checkpoint(env), "observation": np.asarray(obs),
        "loop": loop,
    }
    atomic_torch_save(payload, path)


def load_loop_checkpoint(path, freeze_sha, cell, seed, cfg, agent, env):
    saved = torch.load(path, map_location=agent.device, weights_only=False)
    if saved.get("schema") != "four_cell_v2_training_checkpoint/v1":
        raise ValueError("unexpected checkpoint schema")
    if (saved["freeze_sha256"] != freeze_sha or saved["cell"] != cell
            or int(saved["seed"]) != int(seed)
            or saved["sac_config"] != dataclasses.asdict(cfg)):
        raise ValueError("checkpoint does not match the frozen run")
    restore_agent(agent, saved["agent"])
    restore_environment(env, saved["environment"])
    return np.asarray(saved["observation"], dtype=np.float32), saved["loop"]


def train_run(panel, freeze, freeze_sha, cell, seed, teacher_state, run_dir, resume):
    cfg = make_sac_config(freeze, seed)
    agent = FourCellV2SAC(cfg, device=None)
    agent.load_actor(teacher_state)
    env = FourCellV2Env(panel, cell, seed=seed, partition="train")
    obs = env.reset()
    checkpoint_path = run_dir / "latest_checkpoint.pt"
    loop = {
        "env_steps": 0, "history": [], "best_log_wealth": -float("inf"),
        "best_step": 0, "best_state": None, "bad_validations": 0,
        "stopped_at": None, "elapsed_before_resume_s": 0.0,
        "diagnostics": empty_diagnostics(cfg.init_alpha),
    }
    if resume and checkpoint_path.exists():
        obs, loop = load_loop_checkpoint(
            checkpoint_path, freeze_sha, cell, seed, cfg, agent, env)
        print(f"    resumed at gradient step {agent.gradient_steps}", flush=True)

    started = time.perf_counter()
    while agent.gradient_steps < cfg.max_gradient_steps and loop["stopped_at"] is None:
        if agent.buffer.size < cfg.learning_starts:
            action, _, _ = agent.actor.sample(
                torch.as_tensor(obs, device=agent.device).unsqueeze(0))
            action = action.squeeze(0).detach().cpu().numpy()
        else:
            action = agent.act(obs)
        update_diagnostics(loop["diagnostics"], action=action)
        nxt, reward, done, truncated, _ = env.step(action)
        agent.buffer.add(obs, action, reward, nxt, done, truncated)
        loop["env_steps"] += 1
        obs = env.reset() if (done or truncated) else nxt
        if agent.buffer.size < cfg.learning_starts:
            continue

        stats = agent.update()
        update_diagnostics(loop["diagnostics"], update=stats)
        if stats["critic_target_gamma"] != 1.0:
            raise RuntimeError("critic target gamma drift")
        if stats["alpha_at_clamp"]:
            raise RuntimeError("alpha reached a fail-closed clamp")
        if agent.gradient_steps % cfg.validation_interval != 0:
            continue

        validation = evaluate(agent, panel, cell, seed)
        if not all(np.isfinite(x).all() for x in (
                validation["daily_net_returns"], validation["rewards"], validation["actions"])):
            raise FloatingPointError("non-finite validation quantity")
        record = {"step": agent.gradient_steps, "log_wealth": validation["log_wealth"],
                  "mean_exposure": validation["mean_exposure"]}
        loop["history"].append(record)
        improved = validation["log_wealth"] > loop["best_log_wealth"] + 1e-12
        if improved:
            loop["best_log_wealth"] = validation["log_wealth"]
            loop["best_step"] = agent.gradient_steps
            loop["best_state"] = {k: v.detach().cpu().clone()
                                  for k, v in agent.actor.state_dict().items()}
            loop["bad_validations"] = 0
            atomic_torch_save(loop["best_state"], run_dir / "best_actor.pt")
        elif agent.gradient_steps >= cfg.early_stop_from:
            loop["bad_validations"] += 1
            if loop["bad_validations"] >= cfg.patience:
                loop["stopped_at"] = agent.gradient_steps
        loop["elapsed_before_resume_s"] += time.perf_counter() - started
        save_loop_checkpoint(
            checkpoint_path, freeze_sha, cell, seed, cfg, agent, env, obs, loop)
        print(f"    step {agent.gradient_steps}: validation log-wealth "
              f"{validation['log_wealth']:.6f}; best {loop['best_step']}", flush=True)
        started = time.perf_counter()

    loop["elapsed_before_resume_s"] += time.perf_counter() - started
    if loop["best_state"] is None:
        raise RuntimeError("no validation checkpoint was selected")
    agent.actor.load_state_dict(loop["best_state"])
    atomic_torch_save(loop["best_state"], run_dir / "best_actor.pt")
    final = evaluate(agent, panel, cell, seed)
    if (final["exposure_saturation_fraction"] > 0.95
            or final["minimum_effective_assets"] < 1.25):
        raise RuntimeError("selected policy has severe action collapse")

    diagnostics = loop["diagnostics"]
    n_updates, n_actions = diagnostics["updates"], diagnostics["actions"]
    metric = {
        "schema": "four_cell_v2_production_metric/v1",
        "freeze_sha256": freeze_sha, "cell": cell, "seed": int(seed),
        "gradient_steps": agent.gradient_steps, "environment_steps": loop["env_steps"],
        "stopped_at": loop["stopped_at"], "best_step": loop["best_step"],
        "best_validation_log_wealth": loop["best_log_wealth"],
        "selected_validation_log_wealth": final["log_wealth"],
        "elapsed_s": loop["elapsed_before_resume_s"],
        "seconds_per_1000_updates": loop["elapsed_before_resume_s"] / n_updates * 1000,
        "alpha_start": diagnostics["alpha_start"], "alpha_finish": float(agent.alpha),
        "alpha_reached_clamp": diagnostics["alpha_reached_clamp"],
        "realized_entropy_mean": diagnostics["entropy_sum"] / n_updates,
        "actor_loss_mean": diagnostics["actor_loss_sum"] / n_updates,
        "critic_loss_mean": diagnostics["critic_loss_sum"] / n_updates,
        "alpha_loss_mean": diagnostics["alpha_loss_sum"] / n_updates,
        "training_exposure_saturation_fraction": diagnostics["exposure_saturated"] / n_actions,
        "training_minimum_sleeve_weight": diagnostics["minimum_sleeve_weight"],
        "training_mean_effective_assets": diagnostics["effective_assets_sum"] / n_actions,
        "training_minimum_effective_assets": diagnostics["minimum_effective_assets"],
        "selected_exposure_saturation_fraction": final["exposure_saturation_fraction"],
        "selected_minimum_sleeve_weight": final["minimum_sleeve_weight"],
        "selected_mean_effective_assets": final["mean_effective_assets"],
        "selected_minimum_effective_assets": final["minimum_effective_assets"],
        "history": loop["history"],
    }
    atomic_json(metric, run_dir / "metric.json")
    actor_path = run_dir / "best_actor.pt"
    complete = {"status": "complete", "cell": cell, "seed": int(seed),
                "freeze_sha256": freeze_sha, "best_actor_sha256": sha256_file(actor_path),
                "metric_sha256": sha256_file(run_dir / "metric.json")}
    atomic_json(complete, run_dir / "run_complete.json")
    return metric


def execute_frozen_run(freeze_path, expected_freeze_sha, cell, seed, resume):
    """Spawn-safe independent run worker; separate process means separate RNG and CUDA context."""
    torch.use_deterministic_algorithms(True)
    validated = validate_freeze(freeze_path, build_runtime_panel=True)
    if validated["freeze_sha256"] != expected_freeze_sha:
        raise ValueError("freeze changed after parent validation")
    freeze, panel = validated["config"], validated["panel"]
    if cell not in freeze["design"]["cells"] or seed not in freeze["design"]["matched_seeds"]:
        raise ValueError("worker task is outside the frozen design")
    output_root = Path(validated["output_root"])
    run_dir = output_root / f"{cell}_seed{seed}"
    complete_path = run_dir / "run_complete.json"
    if resume and complete_path.exists():
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        if (complete["freeze_sha256"] != expected_freeze_sha
                or complete["best_actor_sha256"] != sha256_file(run_dir / "best_actor.pt")
                or complete["metric_sha256"] != sha256_file(run_dir / "metric.json")):
            raise ValueError(f"completed-run integrity failure: {run_dir.name}")
        return run_dir.name, "skipped_complete"
    if run_dir.exists() and any(run_dir.iterdir()) and not resume:
        raise ValueError(f"run directory exists; refuse overwrite: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    teacher_path = ROOT / freeze["behavior_cloning"]["path"]
    teacher_state = torch.load(teacher_path, map_location="cpu", weights_only=True)
    cfg = make_sac_config(freeze, seed)
    resolved = {
        "freeze_sha256": expected_freeze_sha, "cell": cell, "seed": seed,
        "sac_config": dataclasses.asdict(cfg),
        "actual_device": "cuda" if torch.cuda.is_available() else "cpu",
        "deterministic_algorithms": True,
        "parallel_workers": freeze["training"]["parallel_workers"],
        "panel_signature": panel["signature"], "teacher_sha256": sha256_file(teacher_path),
        "checked_source_and_artifact_hashes": validated["checked_file_hashes"],
        "train_and_validation_only": True, "evaluation_data_accessed": False,
    }
    atomic_json(resolved, run_dir / "resolved_config.json")
    atomic_json({"status": "running", "cell": cell, "seed": seed,
                 "freeze_sha256": expected_freeze_sha}, run_dir / "run_status.json")
    print(f"  training {run_dir.name}", flush=True)
    try:
        metric = train_run(panel, freeze, expected_freeze_sha, cell, seed,
                           teacher_state, run_dir, resume)
    except BaseException as exc:
        atomic_json({"status": "failed", "cell": cell, "seed": seed,
                     "error_type": type(exc).__name__, "message": str(exc),
                     "freeze_sha256": expected_freeze_sha}, run_dir / "run_status.json")
        raise
    atomic_json({"status": "complete", "cell": cell, "seed": seed,
                 "gradient_steps": metric["gradient_steps"], "best_step": metric["best_step"]},
                run_dir / "run_status.json")
    return run_dir.name, "complete"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", default=str(DEFAULT_FREEZE))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    validated = validate_freeze(args.freeze, build_runtime_panel=True)
    print(f"Freeze valid: {validated['freeze_sha256']}", flush=True)
    if args.validate_only:
        print("Validation only; production was not launched.")
        return

    freeze, panel = validated["config"], validated["panel"]
    output_root = Path(validated["output_root"])
    if output_root.exists() and any(output_root.iterdir()) and not args.resume:
        raise SystemExit("production output exists; refuse overwrite (use --resume after inspection)")
    output_root.mkdir(parents=True, exist_ok=True)

    teacher_path = ROOT / freeze["behavior_cloning"]["path"]
    launch_manifest = {
        "schema": "four_cell_v2_production_launch/v1",
        "freeze_path": str(Path(args.freeze).resolve()),
        "freeze_sha256": validated["freeze_sha256"],
        "cells": freeze["design"]["cells"], "seeds": freeze["design"]["matched_seeds"],
        "serial": False, "parallel_workers": freeze["training"]["parallel_workers"],
        "parallelism_validation": "two-process probe actor hashes byte-identical to serial",
        "evaluation_data_accessed": False,
        "panel_signature": panel["signature"], "teacher_sha256": sha256_file(teacher_path),
    }
    atomic_json(launch_manifest, output_root / "launch_manifest.json")

    tasks = [(cell, seed) for cell in freeze["design"]["cells"]
             for seed in freeze["design"]["matched_seeds"]]
    completed = []
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=int(freeze["training"]["parallel_workers"]), mp_context=context) as pool:
        futures = [pool.submit(execute_frozen_run, str(Path(args.freeze).resolve()),
                               validated["freeze_sha256"], cell, seed, args.resume)
                   for cell, seed in tasks]
        try:
            for future in concurrent.futures.as_completed(futures):
                name, status = future.result()
                print(f"  {name}: {status}", flush=True)
                completed.append(name)
        except BaseException:
            for future in futures:
                future.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    atomic_json({"status": "complete", "runs": completed,
                 "freeze_sha256": validated["freeze_sha256"]},
                output_root / "production_complete.json")
    print("PRODUCTION SWEEP COMPLETE")


if __name__ == "__main__":
    main()
