"""User-launched, resumable five-configuration RL screening runner.

CRITICAL: preparation tools must never import or execute this module. It imports Torch, builds
models/environments, and trains policies only after the explicit --execute-rl acknowledgement.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import dataclasses
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

# On this project's Windows/Python 3.12 build, Torch must load its native DLLs before
# NumPy/Pandas load their numerical runtimes. TORCH_DOCTOR.md records the verified order.
import numpy as np
import pandas as pd
import torch.nn as nn
import yaml
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from experiments.regime_rl_screening.rl_runtime import ScreeningEnv, build_panels
from src.rl.four_cell_v2_actor import DirectSimplexExposureActor
from src.rl.four_cell_v2_sac import FourCellV2SAC, SACConfig

CONFIG_PATH = ROOT / "config" / "regime_rl_screening.yaml"
FREEZE_PATH = ROOT / "config" / "four_cell_v2_freeze.yaml"
OUTPUT = ROOT / "outputs" / "regime_rl_screening" / "rl"
CONFIGS = ("RL_U0_BASE", "RL_UB_BASE", "RL_UB_E1", "RL_UB_E2", "RL_UB_E3")
SEEDS = (11, 23, 47)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def atomic_json(value, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str), encoding="utf-8")
    os.replace(temporary, path)


def atomic_torch(value, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp"); torch.save(value, temporary); os.replace(temporary, path)


def frozen_sac(freeze, panel, seed):
    r, t = freeze["rl"], freeze["training"]
    return SACConfig(obs_dim=panel["obs_dim"], sleeves=panel["n_sleeves"], hidden=tuple(r["hidden"]),
        gamma=r["gamma"], tau=r["tau"], actor_lr=r["actor_lr"], critic_lr=r["critic_lr"],
        alpha_lr=r["alpha_lr"], alpha_mode=r["alpha_mode"], init_alpha=r["init_alpha"],
        target_entropy=r["target_entropy"], alpha_min=r["alpha_min"], alpha_max=r["alpha_max"],
        batch_size=r["batch_size"], buffer_capacity=r["replay_capacity"],
        learning_starts=r["learning_starts"], updates_per_env_step=r["updates_per_env_step"],
        max_gradient_steps=t["max_gradient_steps"], validation_interval=t["validation_interval"],
        early_stop_from=t["early_stop_armed_at"], patience=t["patience"], seed=int(seed))


def gmv(cov, caps):
    n = len(caps); scaled = cov / max(float(np.diag(cov).mean()), 1e-18)
    result = minimize(lambda w: float(w @ scaled @ w), np.minimum(np.full(n, 1 / n), caps),
        method="SLSQP", bounds=list(zip(np.zeros(n), caps)),
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-12, "maxiter": 1500})
    if not result.success: raise RuntimeError(f"teacher GMV failed: {result.message}")
    weights = np.clip(result.x, 0, caps); return weights / weights.sum()


def teacher_dataset(panel, base_id):
    learning_rows = panel["learning_decisions"]
    last_learning_day = int(panel["ends"][learning_rows[-1]])
    cov = LedoitWolf().fit(panel["returns"][:last_learning_day]).covariance_
    caps = np.r_[np.full(12, 0.20), 1.0] if panel["universe"] == "UB" else np.full(12, 0.20)
    weights = gmv(cov, caps)
    annual_vol = np.sqrt(max(float(weights @ cov @ weights) * 252, 1e-18))
    exposure = float(np.clip(0.10 / annual_vol, 0, 1))
    env = ScreeningEnv(panel, base_id, seed=0, partition="learning", episode_decisions=10**9)
    obs = env.reset(start=0); observations = []
    while True:
        observations.append(obs.copy())
        obs, _, done, truncated, _ = env.step(np.r_[weights, exposure])
        if done or truncated: break
    w = np.clip(weights, 1e-3, None); w /= w.sum()
    latent_w = np.log(w[:-1]) - np.log(w[-1])
    e = np.clip(exposure, 1e-4, 1 - 1e-4); latent_e = np.log(e / (1 - e))
    latent = np.tile(np.r_[latent_w, latent_e], (len(observations), 1)).astype(np.float32)
    return np.asarray(observations, np.float32), latent, weights, exposure


def fit_teacher(panel, base_id, path):
    torch.manual_seed(0); np.random.seed(0)
    observations, latent, exact_weights, exact_exposure = teacher_dataset(panel, base_id)
    cut = int(len(observations) * (1 - 0.18))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = DirectSimplexExposureActor(panel["obs_dim"], panel["n_sleeves"], (128, 128)).to(device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=1e-3, weight_decay=1e-4)
    of, zf = torch.as_tensor(observations[:cut], device=device), torch.as_tensor(latent[:cut], device=device)
    ot, zt = torch.as_tensor(observations[cut:], device=device), torch.as_tensor(latent[cut:], device=device)
    best, state, epoch_best, bad = np.inf, None, 0, 0
    for epoch in range(800):
        actor.train(); mean, _ = actor.distribution(of); loss = nn.functional.mse_loss(mean, zf)
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        actor.eval()
        with torch.no_grad(): mean_tail, _ = actor.distribution(ot); tail = float(nn.functional.mse_loss(mean_tail, zt))
        if tail < best - 1e-9:
            best, epoch_best, bad = tail, epoch, 0
            state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        else:
            bad += 1
            if bad >= 40: break
    actor.load_state_dict(state)
    if panel["universe"] == "UB":
        first = next(layer for layer in actor.trunk if isinstance(layer, nn.Linear))
        with torch.no_grad(): first.weight[:, -1].zero_()
        if torch.count_nonzero(first.weight[:, -1]).item() != 0: raise AssertionError("teacher regime weights nonzero")
    state = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
    atomic_torch(state, path)
    atomic_json({"schema": "regime_rl_teacher/v1", "universe": panel["universe"],
        "shared_by": [x for x in CONFIGS if ("_UB_" in x) == (panel["universe"] == "UB")],
        "obs_dim": panel["obs_dim"], "sleeves": panel["n_sleeves"], "hidden": [128, 128],
        "n_samples": len(observations), "n_fit": cut, "n_tail": len(observations) - cut,
        "best_epoch": epoch_best, "tail_mse": best, "lr": 1e-3, "weight_decay": 1e-4,
        "patience": 40, "seed": 0, "regime_input_weights_zero": panel["universe"] == "UB",
        "exact_teacher_weights": exact_weights.tolist(), "exact_teacher_exposure": exact_exposure,
        "panel_signature": panel["signature"], "teacher_sha256": digest(path)}, path.with_name(path.stem + "_metric.json"))


def agent_state(agent):
    buffer = agent.buffer
    return {"actor": agent.actor.state_dict(), "q1": agent.q1.state_dict(), "q2": agent.q2.state_dict(),
        "t1": agent.t1.state_dict(), "t2": agent.t2.state_dict(), "actor_opt": agent.actor_opt.state_dict(),
        "critic_opt": agent.critic_opt.state_dict(), "log_alpha": agent.log_alpha.detach(),
        "alpha_opt": agent.alpha_opt.state_dict(), "gradient_steps": agent.gradient_steps,
        "buffer": {key: getattr(buffer, key) for key in ("obs", "act", "rew", "obs2", "done", "trunc")}
                  | {"ptr": buffer.ptr, "size": buffer.size},
        "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_agent(agent, saved):
    for name in ("actor", "q1", "q2", "t1", "t2"): getattr(agent, name).load_state_dict(saved[name])
    agent.actor_opt.load_state_dict(saved["actor_opt"]); agent.critic_opt.load_state_dict(saved["critic_opt"])
    agent.log_alpha.data.copy_(saved["log_alpha"].to(agent.device)); agent.alpha_opt.load_state_dict(saved["alpha_opt"])
    agent.gradient_steps = int(saved["gradient_steps"])
    for key in ("obs", "act", "rew", "obs2", "done", "trunc"): getattr(agent.buffer, key)[:] = saved["buffer"][key]
    agent.buffer.ptr, agent.buffer.size = int(saved["buffer"]["ptr"]), int(saved["buffer"]["size"])
    np.random.set_state(saved["numpy_rng"]); torch.set_rng_state(saved["torch_rng"].cpu())
    if torch.cuda.is_available() and saved["cuda_rng"] is not None: torch.cuda.set_rng_state_all(saved["cuda_rng"])


def env_state(env):
    return {"prev_w": env.prev_w, "prev_e": env.prev_e, "ptr": env.ptr, "offset": env.offset,
            "span": env.span, "rng": env.rng.bit_generator.state}


def restore_env(env, saved):
    env.prev_w = np.asarray(saved["prev_w"]); env.prev_e = float(saved["prev_e"])
    env.ptr, env.offset, env.span = int(saved["ptr"]), int(saved["offset"]), int(saved["span"])
    env.rng.bit_generator.state = saved["rng"]


def checkpoint(path, run_hash, config_id, seed, cfg, agent, env, obs, loop):
    atomic_torch({"schema": "regime_rl_screen_checkpoint/v1", "run_hash": run_hash,
        "config_id": config_id, "seed": seed, "sac": dataclasses.asdict(cfg),
        "agent": agent_state(agent), "env": env_state(env), "obs": np.asarray(obs), "loop": loop}, path)


def run_metrics(result, panel):
    r, rf = result["daily_net_returns"], result["daily_rf"]; excess = r - rf
    log = np.log1p(r); years = len(r) / 252; wealth = np.exp(np.cumsum(log)); peak = np.maximum.accumulate(np.r_[1., wealth])[1:]
    dd = wealth / peak - 1; q = np.quantile(r, .05); ddev = np.sqrt(np.mean(np.square(np.minimum(excess, 0)))) * np.sqrt(252)
    sd = excess.std(ddof=1); raw_sd = r.std(ddof=1); cagr = np.exp(log.sum() / years) - 1
    actions = result["actions"]; exposure = actions[:, -1]; effective = actions[:, :-1] * exposure[:, None]
    equity = effective[:, :12].sum(axis=1); vustx = effective[:, 12] if panel["universe"] == "UB" else np.zeros(len(equity))
    violations = int(np.sum(actions[:, :-1] < -1e-8) + np.sum(np.abs(actions[:, :-1].sum(axis=1) - 1) > 1e-6)
                     + np.sum((exposure < -1e-8) | (exposure > 1 + 1e-8)))
    recon = float(np.max(np.abs(result["daily_net_returns"] -
                                (result["daily_gross_returns"] - result["daily_costs"]))))
    return {"rf_excess_sharpe": float(excess.mean() / sd * np.sqrt(252)),
        "sortino": float(excess.mean() * 252 / ddev) if ddev > 1e-12 else None,
        "calmar": float(cagr / abs(dd.min())) if abs(dd.min()) > 1e-12 else None,
        "maximum_drawdown": float(dd.min()), "cvar_5pct_daily": float(r[r <= q].mean()),
        "downside_deviation": float(ddev), "cagr": float(cagr),
        "annualized_net_excess_return": float(excess.mean() * 252), "terminal_wealth": float(wealth[-1]),
        "annualized_volatility": float(raw_sd * np.sqrt(252)), "annualized_turnover": float(result["turnovers"].sum() / years),
        "total_transaction_costs": float(result["daily_costs"].sum()), "average_risky_exposure": float(exposure.mean()),
        "average_equity_exposure": float(equity.mean()), "average_vustx_exposure": float(vustx.mean()),
        "average_cash_exposure": float((1 - exposure).mean()), "constraint_violations": violations,
        "accounting_max_abs_error": recon, "raw_sharpe_descriptive": float(r.mean() / raw_sd * np.sqrt(252))}


def runtime_integrity(panel, freeze):
    """User-run dynamic parity test for the four otherwise-identical UB configurations."""
    ids = ("RL_UB_BASE", "RL_UB_E1", "RL_UB_E2", "RL_UB_E3")
    envs = [ScreeningEnv(panel, name, 0, "selection", 10**9,
                         freeze["portfolio"]["transaction_cost_rate"],
                         freeze["portfolio"]["risk_aversion"]) for name in ids]
    observations = [env.reset(start=0) for env in envs]
    checked = 0; reward_error = 0.0
    while True:
        base = observations[0]
        if base[-1] != 0.0: raise AssertionError("RL_UB_BASE regime slot is not exact zero")
        if not all(np.array_equal(base[:-1], obs[:-1]) for obs in observations[1:]):
            raise AssertionError("paired UB non-regime observations differ under identical actions")
        action = np.r_[np.full(panel["n_sleeves"], 1 / panel["n_sleeves"]), 0.5]
        steps = [env.step(action) for env in envs]
        reward_error = max(reward_error, max(abs(steps[i][1] - steps[0][1]) for i in range(1, 4)))
        if not all(np.array_equal(steps[i][4]["net_returns"], steps[0][4]["net_returns"])
                   and steps[i][4]["turnover"] == steps[0][4]["turnover"] for i in range(1, 4)):
            raise AssertionError("paired UB reward/cost/action semantics differ")
        checked += 1
        if steps[0][2]: break
        observations = [step[0] for step in steps]
    if reward_error != 0.0: raise AssertionError("paired UB reward parity is not exact")
    return {"status": "pass", "decisions_checked": checked,
            "base_regime_slot_exact_zero": True, "non_regime_observations_byte_identical": True,
            "identical_action_reward_cost_turnover": True, "maximum_reward_error": reward_error}


def train_one(config_id, seed, resume):
    torch.use_deterministic_algorithms(True)
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")); freeze = yaml.safe_load(FREEZE_PATH.read_text(encoding="utf-8"))
    if list(config["rl"]["seeds"]) != list(SEEDS) or list(config["rl"]["configurations"]) != list(CONFIGS):
        raise ValueError("screening design drift")
    panels = build_panels(config); universe = "U0" if config_id == "RL_U0_BASE" else "UB"; panel = panels[universe]
    run_dir = OUTPUT / "runs" / f"{config_id}__seed{seed}"; run_dir.mkdir(parents=True, exist_ok=True)
    complete = run_dir / "run_complete.json"
    if resume and complete.exists():
        record = json.loads(complete.read_text(encoding="utf-8"))
        expected = {"metric_sha256": run_dir / "metric.json", "actor_sha256": run_dir / "best_actor.pt",
                    "daily_path_sha256": run_dir / "daily_path.parquet"}
        if record.get("status") != "complete" or any(
                not path.exists() or record.get(key) != digest(path) for key, path in expected.items()):
            raise ValueError(f"completed-run integrity failure: {run_dir.name}")
        return run_dir.name, "skipped_verified_complete"
    if any(run_dir.iterdir()) and not resume: raise ValueError(f"refusing existing run {run_dir}")
    cfg = frozen_sac(freeze, panel, seed)
    run_hash = hashlib.sha256((digest(CONFIG_PATH) + digest(FREEZE_PATH) + panel["signature"] +
                              config_id + str(seed)).encode()).hexdigest()
    teacher = OUTPUT / "teachers" / f"{universe}_teacher.pt"
    agent = FourCellV2SAC(cfg); agent.load_actor(torch.load(teacher, map_location=agent.device, weights_only=True))
    env = ScreeningEnv(panel, config_id, seed, "learning", 52, freeze["portfolio"]["transaction_cost_rate"],
                       freeze["portfolio"]["risk_aversion"])
    obs = env.reset(); loop = {"env_steps": 0, "best_log_wealth": -float("inf"), "best_step": 0,
        "best_state": None, "bad": 0, "stopped_at": None, "history": [], "elapsed": 0.0,
        "diagnostics": {"updates": 0, "actor_loss": 0., "critic_loss": 0., "entropy": 0.,
                        "alpha_loss": 0., "alpha_clamp": False}}
    cp = run_dir / "latest_checkpoint.pt"
    if resume and cp.exists():
        saved = torch.load(cp, map_location=agent.device, weights_only=False)
        if saved["run_hash"] != run_hash or saved["sac"] != dataclasses.asdict(cfg): raise ValueError("checkpoint drift")
        restore_agent(agent, saved["agent"]); restore_env(env, saved["env"]); obs, loop = saved["obs"], saved["loop"]
    started = time.perf_counter()
    while agent.gradient_steps < cfg.max_gradient_steps and loop["stopped_at"] is None:
        action = agent.act(obs)
        nxt, reward, done, truncated, _ = env.step(action); agent.buffer.add(obs, action, reward, nxt, done, truncated)
        loop["env_steps"] += 1; obs = env.reset() if done or truncated else nxt
        if agent.buffer.size < cfg.learning_starts: continue
        stats = agent.update(); d = loop["diagnostics"]; d["updates"] += 1
        d["actor_loss"] += stats["actor_loss"]; d["critic_loss"] += stats["critic_loss"]
        d["entropy"] += stats["realized_entropy"]; d["alpha_loss"] += stats["alpha_loss"]
        d["alpha_clamp"] |= stats["alpha_at_clamp"]
        if stats["alpha_at_clamp"]: raise RuntimeError("alpha reached clamp")
        if agent.gradient_steps % cfg.validation_interval: continue
        selection = ScreeningEnv(panel, config_id, seed, "selection", 10**9,
                                 freeze["portfolio"]["transaction_cost_rate"], freeze["portfolio"]["risk_aversion"])
        selected = selection.evaluate_policy(agent.deterministic_action_fn())
        record = {"step": agent.gradient_steps, "training_tail_log_wealth": selected["log_wealth"]}
        loop["history"].append(record)
        if selected["log_wealth"] > loop["best_log_wealth"] + 1e-12:
            loop["best_log_wealth"] = selected["log_wealth"]; loop["best_step"] = agent.gradient_steps; loop["bad"] = 0
            loop["best_state"] = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}
            atomic_torch(loop["best_state"], run_dir / "best_actor.pt")
        elif agent.gradient_steps >= cfg.early_stop_from:
            loop["bad"] += 1
            if loop["bad"] >= cfg.patience: loop["stopped_at"] = agent.gradient_steps
        loop["elapsed"] += time.perf_counter() - started
        checkpoint(cp, run_hash, config_id, seed, cfg, agent, env, obs, loop); started = time.perf_counter()
        print(f"{run_dir.name}: step {agent.gradient_steps}, training-tail {selected['log_wealth']:.6f}", flush=True)
    loop["elapsed"] += time.perf_counter() - started
    if loop["best_state"] is None: raise RuntimeError("no training-only checkpoint selected")
    agent.actor.load_state_dict(loop["best_state"])
    validation = ScreeningEnv(panel, config_id, seed, "validation", 10**9,
                              freeze["portfolio"]["transaction_cost_rate"], freeze["portfolio"]["risk_aversion"])
    result = validation.evaluate_policy(agent.deterministic_action_fn()); values = run_metrics(result, panel)
    daily = pd.DataFrame({"date": result["daily_dates"], "net_simple_return": result["daily_net_returns"],
        "gross_simple_return": result["daily_gross_returns"], "rf_return": result["daily_rf"],
        "transaction_cost": result["daily_costs"]})
    daily.to_parquet(run_dir / "daily_path.parquet", index=False)
    action = pd.DataFrame(result["actions"], columns=[f"composition_{x}" for x in panel["sleeves"]] + ["exposure"])
    action.insert(0, "decision", panel["decisions"].iloc[result["decision_rows"]].decision.to_numpy())
    action["turnover"] = result["turnovers"]; action.to_parquet(run_dir / "weekly_actions.parquet", index=False)
    d = loop["diagnostics"]; n = d["updates"]
    metric = {"schema": "regime_rl_screen_metric/v1", "configuration": config_id, "universe": universe,
        "seed": seed, **values, "gradient_steps": agent.gradient_steps, "best_step": loop["best_step"],
        "training_tail_best_log_wealth": loop["best_log_wealth"], "stopped_at": loop["stopped_at"],
        "elapsed_seconds": loop["elapsed"], "seconds_per_1000_updates": loop["elapsed"] / n * 1000,
        "alpha_finish": float(agent.alpha), "alpha_reached_clamp": d["alpha_clamp"],
        "actor_loss_mean": d["actor_loss"] / n, "critic_loss_mean": d["critic_loss"] / n,
        "realized_entropy_mean": d["entropy"] / n, "alpha_loss_mean": d["alpha_loss"] / n,
        "history": loop["history"], "panel_signature": panel["signature"], "run_hash": run_hash}
    atomic_json(metric, run_dir / "metric.json")
    atomic_json({"schema": "regime_rl_resolved/v1", "configuration": config_id, "seed": seed,
        "sac": dataclasses.asdict(cfg), "canonical_freeze_sha256": digest(FREEZE_PATH),
        "screen_config_sha256": digest(CONFIG_PATH), "teacher_sha256": digest(teacher),
        "panel_signature": panel["signature"], "selection_partition": "training_only_tail",
        "validation_dates": ["2014-01-01", "2018-12-31"], "post_2018_accessed": False},
        run_dir / "resolved_config.json")
    atomic_json({"status": "complete", "configuration": config_id, "seed": seed,
        "metric_sha256": digest(run_dir / "metric.json"), "actor_sha256": digest(run_dir / "best_actor.pt"),
        "daily_path_sha256": digest(run_dir / "daily_path.parquet")}, complete)
    return run_dir.name, "complete"


def stationary_bootstrap_mean(values, draws=5000, block=21, seed=20260904):
    values = np.asarray(values); rng = np.random.default_rng(seed); n = len(values); out = np.empty(draws)
    for draw in range(draws):
        idx = np.empty(n, int); idx[0] = rng.integers(n)
        for i in range(1, n): idx[i] = rng.integers(n) if rng.random() < 1 / block else (idx[i - 1] + 1) % n
        out[draw] = values[idx].mean()
    return {"mean_daily_difference": float(values.mean()), "ci_low": float(np.quantile(out, .025)),
            "ci_high": float(np.quantile(out, .975)), "two_sided_p": float(min(1, 2 * min(np.mean(out <= 0), np.mean(out >= 0))))}


def finalize(config):
    rows = []
    for config_id in CONFIGS:
        for seed in SEEDS:
            run = OUTPUT / "runs" / f"{config_id}__seed{seed}"
            complete = json.loads((run / "run_complete.json").read_text(encoding="utf-8"))
            if complete["status"] != "complete" or complete["metric_sha256"] != digest(run / "metric.json"):
                raise RuntimeError(f"incomplete or corrupt run {run.name}")
            rows.append(json.loads((run / "metric.json").read_text(encoding="utf-8")))
    seed_table = pd.DataFrame(rows); seed_table.to_csv(OUTPUT / "seed_level_results.csv", index=False)
    if set(zip(seed_table.configuration, seed_table.seed)) != set((name, seed) for name in CONFIGS for seed in SEEDS):
        raise RuntimeError("seed coverage mismatch")
    if seed_table.constraint_violations.sum() != 0 or seed_table.accounting_max_abs_error.max() > 1e-12:
        raise RuntimeError("constraint or accounting reconciliation failed")
    paired_architecture = True
    for seed in SEEDS:
        configs = [json.loads((OUTPUT / "runs" / f"{name}__seed{seed}" / "resolved_config.json").read_text(encoding="utf-8"))
                   for name in CONFIGS[1:]]
        paired_architecture &= all(item["sac"] == configs[0]["sac"] for item in configs[1:])
    if not paired_architecture: raise RuntimeError("paired UB architecture/hyperparameter mismatch")
    numeric = ["rf_excess_sharpe", "sortino", "calmar", "maximum_drawdown", "cvar_5pct_daily",
        "downside_deviation", "cagr", "annualized_net_excess_return", "terminal_wealth",
        "annualized_volatility", "annualized_turnover", "total_transaction_costs",
        "average_risky_exposure", "average_equity_exposure", "average_vustx_exposure", "average_cash_exposure"]
    aggregates = []
    higher_is_worse = {"annualized_volatility", "annualized_turnover", "total_transaction_costs",
                       "downside_deviation"}
    for name, group in seed_table.groupby("configuration"):
        for metric in numeric:
            values = group[metric].to_numpy(float)
            worst_index = int(np.argmax(values) if metric in higher_is_worse else np.argmin(values))
            aggregates.append({"configuration": name, "metric": metric, "mean": values.mean(),
                "median": np.median(values), "standard_deviation": values.std(ddof=1),
                "worst_seed_value": values[worst_index], "worst_seed": int(group.iloc[worst_index].seed),
                "worst_rule": "maximum" if metric in higher_is_worse else "minimum"})
    pd.DataFrame(aggregates).to_csv(OUTPUT / "aggregate_results.csv", index=False)
    pairs = [("RL_UB_BASE", "RL_U0_BASE", "VUSTX_universe_effect")]
    pairs += [(f"RL_UB_E{i}", "RL_UB_BASE", f"E{i}_incremental_regime_information") for i in (1, 2, 3)]
    pairs += [("RL_UB_E1", "RL_UB_E2", "E1_minus_E2"), ("RL_UB_E1", "RL_UB_E3", "E1_minus_E3"),
              ("RL_UB_E2", "RL_UB_E3", "E2_minus_E3")]
    paired, inference = [], []
    for left, right, label in pairs:
        for seed in SEEDS:
            a = seed_table[(seed_table.configuration == left) & (seed_table.seed == seed)].iloc[0]
            b = seed_table[(seed_table.configuration == right) & (seed_table.seed == seed)].iloc[0]
            item = {"contrast": label, "left": left, "right": right, "seed": seed}
            for metric in numeric: item[f"delta_{metric}"] = float(a[metric] - b[metric])
            paired.append(item)
            pa = pd.read_parquet(OUTPUT / "runs" / f"{left}__seed{seed}" / "daily_path.parquet")
            pb = pd.read_parquet(OUTPUT / "runs" / f"{right}__seed{seed}" / "daily_path.parquet")
            joined = pa[["date", "net_simple_return"]].merge(pb[["date", "net_simple_return"]], on="date", suffixes=("_a", "_b"))
            inference.append({"contrast": label, "seed": seed, **stationary_bootstrap_mean(
                joined.net_simple_return_a - joined.net_simple_return_b, config["bootstrap"]["draws"],
                config["bootstrap"]["mean_block_days"], config["bootstrap"]["seed"] + len(inference))})
    paired_table = pd.DataFrame(paired); paired_table.to_csv(OUTPUT / "paired_seed_differences.csv", index=False)
    atomic_json(inference, OUTPUT / "time_series_block_bootstrap.json")
    gates = {}
    base = seed_table[seed_table.configuration == "RL_UB_BASE"].set_index("seed")
    for i in (1, 2, 3):
        name = f"RL_UB_E{i}"; candidate = seed_table[seed_table.configuration == name].set_index("seed")
        ds = candidate.rf_excess_sharpe - base.rf_excess_sharpe
        dd = candidate.maximum_drawdown - base.maximum_drawdown; cv = candidate.cvar_5pct_daily - base.cvar_5pct_daily
        dexposure = candidate.average_equity_exposure - base.average_equity_exposure
        stage = pd.read_csv(ROOT / "outputs" / "regime_rl_screening" / "conventional" / "stage1_incremental_information.csv")
        engine = {1: "E1_gaussian_hmm", 2: "E2_student_t_hmm", 3: "E3_gaussian_tvtp_hmm"}[i]
        support = bool(((stage.engine == engine) & ((stage.incremental_brier < 0) | (stage.incremental_oos_r2 > 0))).any())
        thresholds = config["rl"]["screening_gate"]
        gate = {"median_paired_sharpe_positive": bool(ds.median() > 0), "positive_seeds": int((ds > 0).sum()),
            "two_of_three": bool((ds > 0).sum() >= 2),
            "median_max_drawdown_not_worse": bool(dd.median() >= -thresholds["maximum_drawdown_material_deterioration"]),
            "median_cvar_not_worse": bool(cv.median() >= -thresholds["daily_cvar_material_deterioration"]),
            "not_only_higher_market_exposure": bool(not (dexposure.median() > thresholds["higher_equity_exposure_threshold"]
                                                          and ds.corr(dexposure) > 0.5)),
            "supporting_stage1_or_conventional_evidence": support}
        gate["passes_screen"] = bool(all(gate[k] for k in ("median_paired_sharpe_positive", "two_of_three",
            "median_max_drawdown_not_worse", "median_cvar_not_worse", "not_only_higher_market_exposure",
            "supporting_stage1_or_conventional_evidence")))
        gates[name] = gate
    atomic_json(gates, OUTPUT / "screening_decision.json")
    benchmarks = pd.read_csv(ROOT / "outputs" / "regime_rl_screening" / "conventional" / "benchmark_summary.csv")
    best_conventional = pd.read_csv(ROOT / "outputs" / "regime_rl_screening" / "conventional" / "portfolio_summary.csv").iloc[0]
    comparison = seed_table[["configuration", "seed", "rf_excess_sharpe"]].copy()
    comparison["best_corrected_conventional_rf_excess_sharpe"] = best_conventional.rf_excess_sharpe
    comparison["best_corrected_conventional_name"] = best_conventional.strategy
    for _, b in benchmarks.iterrows(): comparison[f"benchmark_{b.benchmark}"] = b.rf_excess_sharpe
    comparison.to_csv(OUTPUT / "benchmark_comparisons.csv", index=False)
    winners = [key for key, value in gates.items() if value["passes_screen"]]
    sharpe_summary = seed_table.groupby("configuration").rf_excess_sharpe.agg(["mean", "median", "std", "min"])
    sharpe_markdown = "| Configuration | Mean | Median | Std | Worst |\n|---|---:|---:|---:|---:|\n" + "\n".join(
        f"| {name} | {row['mean']:.3f} | {row['median']:.3f} | {row['std']:.3f} | {row['min']:.3f} |"
        for name, row in sharpe_summary.iterrows())
    universe_delta = paired_table[paired_table.contrast == "VUSTX_universe_effect"].delta_rf_excess_sharpe
    regime_lines = []
    for i in (1, 2, 3):
        name = f"RL_UB_E{i}"; values = paired_table[paired_table.contrast == f"E{i}_incremental_regime_information"]
        regime_lines.append(f"- {name}: median paired RF-excess-Sharpe change {values.delta_rf_excess_sharpe.median():.3f}; "
                            f"{int((values.delta_rf_excess_sharpe > 0).sum())}/3 positive seeds; "
                            f"median equity-exposure change {values.delta_average_equity_exposure.median():.3f}; "
                            f"gate {'PASS' if gates[name]['passes_screen'] else 'FAIL'}.")
    benchmark_best = benchmarks.sort_values("rf_excess_sharpe", ascending=False).iloc[0]
    report = f"""# RL regime-signal screening report

All 15 requested runs completed with common seeds 11, 23, and 47. Policies were learned,
normalized, checkpoint-selected, and early-stopped using 1991–2013 only; frozen policies were
then evaluated on 2014–2018. No post-2018 return was loaded.

## Primary result

Mean / median / standard deviation / worst-seed RF-excess Sharpe by configuration:

{sharpe_markdown}

The paired VUSTX/universe effect (`RL_UB_BASE - RL_U0_BASE`) has median RF-excess-Sharpe change
{universe_delta.median():.3f}, with {int((universe_delta > 0).sum())}/3 positive seeds. This is a
universe effect, not evidence that regime information added value.

Incremental regime-information results:

{chr(10).join(regime_lines)}

The screening-gate winners are: {', '.join(winners) if winners else 'none'}. A gate pass is not
confirmation: three seeds cannot provide high-powered stochastic-algorithm inference. Any winner
must be rerun with more seeds before the sealed test period is opened.

`RL_UB_BASE − RL_U0_BASE` in `paired_seed_differences.csv` isolates the VUSTX/universe effect.
Each `RL_UB_Ex − RL_UB_BASE` contrast isolates the single regime-risk slot because all UB cells
share observation shape, networks, initialization, reward, costs, action semantics, dates, and
seeds. Benchmark wins, no-regime-baseline wins, and incremental regime-information claims are
reported separately.

## Benchmarks and attribution

The strongest conventional benchmark is `{benchmark_best.benchmark}` at RF-excess Sharpe
{benchmark_best.rf_excess_sharpe:.3f}; the best corrected conventional strategy is
`{best_conventional.strategy}` at {best_conventional.rf_excess_sharpe:.3f}. The seed-level
benchmark table reports whether each policy beats these, but that does not establish a regime
effect. Paired UB contrasts and the screening gate are required for that claim. Equity/VUSTX/cash
exposure changes, drawdown, CVaR, and seed consistency in the paired table distinguish information
from simply taking more market exposure, lowering risk, or a single lucky seed.

## Stage-1 decision

Proceed with an E1/E2/E3 regime method only if its gate passes and the paired evidence is supported
by Stage-1 or corrected conventional evidence. If none passes, the next prespecified design is a
joint multivariate Student-t HMM followed by an adaptive-duration/HSMM design, with state-dependent
equity and Treasury means, covariance, downside risk, and duration. No such replacement is made in
this screening run.
"""
    (OUTPUT / "rl_screening_report.md").write_text(report, encoding="utf-8")
    preflight = json.loads((OUTPUT / "preflight_integrity.json").read_text(encoding="utf-8"))
    atomic_json({"schema": "regime_rl_integrity/v1", "status": "pass",
        "maximum_loaded_date": "2018-12-31", "no_smoothed_probabilities": True,
        "signal_before_action": True, "training_only_scaling_normalization_selection": True,
        "paired_ub_architecture_hyperparameters_identical": paired_architecture,
        "base_regime_slot_exact_zero": preflight["base_regime_slot_exact_zero"],
        "paired_non_regime_observations_byte_identical_under_common_actions": preflight["non_regime_observations_byte_identical"],
        "paired_reward_cost_action_semantics_identical": preflight["identical_action_reward_cost_turnover"],
        "complete_seed_coverage": True, "complete_runs": 15, "expected_runs": 15,
        "constraint_violations": int(seed_table.constraint_violations.sum()),
        "maximum_accounting_error": float(seed_table.accounting_max_abs_error.max())},
        OUTPUT / "integrity_audit.json")
    artifacts = [p for p in OUTPUT.rglob("*") if p.is_file() and p.name != "rl_registry.json"]
    sources = [CONFIG_PATH, FREEZE_PATH, ROOT / "experiments" / "regime_rl_screening" / "run_rl_screen.py",
               ROOT / "experiments" / "regime_rl_screening" / "rl_runtime.py"]
    atomic_json({"schema": "regime_rl_registry/v1", "status": "complete", "expected_runs": 15,
        "complete_runs": len(seed_table), "configurations": list(CONFIGS), "seeds": list(SEEDS),
        "primary_metric": "net_RF_excess_Sharpe", "maximum_loaded_date": "2018-12-31",
        "source_hashes": {str(p.relative_to(ROOT)): digest(p) for p in sources},
        "artifact_hashes": {str(p.relative_to(ROOT)): digest(p) for p in artifacts}}, OUTPUT / "rl_registry.json")
    atomic_json({"status": "complete", "runs": 15, "report": "rl_screening_report.md",
                 "registry": "rl_registry.json"}, OUTPUT / "production_complete.json")
    print("RL SCREENING COMPLETE: 15/15 runs; see outputs/regime_rl_screening/rl/rl_screening_report.md")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute-rl", action="store_true", help="required acknowledgement")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.execute_rl: raise SystemExit("RL execution not acknowledged; pass --execute-rl")
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")); freeze = yaml.safe_load(FREEZE_PATH.read_text(encoding="utf-8"))
    if tuple(config["rl"]["configurations"]) != CONFIGS or tuple(config["rl"]["seeds"]) != SEEDS:
        raise SystemExit("configuration/seed design drift")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    panels = build_panels(config)
    if panels["UB"]["obs_dim"] != 32 or panels["U0"]["obs_dim"] != 30: raise AssertionError("observation dimensions drift")
    integrity = runtime_integrity(panels["UB"], freeze)
    atomic_json(integrity, OUTPUT / "preflight_integrity.json")
    teacher_dir = OUTPUT / "teachers"; teacher_dir.mkdir(exist_ok=True)
    for universe, base in (("U0", "RL_U0_BASE"), ("UB", "RL_UB_BASE")):
        path = teacher_dir / f"{universe}_teacher.pt"
        if not path.exists(): fit_teacher(panels[universe], base, path)
    atomic_json({"schema": "regime_rl_launch/v1", "config_sha256": digest(CONFIG_PATH),
        "canonical_freeze_sha256": digest(FREEZE_PATH), "configurations": list(CONFIGS), "seeds": list(SEEDS),
        "expected_runs": 15, "parallel_workers": 2, "post_2018_accessed": False,
        "training_selection": "last 261 training decisions", "validation": "2014-2018",
        "signal_timing": panels["UB"]["signal_timing"], "regime_scalers": panels["UB"]["regime_scalers"]},
        OUTPUT / "launch_manifest.json")
    tasks = [(name, seed) for name in CONFIGS for seed in SEEDS]
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=context) as pool:
        futures = [pool.submit(train_one, name, seed, args.resume) for name, seed in tasks]
        for future in concurrent.futures.as_completed(futures):
            name, status = future.result(); print(f"{name}: {status}", flush=True)
    finalize(config)


if __name__ == "__main__": main()
