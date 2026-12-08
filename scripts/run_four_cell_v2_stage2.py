"""Generation-3 Stage-2 entry point for the shared BC teacher and C.6 smoke.

    python scripts/run_four_cell_v2_stage2.py --bc-only
    python scripts/run_four_cell_v2_stage2.py --smoke --seeds 1

The production sweep has a separate freeze-validated launcher. This script refuses production.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Repository runtime convention: torch must precede numpy/pandas on this Windows host.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch

import numpy as np

from src.four_cell_v2_diagnostic import load_diagnostic_config
from src.rl.four_cell_v2_panel import build_panel, OBS_DIM
from src.rl.four_cell_v2_env import FourCellV2Env, assert_cell_parity, RL_CELLS
from src.rl.four_cell_v2_sac import FourCellV2SAC, SACConfig, hyperparameter_table
from src.rl.four_cell_v2_bc import fit_shared_teacher

OUT_ROOT = ROOT / "outputs" / "four_cell_v2" / "stage2"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_frozen_teacher(path, panel, expected_kind):
    """Load only a full, non-smoke, panel-matched shared W4 teacher."""
    path = Path(path)
    metric_path = path.with_name(path.stem + "_metric.json")
    if not path.is_file() or not metric_path.is_file():
        raise FileNotFoundError("non-smoke shared BC teacher or its metrics are missing")
    meta = json.loads(metric_path.read_text(encoding="utf-8"))
    required = {
        "teacher": expected_kind,
        "smoke": False,
        "obs_dim": OBS_DIM,
        "panel_signature": panel["signature"],
        "step0_action_parity": True,
        "treatment_input_weights_zero": True,
    }
    drift = {key: (meta.get(key), wanted) for key, wanted in required.items()
             if meta.get(key) != wanted}
    if drift:
        raise ValueError(f"shared BC teacher metadata drift: {drift}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    return state, meta


def finite_tree(value):
    if isinstance(value, dict):
        return all(finite_tree(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_tree(v) for v in value)
    if isinstance(value, np.ndarray):
        return bool(np.isfinite(value).all())
    if isinstance(value, (float, int, np.floating, np.integer)) and not isinstance(value, bool):
        return bool(np.isfinite(value))
    return True


def evaluation_metrics_bit_identical(left, right):
    keys = (
        "daily_net_returns", "log_wealth", "rewards", "mean_exposure",
        "total_turnover", "penalty_fraction", "mean_penalty", "actions",
        "exposure_saturation_fraction", "minimum_sleeve_weight",
        "mean_effective_assets", "minimum_effective_assets", "n_days", "n_decisions",
    )
    return all(np.array_equal(np.asarray(left[key]), np.asarray(right[key])) for key in keys)


def evaluate(agent, panel, cell, seed):
    env = FourCellV2Env(panel, cell, seed=seed, partition="validation")
    return env.evaluate_policy(agent.deterministic_action_fn())


def train_one(panel, cell, seed, cfg: SACConfig, bc_state, log=print):
    """Train one cell and retain the diagnostics required by the C.6 smoke."""
    agent = FourCellV2SAC(cfg, device=None)
    agent.load_actor(bc_state)
    step0 = evaluate(agent, panel, cell, seed)
    env = FourCellV2Env(panel, cell, seed=seed, partition="train")
    obs = env.reset()
    history, best = [], {"log_wealth": -np.inf, "step": 0, "state": None}
    updates, training_actions = [], []
    alpha_start = float(agent.alpha)
    bad, stopped_at = 0, None
    t0 = time.perf_counter()
    env_steps = 0
    while agent.gradient_steps < cfg.max_gradient_steps:
        if agent.buffer.size < cfg.learning_starts:
            action, _, _ = agent.actor.sample(
                torch.as_tensor(obs, device=agent.device).unsqueeze(0))
            action = action.squeeze(0).detach().cpu().numpy()
        else:
            action = agent.act(obs)
        training_actions.append(np.asarray(action, dtype=np.float64).copy())
        nxt, reward, done, truncated, _ = env.step(action)
        agent.buffer.add(obs, action, reward, nxt, done, truncated)
        env_steps += 1
        obs = env.reset() if (truncated or done) else nxt
        if agent.buffer.size >= cfg.learning_starts:
            for _ in range(cfg.updates_per_env_step):
                updates.append(agent.update())
                if agent.gradient_steps % cfg.validation_interval == 0:
                    ev = evaluate(agent, panel, cell, seed)
                    history.append({"step": agent.gradient_steps,
                                    "log_wealth": ev["log_wealth"],
                                    "mean_exposure": ev["mean_exposure"]})
                    log(f"    [{cell} seed {seed}] step {agent.gradient_steps} "
                        f"log-wealth {ev['log_wealth']:.6f}")
                    if ev["log_wealth"] > best["log_wealth"] + 1e-12:
                        best = {"log_wealth": ev["log_wealth"], "step": agent.gradient_steps,
                                "state": {k: v.detach().cpu().clone()
                                          for k, v in agent.actor.state_dict().items()}}
                        bad = 0
                    elif agent.gradient_steps >= cfg.early_stop_from:
                        bad += 1
                        if bad >= cfg.patience:
                            stopped_at = agent.gradient_steps
                            break
                if agent.gradient_steps >= cfg.max_gradient_steps:
                    break
        if stopped_at is not None:
            break
    elapsed = time.perf_counter() - t0
    if best["state"] is not None:
        agent.actor.load_state_dict(best["state"])
    final = evaluate(agent, panel, cell, seed)

    if not updates:
        raise AssertionError("training completed without a gradient update")
    action_array = np.asarray(training_actions, dtype=np.float64)
    effective_assets = 1.0 / np.square(action_array[:, :cfg.sleeves]).sum(axis=1)
    exposure_saturation = np.logical_or(action_array[:, -1] <= 0.01,
                                        action_array[:, -1] >= 0.99)
    update_summary = {
        "alpha_start": alpha_start,
        "alpha_finish": float(agent.alpha),
        "target_entropy": float(cfg.target_entropy),
        "realized_entropy_mean": float(np.mean([u["realized_entropy"] for u in updates])),
        "realized_entropy_final": float(updates[-1]["realized_entropy"]),
        "actor_loss_mean": float(np.mean([u["actor_loss"] for u in updates])),
        "actor_loss_final": float(updates[-1]["actor_loss"]),
        "critic_loss_mean": float(np.mean([u["critic_loss"] for u in updates])),
        "critic_loss_final": float(updates[-1]["critic_loss"]),
        "alpha_loss_mean": float(np.mean([u["alpha_loss"] for u in updates])),
        "alpha_loss_final": float(updates[-1]["alpha_loss"]),
        "alpha_reached_clamp": bool(any(u["alpha_at_clamp"] for u in updates)),
        "critic_target_gamma": float(updates[-1]["critic_target_gamma"]),
    }
    action_summary = {
        "exposure_saturation_fraction": float(exposure_saturation.mean()),
        "minimum_sleeve_weight": float(action_array[:, :cfg.sleeves].min()),
        "mean_effective_assets": float(effective_assets.mean()),
        "minimum_effective_assets": float(effective_assets.min()),
    }
    counts = agent.buffer.counts()
    terminal_rows = agent.buffer.done[:agent.buffer.size, 0] > 0
    terminal_observations_are_sentinels = bool(
        np.any(terminal_rows)
        and np.count_nonzero(agent.buffer.obs2[:agent.buffer.size][terminal_rows]) == 0)
    all_finite = (finite_tree(update_summary) and finite_tree(action_summary)
                  and finite_tree(step0) and finite_tree(final))
    return {
        "cell": cell, "seed": seed, "step0": step0, "final": final,
        "history": history, "best_step": best["step"], "stopped_at": stopped_at,
        "gradient_steps": agent.gradient_steps, "env_steps": env_steps,
        "elapsed_s": elapsed,
        "seconds_per_1k_steps": elapsed / max(agent.gradient_steps, 1) * 1000,
        "buffer_counts": counts,
        "terminal_observations_are_sentinels": terminal_observations_are_sentinels,
        "gamma_at_use": update_summary["critic_target_gamma"],
        "update_summary": update_summary, "training_action_summary": action_summary,
        "all_finite": all_finite,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--bc-only", action="store_true")
    ap.add_argument("--production", action="store_true")
    ap.add_argument("--teacher", default="clean_c0")
    ap.add_argument("--seeds", type=int, nargs="*", default=[1])
    ap.add_argument("--out", default=str(ROOT / "ROUND_C_smoke_results.md"))
    args = ap.parse_args()
    if args.production:
        raise SystemExit("production is available only through the freeze-validated launcher")
    if args.smoke and args.seeds != [1]:
        raise SystemExit("C.6 is frozen to one matched seed: --seeds 1")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cfg_yaml = load_diagnostic_config()
    print("Building sealed training/validation panel...", flush=True)
    panel = build_panel(cfg_yaml)
    print(f"Panel ready. signature={panel['signature'][:16]}...  "
          f"{len(panel['train_decisions'])} train / {len(panel['validation_decisions'])} "
          f"validation decisions", flush=True)

    bc_path = OUT_ROOT / "shared_teacher.pt"
    if args.bc_only:
        print(f"Fitting non-smoke shared teacher ({args.teacher})...", flush=True)
        _, bc_meta = fit_shared_teacher(panel, bc_path, kind=args.teacher, smoke=False)
        print(f"Teacher fitted: tail MSE {bc_meta['tail_mse']:.6f}, "
              f"best epoch {bc_meta['best_epoch']}, "
              f"{bc_meta['n_weights_floored']} weights floored", flush=True)
        return
    if not bc_path.exists():
        print(f"No teacher found; fitting non-smoke shared teacher ({args.teacher})...", flush=True)
        fit_shared_teacher(panel, bc_path, kind=args.teacher, smoke=False)
    bc_state, bc_meta = load_frozen_teacher(bc_path, panel, args.teacher)
    bc_sha256 = sha256_file(bc_path)
    print(f"Loaded frozen non-smoke teacher: {bc_sha256}", flush=True)

    scfg = SACConfig(seed=args.seeds[0])
    if args.smoke:
        scfg = SACConfig(seed=args.seeds[0], max_gradient_steps=5000,
                         validation_interval=2500, early_stop_from=10 ** 9)

    print("Running cell parity assertion...", flush=True)
    parity = assert_cell_parity(panel)
    print(f"  parity OK over {parity['decisions_checked']} decisions", flush=True)

    results = []
    for cell in RL_CELLS:
        for seed in args.seeds:
            print(f"  training {cell} seed {seed}...", flush=True)
            cell_cfg = SACConfig(**{**scfg.__dict__, "seed": seed})
            results.append(train_one(panel, cell, seed, cell_cfg, bc_state))
    if args.smoke and (len(results) != 2 or {r["cell"] for r in results} != set(RL_CELLS)):
        raise AssertionError("C.6 requires exactly one matched seed and both R0/R1 cells")

    by_cell = {r["cell"]: r for r in results}
    same = evaluation_metrics_bit_identical(by_cell["R0"]["step0"], by_cell["R1"]["step0"])

    lines = ["# ROUND C - integration smoke (C.6)", ""]
    lines.append(f"- torch {torch.__version__}, CUDA available {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        lines.append(f"- device: {torch.cuda.get_device_name(0)}")
    lines.append(f"- panel signature: `{panel['signature']}`")
    lines.append(f"- frozen non-smoke corrected C0 teacher SHA-256: `{bc_sha256}`")
    lines.append(f"- Stage-1: best seed {panel['stage1_meta']['best_seed']}, "
                 f"log-likelihood {panel['stage1_meta']['training_loglik']:.4f}, horizon "
                 f"h{panel['stage1_meta']['horizon']}")
    lines.append(f"- decisions: {len(panel['train_decisions'])} train, "
                 f"{len(panel['validation_decisions'])} validation")
    lines += ["", "## Observation and parity", ""]
    lines.append(f"- Observation dimension: **{OBS_DIM}** (expected 36) - "
                 f"{'PASS' if OBS_DIM == 36 else 'FAIL'}")
    lines.append(f"- Byte equality for dimensions 1-30 across R0/R1: **PASS** over "
                 f"{parity['decisions_checked']} decisions")
    lines.append("- R0 treatment columns exactly zero; R1 posterior triples normalize: **PASS**")
    lines.append(f"- BC independent-actor action parity: **{bc_meta['step0_action_parity']}**")
    lines.append(f"- Teacher: `{bc_meta['teacher']}`, tail MSE {bc_meta['tail_mse']:.6f}, "
                 f"{bc_meta['n_weights_floored']} weights floored at {bc_meta['weight_floor']}")
    fidelity = bc_meta["deterministic_teacher_fidelity"]
    lines.append(f"- Deterministic teacher fidelity: mean/max exposure error "
                 f"{fidelity['mean_absolute_exposure_error']:.8f}/"
                 f"{fidelity['maximum_absolute_exposure_error']:.8f}; mean sleeve L1 error "
                 f"{fidelity['mean_sleeve_weight_L1_error']:.8f}; effective assets actor/exact "
                 f"{fidelity['actor_mean_effective_assets']:.4f}/"
                 f"{fidelity['exact_mean_effective_assets']:.4f}; validation log-wealth "
                 f"difference {fidelity['validation_log_wealth_difference_actor_minus_exact']:.8f}")
    for cell in RL_CELLS:
        s = by_cell[cell]["step0"]
        lines.append(f"- {cell} step-0 post-BC: log wealth {s['log_wealth']:.12f}, "
                     f"mean exposure {s['mean_exposure']:.8f}, turnover {s['total_turnover']:.8f}, "
                     f"mean reward {s['rewards'].mean():.12f}")
    lines.append(f"**Step-0 post-BC metrics across cells: "
                 f"{'PASS - bit-identical' if same else 'FAIL'}**")

    lines += ["", "## Per-cell results", "",
              "| cell | seed | grad steps | env steps | real-env sec/1k updates | "
              "step-0 log wealth | final log wealth | step-0 exposure | final exposure |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for result in results:
        lines.append(f"| {result['cell']} | {result['seed']} | {result['gradient_steps']} | "
                     f"{result['env_steps']} | {result['seconds_per_1k_steps']:.4f} | "
                     f"{result['step0']['log_wealth']:.6f} | "
                     f"{result['final']['log_wealth']:.6f} | "
                     f"{result['step0']['mean_exposure']:.4f} | "
                     f"{result['final']['mean_exposure']:.4f} |")

    lines += ["", "## Buffer, discount, and reward", ""]
    for result in results:
        counts = result["buffer_counts"]
        lines.append(f"- **{result['cell']} seed {result['seed']}**: buffer {counts['size']}, "
                     f"`done` count **{counts['n_done']}**, `truncated` count "
                     f"**{counts['n_truncated']}**; gamma at critic target "
                     f"**{result['gamma_at_use']}**; terminal next-state sentinels "
                     f"**{'PASS' if result['terminal_observations_are_sentinels'] else 'FAIL'}**")
    rewards = np.concatenate([r["final"]["rewards"] for r in results])
    mean_reward = float(rewards.mean())
    mean_penalty = float(np.mean([r["final"]["mean_penalty"] for r in results]))
    penalty_share = mean_penalty / max(abs(mean_reward), 1e-18)
    lines.append(f"- Per-decision reward: mean {mean_reward:.6f}, SD {rewards.std(ddof=1):.6f}, "
                 f"range [{rewards.min():.6f}, {rewards.max():.6f}]")
    lines.append(f"- **Risk-penalty share of absolute mean reward: {penalty_share:.4f}**")

    lines += ["", "## Entropy, losses, and action diagnostics", ""]
    for result in results:
        update = result["update_summary"]
        training = result["training_action_summary"]
        final = result["final"]
        lines.append(f"- **{result['cell']} seed {result['seed']}**: alpha "
                     f"{update['alpha_start']:.8g} -> {update['alpha_finish']:.8g}; "
                     f"realized entropy mean/final "
                     f"{update['realized_entropy_mean']:.6f}/{update['realized_entropy_final']:.6f}; "
                     f"target {update['target_entropy']:.1f}; actor loss mean/final "
                     f"{update['actor_loss_mean']:.6f}/{update['actor_loss_final']:.6f}; "
                     f"critic loss mean/final "
                     f"{update['critic_loss_mean']:.6f}/{update['critic_loss_final']:.6f}; "
                     f"alpha clamp {'HIT' if update['alpha_reached_clamp'] else 'not reached'}")
        lines.append(f"  Training actions: exposure saturation "
                     f"{training['exposure_saturation_fraction']:.6f}; minimum sleeve weight "
                     f"{training['minimum_sleeve_weight']:.8g}; effective assets mean/min "
                     f"{training['mean_effective_assets']:.4f}/{training['minimum_effective_assets']:.4f}. "
                     f"Final validation: saturation {final['exposure_saturation_fraction']:.6f}; "
                     f"minimum sleeve {final['minimum_sleeve_weight']:.8g}; effective assets "
                     f"mean/min {final['mean_effective_assets']:.4f}/"
                     f"{final['minimum_effective_assets']:.4f}.")
        lines.append(f"  All quantities finite: **{'PASS' if result['all_finite'] else 'FAIL'}**")

    lines += ["", "## Hyperparameters", "",
              "| parameter | value | flag | justification |",
              "|---|---|---|---|"]
    for row in hyperparameter_table(scfg):
        lines.append(f"| {row['parameter']} | {row['value']} | {row['flag']} | "
                     f"{row['justification']} |")

    median_seconds = float(np.median([r["seconds_per_1k_steps"] for r in results]))
    projected_seconds = median_seconds * (2 * 10 * 100_000 / 1000)
    lines += ["", "## Sizing", "",
              f"- Median measured **{median_seconds:.4f} s per 1,000 gradient updates** "
              "under the real environment",
              f"- Projected serial 2 cells x 10 seeds x 100k: "
              f"**{projected_seconds / 3600:.2f} hours**", ""]

    failures = []
    if not same:
        failures.append("step-0 BC parity")
    for result in results:
        if result["gamma_at_use"] != 1.0:
            failures.append(f"{result['cell']} gamma")
        if result["buffer_counts"]["n_done"] != 192 or result["buffer_counts"]["n_truncated"] != 0:
            failures.append(f"{result['cell']} terminal/truncation counts")
        if not result["terminal_observations_are_sentinels"]:
            failures.append(f"{result['cell']} terminal next-state sentinel")
        if not result["all_finite"]:
            failures.append(f"{result['cell']} non-finite quantity")
        if result["update_summary"]["alpha_reached_clamp"]:
            failures.append(f"{result['cell']} alpha clamp")
        final = result["final"]
        if (final["exposure_saturation_fraction"] > 0.95
                or final["minimum_effective_assets"] < 1.25):
            failures.append(f"{result['cell']} severe action collapse")
    lines.append(f"## C.6 fail-closed gate: **{'PASS' if not failures else 'FAIL'}**")
    if failures:
        lines.append(f"Failures: {', '.join(failures)}")
    lines.append("")

    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    serializable = []
    for result in results:
        serializable.append({key: value for key, value in result.items()
                             if key not in ("step0", "final")})
    (OUT_ROOT / "smoke_results.json").write_text(
        json.dumps(serializable, indent=2, allow_nan=False), encoding="utf-8")
    print("\n" + "\n".join(lines[:36]), flush=True)
    print(f"\nWrote {args.out}", flush=True)
    if failures:
        raise SystemExit("C.6 correctness gate failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
