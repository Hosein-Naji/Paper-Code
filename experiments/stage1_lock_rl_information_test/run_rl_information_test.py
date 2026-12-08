"""Explicit, resumable launcher for the 12-job Stage-1 RL information experiment.

The module is safe to parse and invoke with --help without importing Torch. Torch and all
learning code are imported only after --execute-rl is supplied.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "stage1_lock_rl_information_test"
ARMS = ("R0_BASE", "R0_RAW", "R1_REGIME", "R1_BOTH")
SEEDS = (11, 23, 47)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(value, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def stdlib_preflight() -> tuple[dict, str]:
    lock_path = OUT / "stage1_final_lock.json"
    registry_path = OUT / "rl_registry_prepared.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if lock["status"] != "STAGE1_CLOSED_RL_INFORMATION_TEST_FROZEN":
        raise ValueError("Stage-1 lock not frozen")
    if Path(lock["canonical_project_root"]).resolve() != ROOT.resolve():
        raise ValueError("canonical project root mismatch")
    if lock["hard_max_date"] != "2018-12-31":
        raise ValueError("hard date maximum drift")
    if registry["arms"] != list(ARMS) or registry["seeds"] != list(SEEDS) or registry["expected_jobs"] != 12:
        raise ValueError("arm/seed registry drift")
    for name, expected in lock["files"].items():
        path = OUT / name
        if not path.exists() or digest(path) != expected:
            raise ValueError(f"locked artifact mismatch: {name}")
    for name, expected in registry["source_hashes"].items():
        path = ROOT / Path(name)
        if not path.exists() or digest(path) != expected:
            raise ValueError(f"source/configuration mismatch: {name}")
    return registry, digest(lock_path)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run the frozen four-arm U1 SAC information test")
    p.add_argument("--execute-rl", action="store_true", help="required acknowledgement before any learning import")
    p.add_argument("--resume", action="store_true", help="resume only hash-compatible current-experiment checkpoints")
    p.add_argument("--workers", type=int, default=1, choices=(1, 2), help="parallel jobs; conservative default is one")
    p.add_argument("--arm", choices=ARMS, help="optional single-arm fallback")
    p.add_argument("--seed", type=int, choices=SEEDS, help="optional single-seed fallback")
    p.add_argument("--validate-only", action="store_true", help="run Torch-free panel/environment checks only")
    return p


def main():
    args = parser().parse_args()
    if (args.arm is None) != (args.seed is None):
        raise SystemExit("--arm and --seed must be supplied together")
    registry, lock_sha = stdlib_preflight()
    if args.validate_only:
        from experiments.stage1_lock_rl_information_test.information_runtime import build_locked_panel, InformationEnv
        import numpy as np
        panel = build_locked_panel()
        envs = [InformationEnv(panel, arm, seed=0, partition="validation", episode_decisions=2) for arm in ARMS]
        observations = [env.reset(start=0) for env in envs]
        action = np.r_[np.full(13, 1 / 13), 0.5]
        steps = [env.step(action) for env in envs]
        if not all(np.array_equal(steps[0][4]["net_returns"], s[4]["net_returns"]) for s in steps[1:]):
            raise AssertionError("environment reward paths differ across information arms")
        print(json.dumps({"status": "validation_only", "panel_signature": panel["signature"],
                          "observation_dimensions": [len(o) for o in observations],
                          "action_dimension": 14, "learning_imported": False}, indent=2))
        return
    if not args.execute_rl:
        raise SystemExit("RL not launched. Supply --execute-rl only when ready to start the frozen jobs.")

    # Import order is deliberate on Windows: Torch loads before NumPy/Pandas numerical runtimes.
    from experiments.stage1_lock_rl_information_test import rl_training_runtime as training
    from experiments.stage1_lock_rl_information_test.information_runtime import build_locked_panel
    panel = build_locked_panel()
    teacher = training.prepare_teacher(panel, registry, lock_sha, args.resume)
    tasks = [(args.arm, args.seed)] if args.arm else [(arm, seed) for arm in ARMS for seed in SEEDS]
    launch = {"schema": "rl_information_launch/v1", "lock_sha256": lock_sha,
              "panel_signature": panel["signature"], "teacher_sha256": digest(teacher),
              "tasks": [{"arm": a, "seed": s} for a, s in tasks], "workers": args.workers,
              "resume": args.resume, "training_from_scratch_for_U1": True,
              "old_U0_checkpoint_reuse": False}
    atomic_json(launch, OUT / "rl_runs" / "launch_manifest.json")
    completed = []
    if args.workers == 1:
        for arm, seed in tasks:
            name, status = training.train_one(panel, registry, lock_sha, teacher, arm, seed, args.resume)
            print(f"{name}: {status}", flush=True); completed.append(name)
    else:
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
            futures = [pool.submit(training.train_one, panel, registry, lock_sha, teacher, arm, seed, args.resume)
                       for arm, seed in tasks]
            for future in concurrent.futures.as_completed(futures):
                name, status = future.result(); print(f"{name}: {status}", flush=True); completed.append(name)
    atomic_json({"status": "complete", "lock_sha256": lock_sha, "completed": sorted(completed),
                 "task_count": len(tasks)}, OUT / "rl_runs" / ("production_complete.json" if len(tasks) == 12 else
                                                                f"partial_complete_{args.arm}_seed{args.seed}.json"))
    print(f"RL INFORMATION TEST COMPLETE: {len(completed)}/{len(tasks)} jobs", flush=True)


if __name__ == "__main__":
    main()
