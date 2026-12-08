"""Non-learning contract tests for the frozen Stage-1/RL information package."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.stage1_lock_rl_information_test.information_runtime import (
    ARMS, InformationEnv, build_locked_panel, validate_locks,
)

OUT = ROOT / "outputs" / "stage1_lock_rl_information_test"
HERE = Path(__file__).resolve().parent


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def main():
    started = time.perf_counter()
    checks = []

    def check(name, condition, detail=""):
        passed = bool(condition)
        checks.append({"name": name, "pass": passed, "detail": "" if passed else str(detail)})
        if not passed:
            raise AssertionError(f"{name}: {detail}")

    torch_before = "torch" in sys.modules
    checked = validate_locks()
    panel = build_locked_panel()
    lock, registry = checked["final_lock"], checked["registry"]
    provenance, obs_schema = load("stage1_signal_provenance.json"), load("observation_schema.json")
    seeds = load("paired_seed_plan.json")
    reconciliation = load("c0_c1_reconciliation.json")
    benchmark_lock = load("benchmark_lock.json")
    integrity = load("integrity_audit.json")

    check("stage1_closed", lock["stage1_search_closed"] and lock["status"] == "STAGE1_CLOSED_RL_INFORMATION_TEST_FROZEN")
    check("registry_frozen_before_execution", registry["status"] == "frozen_not_executed" and registry["completed_jobs"] == 0)
    check("paired_seed_cross_product", seeds["seeds"] == [11, 23, 47] and len(seeds["jobs"]) == 12 and
          {(j["arm"], j["seed"]) for j in seeds["jobs"]} == {(a, s) for a in ARMS for s in (11, 23, 47)})
    check("common_dimensions", panel["obs_dim"] == 49 and panel["action_dim"] == 14 and obs_schema["total_dimension"] == 49)
    check("u1_contract", panel["sleeves"][-1] == "VUSTX" and len(panel["sleeves"]) == 13 and
          checked["universe"]["cash_weight"] == "1 - exposure")

    envs = {arm: InformationEnv(panel, arm, seed=0, partition="validation", episode_decisions=2) for arm in ARMS}
    observations = {arm: env.reset(start=0) for arm, env in envs.items()}
    check("all_observations_finite", all(o.shape == (49,) and np.isfinite(o).all() for o in observations.values()))
    check("B_identical", all(np.array_equal(observations["R0_BASE"][:17], o[:17]) for o in observations.values()))
    check("previous_policy_identical", all(np.array_equal(observations["R0_BASE"][35:], o[35:]) for o in observations.values()))
    check("inactive_X_exact_zero", np.count_nonzero(observations["R0_BASE"][17:34]) == 0 and
          np.count_nonzero(observations["R1_REGIME"][17:34]) == 0)
    check("active_X_exact_match", np.array_equal(observations["R0_RAW"][17:34], observations["R1_BOTH"][17:34]) and
          np.array_equal(observations["R0_RAW"][17:34], panel["X"][panel["validation_decisions"][0]]))
    check("inactive_z_exact_zero", observations["R0_BASE"][34] == 0 and observations["R0_RAW"][34] == 0)
    check("active_z_exact_match", observations["R1_REGIME"][34] == observations["R1_BOTH"][34] ==
          panel["z"][panel["validation_decisions"][0], 0])
    check("no_arm_identifier_or_mask", not obs_schema["arm_identifier_in_observation"] and not obs_schema["mask_channel_present"])

    action = np.r_[np.full(13, 1 / 13), 0.5]
    steps = {arm: env.step(action) for arm, env in envs.items()}
    reference = steps["R0_BASE"]
    check("identical_environment_path", all(np.array_equal(reference[4]["net_returns"], value[4]["net_returns"])
                                             and reference[1] == value[1] for value in steps.values()))
    check("valid_action_semantics", np.isclose(reference[4]["weights"].sum(), 1) and
          np.all(reference[4]["weights"] >= 0) and reference[4]["exposure"] == 0.5)

    signal = pd.read_csv(OUT / "stage1_signal_weekly.csv", parse_dates=["signal_date", "execution_date"])
    check("signal_strictly_precedes_execution", (signal.signal_date < signal.execution_date).all())
    check("hard_date_max", signal.execution_date.max() <= pd.Timestamp("2018-12-31") and
          pd.DatetimeIndex(panel["dates"]).max() <= pd.Timestamp("2018-12-31"))
    check("training_only_detector", provenance["calibration"]["fit_end"] == "2013-12-31" and
          "no smoothing or recalibration" in provenance["validation_recursion"])
    check("exact_s1_restarts", [x["seed"] for x in provenance["all_restarts"]] == [11, 23, 37, 47, 59] and
          len(provenance["feature_order"]) == 17)
    check("qualified_integrity_disclosed", integrity["status"] == "qualified_pass" and
          integrity["manual_provenance_inspection_incident"]["status"] == "boundary_breach_disclosed")

    recon_text = json.dumps(reconciliation, sort_keys=True)
    check("c0_discrepancy_reconciled", "252" in recon_text and "52" in recon_text and "no-trade" in recon_text.lower())
    benchmark_text = json.dumps(benchmark_lock, sort_keys=True)
    check("french_market_proxy_named", "Mkt-RF" in benchmark_text and "S&P" in benchmark_text)

    launcher = (HERE / "run_rl_information_test.py").read_text(encoding="utf-8")
    tree = ast.parse(launcher)
    top_imports = {alias.name for node in tree.body if isinstance(node, ast.Import) for alias in node.names}
    top_from = {node.module for node in tree.body if isinstance(node, ast.ImportFrom)}
    check("launcher_no_top_level_torch", "torch" not in top_imports and "torch" not in top_from)
    check("explicit_execution_acknowledgement", "--execute-rl" in launcher and "if not args.execute_rl" in launcher)
    training_source = (HERE / "rl_training_runtime.py").read_text(encoding="utf-8")
    check("resume_hash_guards", all(token in training_source for token in
          ("run_hash", "lock_sha256", "panel_signature", "teacher_sha256", "obs_dim", "action_dim")))
    analyzer = (HERE / "analyze_rl_information_test.py").read_text(encoding="utf-8")
    check("analysis_refuses_incomplete", "if errors and not allow_partial" in analyzer and "--allow-partial" in analyzer)
    check("no_learning_imported", not torch_before and "torch" not in sys.modules)
    check("no_optimizer_or_update", integrity["optimizer_or_policy_update_performed"] is False)

    help_run = subprocess.run([sys.executable, str(HERE / "run_rl_information_test.py"), "--help"],
                              cwd=ROOT, text=True, capture_output=True, timeout=30)
    check("launcher_help_is_safe", help_run.returncode == 0 and "--execute-rl" in help_run.stdout, help_run.stderr)

    result = {"status": "pass", "checks": checks, "passed": len(checks), "total": len(checks),
              "runtime_seconds": time.perf_counter() - started,
              "learning_imported_or_executed": False,
              "commands": [
                  "py -3.12 -m py_compile experiments/stage1_lock_rl_information_test/*.py",
                  "py -3.12 experiments/stage1_lock_rl_information_test/prepare_information_test.py",
                  "py -3.12 experiments/stage1_lock_rl_information_test/test_preparation.py",
                  "py -3.12 experiments/stage1_lock_rl_information_test/run_rl_information_test.py --validate-only",
              ]}
    (OUT / "test_results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "pass", "passed": len(checks), "total": len(checks)}, indent=2))


if __name__ == "__main__":
    main()
