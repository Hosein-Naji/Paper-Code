"""AST/text-only RL preparation checks. Never imports the RL runner/runtime/model/environment."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "experiments" / "regime_rl_screening" / "run_rl_screen.py"
RUNTIME = ROOT / "experiments" / "regime_rl_screening" / "rl_runtime.py"
CONFIG = ROOT / "config" / "regime_rl_screening.yaml"
OUT = ROOT / "outputs" / "regime_rl_screening"


def require(condition, message):
    if not condition: raise AssertionError(message)


def main():
    runner_text = RUNNER.read_text(encoding="utf-8")
    runtime_text = RUNTIME.read_text(encoding="utf-8")
    runner_tree = ast.parse(runner_text, filename=str(RUNNER))
    runtime_tree = ast.parse(runtime_text, filename=str(RUNTIME))
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    checks = {}
    def check(name, condition, message): require(condition, message); checks[name] = True
    check("five_configurations", cfg["rl"]["configurations"] ==
          ["RL_U0_BASE", "RL_UB_BASE", "RL_UB_E1", "RL_UB_E2", "RL_UB_E3"], "configuration drift")
    check("exact_seeds", cfg["rl"]["seeds"] == [11, 23, 47], "seed drift")
    check("fifteen_runs", cfg["rl"]["expected_runs"] == 15, "run-count drift")
    check("hard_max_2018", 'HARD_MAX = pd.Timestamp("2018-12-31")' in runtime_text and
          'filters = [("date", ">=",' in runtime_text and '("date", "<=", HARD_MAX)' in runtime_text,
          "hard date predicate missing")
    check("no_smoothed_probability", "smooth" not in runtime_text.lower(), "smoothed probability reference found")
    check("one_scalar_slot", 'parts.append(np.array([value], np.float32))' in runtime_text,
          "UB scalar slot is not exactly one value")
    check("base_slot_exact_zero", 'value = 0.0 if self.config_id == "RL_UB_BASE"' in runtime_text,
          "UB baseline slot is not structural zero")
    check("comparable_semantic", cfg["rl"]["regime_semantic"] ==
          "H1_belief_implied_annualized_market_variance", "regime semantic drift")
    check("training_only_scaling", '"fit_end": str(TRAIN_END.date()), "training_only": True' in runtime_text,
          "training-only scaling assertion absent")
    check("signal_before_action", '"completed-week close t; first action/execution is next trading day t+1"' in runtime_text,
          "causal availability documentation absent")
    check("ub_shape_32", 'panels["UB"]["obs_dim"] != 32' in runner_text, "UB shape guard absent")
    check("common_ub_architecture", 'panel["obs_dim"], sleeves=panel["n_sleeves"]' in runner_text,
          "architecture is not panel-shape controlled")
    check("canonical_sac_reuse", "from src.rl.four_cell_v2_sac import FourCellV2SAC, SACConfig" in runner_text,
          "canonical SAC not reused")
    check("canonical_actor_reuse", "from src.rl.four_cell_v2_actor import DirectSimplexExposureActor" in runner_text,
          "canonical actor not reused")
    torch_import = runner_text.index("import torch")
    numpy_import = runner_text.index("import numpy as np")
    pandas_import = runner_text.index("import pandas as pd")
    check("windows_torch_import_order", torch_import < numpy_import and torch_import < pandas_import,
          "Torch must import before NumPy/Pandas on this Windows environment")
    check("canonical_reward_cost", 'cost_rate=0.001, reward_gamma=5.0' in runtime_text and
          'np.log1p(net) - 0.5 * self.reward_gamma' in runtime_text, "reward/cost drift")
    check("no_leverage_short", 'exposure = float(np.clip(action[-1], 0.0, 1.0))' in runtime_text and
          'weights = np.clip(action[:self.n], 0.0, None)' in runtime_text, "constraint guard missing")
    check("training_tail_selection", 'ScreeningEnv(panel, config_id, seed, "selection"' in runner_text and
          '"validation"' not in runner_text[runner_text.index("while agent.gradient_steps"):runner_text.index("if loop[\"best_state\"] is None")],
          "validation appears in checkpoint-selection loop")
    check("explicit_execution_ack", 'if not args.execute_rl' in runner_text, "explicit execution acknowledgement missing")
    check("resume_checkpoints", 'latest_checkpoint.pt' in runner_text and '--resume' in runner_text,
          "resume contract absent")
    check("complete_seed_guard", 'incomplete or corrupt run' in runner_text and 'expected_runs": 15' in runner_text,
          "complete coverage guard absent")
    check("paired_seed_evaluation", 'paired_seed_differences.csv' in runner_text and 'VUSTX_universe_effect' in runner_text,
          "paired evaluation absent")
    check("primary_metric", '"rf_excess_sharpe"' in runner_text and
          cfg["outputs"]["rl"] == "outputs/regime_rl_screening/rl", "primary metric/output drift")
    check("ast_only_no_execution", isinstance(runner_tree, ast.Module) and isinstance(runtime_tree, ast.Module),
          "AST parse failed")
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"schema": "regime_rl_static_check/v1", "status": "pass", "checks": checks,
              "check_count": len(checks), "runner_imported": False, "runtime_imported": False,
              "environment_initialized": False, "model_initialized": False, "rl_seed_executed": False}
    (OUT / "rl_static_check.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    prepared = {"schema": "regime_rl_registry_prepared/v1", "status": "prepared_not_executed",
                "expected_runs": 15, "completed_runs": 0,
                "configurations": cfg["rl"]["configurations"], "seeds": cfg["rl"]["seeds"],
                "primary_metric": "net_RF_excess_Sharpe", "hard_max_date": "2018-12-31",
                "runner_imported": False, "runtime_imported": False, "rl_seed_executed": False,
                "source_hashes": {str(path.relative_to(ROOT)): digest(path)
                                  for path in (CONFIG, RUNNER, RUNTIME)}}
    (OUT / "rl_registry_prepared.json").write_text(json.dumps(prepared, indent=2, sort_keys=True), encoding="utf-8")
    print(f"RL STATIC CHECK PASS: {len(checks)} checks; no RL module imported or executed")


if __name__ == "__main__": main()
