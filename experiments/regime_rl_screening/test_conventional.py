"""Non-RL integrity tests for completed corrected conventional outputs."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "regime_rl_screening" / "conventional"


class ConventionalIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = yaml.safe_load((ROOT / "config" / "regime_rl_screening.yaml").read_text(encoding="utf-8"))
        cls.summary = pd.read_csv(OUT / "portfolio_summary.csv")

    def test_date_ceiling_and_signal_before_action(self):
        for path in (OUT / "daily_paths").glob("*.parquet"):
            frame = pd.read_parquet(path, columns=["date"])
            self.assertLessEqual(pd.Timestamp(frame.date.max()), pd.Timestamp("2018-12-31"), path.name)
        for path in (OUT / "weekly_actions").glob("*.parquet"):
            frame = pd.read_parquet(path, columns=["signal", "execution"])
            self.assertTrue((pd.to_datetime(frame.signal) < pd.to_datetime(frame.execution)).all(), path.name)

    def test_primary_metric_and_active_selection(self):
        tuning = pd.read_csv(OUT / "optimizer_training_folds.csv")
        self.assertEqual(set(tuning.selection_metric), {"net_RF_excess_Sharpe"})
        chosen = json.loads((OUT / "selected_hyperparameters.json").read_text(encoding="utf-8"))["optimizer"]
        self.assertEqual(chosen["selection_metric"], "net_RF_excess_Sharpe")
        self.assertTrue(chosen["shared_by_H1_and_H4"])
        self.assertIn(0.0, self.cfg["portfolio"]["quadratic_turnover_grid"])
        row = tuning[(tuning.mean_shrinkage == chosen["mean_shrinkage"]) &
                     (tuning.risk_aversion == chosen["risk_aversion"]) &
                     (tuning.quadratic_turnover == chosen["quadratic_turnover"])].iloc[0]
        self.assertTrue(bool(row.active_in_every_fold_engine_universe_horizon))
        self.assertGreater(row.minimum_average_risky_exposure,
                           self.cfg["portfolio"]["active_min_average_risky_exposure"])

    def test_engine_scope_and_complete_strategy_grid(self):
        self.assertNotIn("E4_causal_jump", set(self.summary.engine))
        self.assertEqual(set(self.summary.engine), {"E1_gaussian_hmm", "E2_student_t_hmm", "E3_gaussian_tvtp_hmm"})
        self.assertEqual(len(self.summary), 54)
        self.assertFalse(self.summary.rf_excess_sharpe.isna().any())

    def test_solver_constraints_and_accounting(self):
        solver = json.loads((OUT / "solver_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(solver["failures"], 0); self.assertEqual(solver["fallbacks"], 0)
        self.assertLessEqual(solver["max_constraint_residual"], 1e-7)
        for path in (OUT / "daily_paths").glob("*.parquet"):
            frame = pd.read_parquet(path)
            reconciled = (1.0 - frame.transaction_cost) * (1.0 + frame.gross_simple_return) - 1.0
            error = np.max(np.abs(frame.net_simple_return - reconciled))
            self.assertLessEqual(error, 5e-16, path.name)
            weight_cols = [c for c in frame if c.startswith("weight_before_return_")]
            self.assertGreaterEqual(frame[weight_cols].to_numpy().min(), -1e-10)
            self.assertLessEqual(frame[weight_cols].sum(axis=1).max(), 1 + 1e-8)

    def test_training_only_scalers_and_causal_probabilities(self):
        for path in (OUT / "signal_scalers").glob("*.json"):
            value = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(value["training_only"]); self.assertLessEqual(value["fit_end"], "2013-12-31")
        for path in (OUT / "beliefs").glob("*.parquet"):
            columns = pd.read_parquet(path).columns
            self.assertFalse(any("smooth" in c.lower() for c in columns))

    def test_deterministic_reproduction(self):
        values = json.loads((OUT / "stage1_reproduction.json").read_text(encoding="utf-8"))
        self.assertEqual(len(values), 3)
        self.assertTrue(all(x["deterministic_reproduction"] for x in values))
        self.assertTrue(all(x["maximum_absolute_probability_difference"] <= x["reproduction_tolerance"] for x in values))

    def test_stage1_downside_and_fold_stability_coverage(self):
        forecast = pd.read_csv(OUT / "stage1_forecast_diagnostics.csv")
        self.assertEqual(set(forecast.horizon_weeks), {1, 2, 4})
        self.assertIn("high_variance_event_brier", forecast)
        self.assertIn("downside_event_brier", forecast)
        state = pd.read_csv(OUT / "stage1_state_stability.csv")
        self.assertEqual(set(state.period), {"training", "validation", "fold_1", "fold_2", "fold_3"})

    def test_anchor_c0_is_engine_invariant(self):
        rows = self.summary[(self.summary.family == "gradual_spread_60_40") & (self.summary.cell == "C0")]
        self.assertEqual(len(rows), 3)
        self.assertLess(rows.rf_excess_sharpe.max() - rows.rf_excess_sharpe.min(), 1e-12)

    def test_registry_complete(self):
        value = json.loads((OUT / "conventional_registry.json").read_text(encoding="utf-8"))
        self.assertEqual(value["status"], "complete"); self.assertEqual(value["maximum_loaded_date"], "2018-12-31")
        self.assertEqual(value["primary_metric"], "net_RF_excess_Sharpe")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ConventionalIntegrity)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    payload = {"tests_run": result.testsRun, "failures": len(result.failures),
               "errors": len(result.errors), "successful": result.wasSuccessful(),
               "rl_imported_or_executed": False}
    (OUT / "test_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    raise SystemExit(0 if result.wasSuccessful() else 1)
