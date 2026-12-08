"""Integrity tests for the validation-only regime/allocation bake-off."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.regime_allocator_bakeoff.core import HARD_MAX, STATES, _online_jump, fit_transform, hard_guard, load_inputs

OUT = Path(os.environ.get("REGIME_BAKEOFF_OUTPUT", ROOT / "outputs/regime_allocator_bakeoff")).resolve()
CFG = yaml.safe_load((ROOT / "config/regime_allocator_bakeoff.yaml").read_text(encoding="utf-8"))
ENGINES = ("E1_gaussian_hmm", "E2_student_t_hmm", "E3_gaussian_tvtp_hmm", "E4_causal_jump")
PAIRS = ("P1_exposure_timing", "P2_defensive_rotation", "P3_single_period", "P4_mpc")


def digest(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


class BakeoffIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = json.loads((OUT / "integrity_audit.json").read_text(encoding="utf-8"))
        cls.inputs = load_inputs(CFG)

    def test_hard_rejects_2019(self):
        with self.assertRaisesRegex(ValueError, "DATE GUARD"):
            hard_guard(pd.DatetimeIndex(["2018-12-31", "2019-01-02"]), "synthetic test")

    def test_training_only_transform_and_tuning(self):
        x = pd.DataFrame({"x": [1., 2.]}, index=pd.to_datetime(["2013-12-31", "2014-01-03"]))
        with self.assertRaisesRegex(ValueError, "training boundary"):
            fit_transform(x, pd.Timestamp("2014-01-03"))
        folds = pd.read_csv(OUT / "engine_tuning_folds.csv")
        self.assertLessEqual(pd.to_datetime(folds.assess_end).max(), pd.Timestamp("2013-12-31"))
        self.assertTrue(self.audit["training_only_transforms"])

    def test_probability_normalization_and_labels(self):
        for engine in ENGINES:
            b = pd.read_parquet(OUT / f"beliefs/{engine}.parquet")
            self.assertLessEqual(pd.to_datetime(b.signal_date).max(), HARD_MAX)
            for h in ("current", "h1", "h2", "h3", "h4"):
                p = b[[f"p_{h}_{s}" for s in STATES]].to_numpy()
                self.assertTrue(np.isfinite(p).all()); self.assertLess(np.abs(p.sum(1) - 1).max(), 1e-10)
                self.assertGreaterEqual(p.min(), -1e-12); self.assertLessEqual(p.max(), 1 + 1e-12)
            self.assertTrue(b.aligned_state_index.isin(range(3)).all())
            expected = b.aligned_state_index.map(dict(enumerate(STATES)))
            self.assertTrue(expected.equals(b.economic_label))

    def test_no_smoothed_probability_in_actions(self):
        for path in (OUT / "weekly_actions").glob("*.parquet"):
            cols = pd.read_parquet(path).columns
            self.assertFalse(any("smooth" in c.lower() for c in cols))
        self.assertFalse(self.audit["smoothed_probabilities_used"])

    def test_signal_precedes_execution(self):
        for path in (OUT / "weekly_actions").glob("*.parquet"):
            a = pd.read_parquet(path, columns=["signal", "execution"])
            self.assertTrue((pd.to_datetime(a.signal) < pd.to_datetime(a.execution)).all())

    def test_future_append_gates(self):
        self.assertTrue(all(v["passed_gate_during_attempt_4"] for v in self.audit["future_appending_invariance"].values()))
        self.assertTrue(self.audit["jump_online_decoding_invariance"]["passed_gate_during_attempt_4"])
        # Direct unit proof of the online recursion's prefix invariance.
        rng = np.random.default_rng(7); x = rng.normal(size=(40, 3)); mu = rng.normal(size=(3, 3))
        p_full, s_full, _ = _online_jump(x, mu, 2., 1.5)
        p_prefix, s_prefix, _ = _online_jump(x[:23], mu, 2., 1.5)
        np.testing.assert_array_equal(s_full[:23], s_prefix); np.testing.assert_allclose(p_full[:23], p_prefix, atol=0, rtol=0)

    def test_exact_c0_reuse(self):
        self.assertTrue(all(self.audit["exact_c0_reuse"].values()))

    def test_u0_ub_calendar_and_shadow_parity(self):
        self.assertTrue(self.inputs["calendar_common"].equals(self.inputs["ub"].index))
        self.assertEqual(len(self.inputs["calendar_dropped"]), 0)
        self.assertTrue(self.audit["native_u0_shadow_paths_byte_exact"])

    def test_forced_zero_bond_parity(self):
        parity = pd.read_csv(OUT / "forced_zero_bond_parity.csv")
        self.assertEqual(len(parity), 32); self.assertTrue(parity.passed.all())
        self.assertEqual(parity.max_abs_return_difference.max(), 0.)

    def test_constraints_and_cost_reconciliation(self):
        for path in (OUT / "weekly_actions").glob("*.parquet"):
            a = pd.read_parquet(path)
            risky = a[[c for c in a if c.startswith("posttrade_") and c != "posttrade_cash"]].to_numpy()
            cash = a.posttrade_cash.to_numpy()
            self.assertGreaterEqual(risky.min(), -1e-9); self.assertLessEqual(risky.sum(1).max(), 1 + 1e-8)
            np.testing.assert_allclose(risky.sum(1) + cash, 1., atol=1e-8, rtol=0)
            stem = path.stem; d = pd.read_parquet(OUT / f"daily_paths/{stem}.parquet")
            self.assertAlmostEqual(float(a.cost_dollars.sum()), float(d.cost_dollars.sum()), places=10)

    def test_deterministic_hashes(self):
        for key, record in self.audit["deterministic_rerun"].items():
            u, e, p, c = key.split("|"); d = pd.read_parquet(OUT / f"daily_paths/{u}__{e}__{p}__{c}.parquet")
            self.assertEqual(digest(np.round(d.net_simple_return.to_numpy(), 12)), record["rounded_12dp_return_sha256"])
        self.assertTrue(all(v["passed_gate_during_attempt_4"] for v in self.audit["stage1_deterministic_rerun"].values()))

    def test_solver_reporting(self):
        s = json.loads((OUT / "solver_log.json").read_text(encoding="utf-8"))
        self.assertIn("statuses", s); self.assertIn("failures", s); self.assertIn("fallbacks", s); self.assertIn("warnings", s)
        self.assertTrue(all("residual" in row and "success" in row for row in s["statuses"]))
        self.assertEqual(s["failures"], self.audit["solver_failures"]); self.assertEqual(s["fallbacks"], self.audit["fallback_activations"])

    def test_returns_are_complete_finite_and_guarded(self):
        paths = list((OUT / "daily_paths").glob("*.parquet")); self.assertEqual(len(paths), 96)
        for path in paths:
            d = pd.read_parquet(path)
            self.assertLessEqual(pd.to_datetime(d.date).max(), HARD_MAX)
            self.assertTrue(np.isfinite(d[["gross_simple_return", "net_simple_return", "wealth"]]).all().all())
            self.assertTrue((1 + d.net_simple_return > 0).all())
        self.assertFalse(self.audit["asset_return_imputation"]); self.assertFalse(self.audit["nonfinite_portfolio_returns"])

    def test_registry_and_bootstrap_contract(self):
        registry = json.loads((OUT / "experiment_registry.json").read_text(encoding="utf-8"))
        self.assertEqual(sum(r.get("status") == "completed" for r in registry), 32)
        boot = json.loads((OUT / "portfolio_bootstrap.json").read_text(encoding="utf-8"))
        self.assertEqual(len(boot), 32); self.assertTrue(all(r["draws"] == 5000 and r["mean_block_length_days"] == 21 for r in boot))
        self.assertTrue(all(0 <= r["raw_p"] <= 1 for r in boot))

    def test_data_are_not_imputed(self):
        self.assertFalse(self.inputs["u0_shadow"].isna().any().any()); self.assertFalse(self.inputs["ub"].isna().any().any())
        self.assertFalse(self.audit["asset_return_imputation"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
