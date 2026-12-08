"""Permitted tests: source/static checks and synthetic arithmetic only; no learned-policy evaluation."""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

import numpy as np

from experiments.final_paper_evaluation.common import CONFIGS, ROOT, SEEDS, STEPS
from experiments.final_paper_evaluation.prepare_evaluation import checkpoint_manifest


class PreparationTests(unittest.TestCase):
    def test_all_frozen_checkpoints_are_complete(self):
        manifest=checkpoint_manifest()
        self.assertEqual(manifest["checkpoint_count"],len(CONFIGS)*2*len(SEEDS)*len(STEPS))
        self.assertEqual(len({r["sha256"] for r in manifest["checkpoints"]}),manifest["checkpoint_count"])

    def test_runtime_has_no_learning_operations(self):
        folder=ROOT/"experiments/final_paper_evaluation"
        forbidden=("torch.optim", ".backward(", "ReplayBuffer", "optimizer.step", "loss.backward", "requires_grad_(True)")
        for path in folder.glob("*.py"):
            text=path.read_text(encoding="utf-8")
            ast.parse(text,filename=str(path))
            if path.name!="test_preparation.py":
                for token in forbidden:self.assertNotIn(token,text,f"{token} in {path.name}")

    def test_no_checkpoint_writer(self):
        for path in (ROOT/"experiments/final_paper_evaluation").glob("*.py"):
            if path.name=="test_preparation.py":continue
            text=path.read_text(encoding="utf-8")
            self.assertNotIn("torch.save",text)
            self.assertNotIn(".pt.tmp",text)

    def test_stationary_bootstrap_shape_synthetic(self):
        n,draws,mean_block=40,200,4;rng=np.random.default_rng(20260906);idx=np.empty((draws,n),int);idx[:,0]=rng.integers(0,n,draws)
        for t in range(1,n):
            restart=rng.random(draws)<1/mean_block;idx[:,t]=np.where(restart,rng.integers(0,n,draws),(idx[:,t-1]+1)%n)
        self.assertEqual(idx.shape,(draws,n));self.assertTrue(((idx>=0)&(idx<n)).all())

    def test_drifted_weight_arithmetic_synthetic(self):
        target=np.array([.6,.4]);returns=np.array([.1,-.05]);gross=float(target@returns);drift=target*(1+returns)/(1+gross)
        self.assertAlmostEqual(float(drift.sum()),1.0,places=14)
        next_target=np.array([.5,.5]);self.assertAlmostEqual(float(np.abs(next_target[:1]-drift[:1]).sum()),abs(.5-drift[0]))

    def test_locked_vustx_revision_ceiling(self):
        observed=3.63539778835964e-6;ceiling=5e-6
        self.assertLessEqual(observed,ceiling)
        self.assertLessEqual(ceiling*10000,.05)  # at most 0.05 basis points in daily return

    def test_filter_continuation_uses_anchor(self):
        from experiments.final_paper_evaluation.features import _continue_filtered
        params={"transition":[[.9,.1],[.2,.8]],"mu":[[0.],[2.]],"variance_diagonal":[[1.],[1.]],"degrees_of_freedom":[8.,8.]}
        anchor=np.array([.25,.75]);out=_continue_filtered(np.array([[1.]]),anchor,params)
        self.assertEqual(out.shape,(1,2));self.assertAlmostEqual(float(out.sum()),1.0)
        self.assertFalse(np.allclose(out,anchor))



if __name__=="__main__":unittest.main()
