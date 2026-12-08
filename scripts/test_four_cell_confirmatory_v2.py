#!/usr/bin/env python
"""Focused known-answer tests for the shared-market-time four-cell v2 protocol."""
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # load before numpy, matching repository runtime ordering
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from scripts.evaluate_four_cell_confirmatory_v2 import validate_evaluation_request
from src.four_cell_confirmatory_inference_v2 import (
    HYPOTHESES, PROTOCOL, construct_contrasts, holm_adjust, infer_contrasts,
    make_shared_resample_plan, net_log_returns, shared_bootstrap_draws,
)


def check(name, condition):
    if not bool(condition):
        raise AssertionError(name)
    print("PASS", name)


def main():
    eval_root = os.path.join("outputs", "four_cell", "evaluation")
    exploratory = os.path.join(eval_root, "exploratory")
    confirmatory = os.path.join(eval_root, "confirmatory")
    check("precondition: exploratory output absent", not os.path.exists(exploratory))
    check("precondition: confirmatory output absent", not os.path.exists(confirmatory))

    # Known paths with seed identity retained in every row.
    c0 = np.array([0.01, 0.02, -0.01, 0.03, 0.00], dtype=float)
    c1 = c0 + np.array([0.001, -0.002, 0.003, 0.000, 0.002])
    r0 = np.vstack([c0 + 0.01, c0 + 0.02, c0 + 0.03])
    r1 = np.vstack([r0[0] + 0.004, r0[1] - 0.005, r0[2] + 0.006])
    contrasts = construct_contrasts({"C0": c0, "C1": c1, "R0": r0, "R1": r1})

    check("R0/R1 pairing preserved in H2",
          np.array_equal(contrasts["H2"], r1 - r0))
    expected_h4 = (r1 - r0) - (c1 - c0)[None, :]
    check("H4 exact difference-in-differences", np.array_equal(contrasts["H4"], expected_h4))
    check("C0 common path is broadcast, not independently sampled across seeds",
          np.array_equal(contrasts["H1"], r0 - c0[None, :]) and
          np.array_equal(contrasts["H1"][:, 0], r0[:, 0] - c0[0]))

    plan = make_shared_resample_plan(n_seeds=3, n_days=5, draws=64, mean_block=3, rng_seed=77)
    check("one shared time path per draw has no seed dimension",
          plan["time_indices"].shape == (64, 5) and plan["time_indices"].ndim == 2)
    check("one common matched-seed resample per draw",
          plan["seed_indices"].shape == (64, 3))
    draws = shared_bootstrap_draws(contrasts, plan, annualization=252, batch_size=7)
    # Reconstruct one draw directly: the identical t path is used for all selected rows and policies.
    s, t = plan["seed_indices"][0], plan["time_indices"][0]
    manual_h2 = 252 * np.mean((r1[s][:, t] - r0[s][:, t]))
    manual_h4 = 252 * np.mean((r1[s][:, t] - r0[s][:, t]) - (c1[t] - c0[t])[None, :])
    check("shared time indices reproduce paired H2 draw", np.isclose(draws["H2"][0], manual_h2))
    check("shared time indices reproduce H4 draw with common C0/C1 path",
          np.isclose(draws["H4"][0], manual_h4))
    inference, audit = infer_contrasts(contrasts, plan)
    check("byte-identical time-index hash attested for all hypotheses",
          audit["byte_identical_time_indices_across_hypotheses"] and
          len(set(audit["time_index_sha256_by_hypothesis"].values())) == 1)
    check("plus-one p-values are bounded away from zero",
          all(v["unadjusted_two_sided_bootstrap_pvalue"] >= 1 / 65 for v in inference.values()))

    simple = np.array([0.10, -0.20, 0.0, 0.05])
    check("net log-return conversion is exact",
          np.array_equal(net_log_returns(simple), np.log1p(simple)))
    try:
        net_log_returns(np.array([0.0, -1.0]))
    except ValueError:
        invalid_log_rejected = True
    else:
        invalid_log_rejected = False
    check("invalid simple return rejected before log conversion", invalid_log_rejected)

    known = holm_adjust({"H1": 0.01, "H2": 0.04, "H3": 0.03, "H4": 0.20})
    expected = {"H1": 0.04, "H2": 0.09, "H3": 0.09, "H4": 0.20}
    check("Holm known-answer adjustment", all(np.isclose(known[k], expected[k]) for k in HYPOTHESES))

    check("validation request remains permitted without holdout acknowledgement",
          validate_evaluation_request("validation", False) == "val")
    try:
        validate_evaluation_request("confirmatory", False)
    except SystemExit:
        gated = True
    else:
        gated = False
    check("confirmatory evaluation remains gated", gated)
    check("protocol fixes full matched seed set", PROTOCOL["matched_seeds"] == list(range(1, 11)))
    check("protocol fixes H1-H4 as one primary family",
          tuple(PROTOCOL["multiplicity"]["family"]) == HYPOTHESES)
    check("protocol fixes 10,000 draws and 21-day shared blocks",
          PROTOCOL["bootstrap"]["draws"] == 10000 and
          PROTOCOL["bootstrap"]["expected_block_length_trading_days"] == 21 and
          PROTOCOL["bootstrap"]["common_time_path_across_seeds_policies_hypotheses"] is True)

    check("test generated no exploratory output", not os.path.exists(exploratory))
    check("test generated no confirmatory output", not os.path.exists(confirmatory))
    print("ALL FOUR-CELL CONFIRMATORY V2 TESTS PASSED")


if __name__ == "__main__":
    main()
