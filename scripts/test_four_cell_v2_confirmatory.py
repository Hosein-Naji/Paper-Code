"""Known-answer tests for the Generation-3 H1-H3 family and descriptive H4."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.four_cell_v2_confirmatory_inference import (
    ALL_HYPOTHESES, PRIMARY_HYPOTHESES, PROTOCOL, construct_contrasts,
    holm_adjust, infer_contrasts, make_shared_resample_plan, shared_bootstrap_draws,
)


def check(name, condition):
    if not bool(condition):
        raise AssertionError(name)
    print("PASS", name)


def main():
    c0 = np.array([0.01, 0.02, -0.01, 0.03, 0.00])
    c1 = c0 + np.array([0.001, -0.002, 0.003, 0.000, 0.002])
    r0 = np.vstack([c0 + 0.01, c0 + 0.02, c0 + 0.03])
    r1 = np.vstack([r0[0] + 0.004, r0[1] - 0.005, r0[2] + 0.006])
    contrasts = construct_contrasts({"C0": c0, "C1": c1, "R0": r0, "R1": r1})
    check("H2 preserves matched R1-R0 seed rows", np.array_equal(contrasts["H2"], r1 - r0))
    check("H4 is retained as exact descriptive difference-in-differences",
          np.array_equal(contrasts["H4"], (r1 - r0) - (c1 - c0)[None, :]))
    check("fixed primary family is exactly H1-H3", PRIMARY_HYPOTHESES == ("H1", "H2", "H3"))
    check("H4 is outside the Holm family",
          PROTOCOL["multiplicity"]["excluded_secondary"] == ["H4"])

    plan = make_shared_resample_plan(3, 5, 64, 3, 77)
    draws = shared_bootstrap_draws(contrasts, plan, annualization=252, batch_size=7)
    seeds, days = plan["seed_indices"][0], plan["time_indices"][0]
    manual = 252 * np.mean((r1[seeds][:, days] - r0[seeds][:, days]))
    check("shared seed/time draw reproduces paired H2", np.isclose(draws["H2"][0], manual))

    adjusted = holm_adjust({"H1": 0.01, "H2": 0.04, "H3": 0.03, "H4": 0.0001})
    check("Holm known answer uses m=3 and ignores H4",
          adjusted == {"H1": 0.03, "H2": 0.06, "H3": 0.06})
    inference, audit = infer_contrasts(contrasts, plan)
    check("98.333% simultaneous interval is present for H2",
          "bonferroni_simultaneous_98_333" in inference["H2"])
    check("H1/H3 nulls can never be labeled parity",
          not inference["H1"]["null_result_may_be_called_parity"]
          and not inference["H3"]["null_result_may_be_called_parity"])
    check("H4 discloses representation mismatch and remains descriptive",
          not inference["H4"]["included_in_Holm_family"]
          and "current+h8" in inference["H4"]["representation_mismatch"])
    check("one seed/time plan is shared across all four reported contrasts",
          audit["shared_seed_and_time_resampling_across_all_contrasts"]
          and tuple(draws) == ALL_HYPOTHESES)
    print("ALL GENERATION-3 CONFIRMATORY TESTS PASSED")


if __name__ == "__main__":
    main()
