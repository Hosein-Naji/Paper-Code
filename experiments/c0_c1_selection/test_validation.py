"""Focused integrity tests for the isolated validation-only C0/C1 experiment."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.c0_c1_selection.run_validation import (  # noqa: E402
    DEFAULT_CONFIG,
    assert_panel_is_validation_only,
    hard_date_guard,
)
from src.rl.four_cell_v2_conventional import clean_conventional_spec, conventional_exposures  # noqa: E402
from src.rl.four_cell_v2_panel import build_panel  # noqa: E402


def expect_failure(fn, message):
    try:
        fn()
    except (ValueError, AssertionError):
        return
    raise AssertionError(message)


def main():
    cfg = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    assert cfg["validation_end"] == "2018-12-31"
    expect_failure(
        lambda: hard_date_guard(pd.to_datetime(["2018-12-31", "2019-01-02"]), "synthetic"),
        "date guard accepted a 2019 date",
    )

    panel = build_panel(use_cache=True)
    assert_panel_is_validation_only(panel)
    assert pd.Timestamp(panel["dates"].max()) == pd.Timestamp("2018-12-31")
    assert len(panel["validation_decisions"]) > 250

    spec = clean_conventional_spec(panel, target_vol=cfg["target_volatility"])
    frozen = np.tile(spec["c0_probability"], (len(panel["conventional_h1"]), 1))
    exposures = conventional_exposures(panel, spec, c1_probabilities=frozen)
    assert np.array_equal(exposures["C0"], exposures["C1"])
    assert np.all(exposures["C0"] >= 0.0) and np.all(exposures["C0"] <= 1.0)
    assert np.isclose(spec["weights"].sum(), 1.0)
    assert np.min(spec["weights"]) >= -1e-12
    assert np.max(spec["weights"]) <= cfg["risky_weight_cap"] + 1e-10
    print("ALL C0/C1 VALIDATION-ONLY TESTS PASSED")


if __name__ == "__main__":
    main()
