"""Synthetic known-answer tests for the Generation-3 result pipeline."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.four_cell_v2_results import (
    crisis_window_table, exposure_by_state, paired_seed_differences,
    performance_metrics, plot_c0_c1_mechanism, plot_contrast_forest,
    plot_event_study, plot_exposure_by_state, plot_exposure_paths,
    plot_sleeve_heatmap, plot_wealth_and_drawdown, regime_forecast_accuracy,
    seed_distribution_table, summarize_paths, transition_event_study,
)
from src.rl.four_cell_v2_evaluation_panel import build_evaluation_panel


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    print(f"PASS {name}")


def main():
    returns = np.full(252, 0.001)
    metrics = performance_metrics(returns)
    check("terminal wealth known answer", np.isclose(metrics["terminal_wealth"], 1.001 ** 252))
    check("CAGR known answer", np.isclose(metrics["net_cagr"], 1.001 ** 252 - 1.0))
    check("zero drawdown for positive path", metrics["maximum_drawdown"] == 0.0)

    dates = pd.date_range("2020-01-01", periods=6, freq="B")
    daily_rows, weekly_rows = [], []
    for strategy, seeds in (("C0", [0]), ("C1", [0]), ("R0", [1, 2]), ("R1", [1, 2])):
        for seed in seeds:
            for date in dates:
                daily_rows.append({"date": date, "strategy": strategy, "seed": seed,
                                   "net_return": .001 * (1 + seed), "exposure": .4 + .1 * seed})
            for i, date in enumerate(dates[::2]):
                row = {"decision_date": date, "strategy": strategy, "seed": seed,
                       "turnover": .1, "effective_assets": 6.0,
                       "state_h1": i % 3, "exposure": .4 + .1 * seed,
                       "p_h1_high": [0.1, 0.3, 0.8][i]}
                row.update({f"weight_sleeve_{j}": 1 / 12 for j in range(12)})
                weekly_rows.append(row)
    daily, weekly = pd.DataFrame(daily_rows), pd.DataFrame(weekly_rows)
    per_seed = summarize_paths(daily, weekly)
    check("all synthetic paths summarized", len(per_seed) == 6)
    distribution = seed_distribution_table(per_seed)
    check("seed distribution contains all strategies", set(distribution.strategy) == {"C0", "C1", "R0", "R1"})
    state = exposure_by_state(weekly)
    check("state table has three states per strategy", len(state) == 12)
    differences = paired_seed_differences(per_seed, "R0", "C0")
    check("single conventional path broadcasts across RL seeds", list(differences.seed) == [1, 2])

    probabilities = pd.DataFrame({
        "date": dates[:4],
        "p_h1_low": [1, 0, 0, 1], "p_h1_intermediate": [0, 1, 0, 0],
        "p_h1_high": [0, 0, 1, 0],
        "p_current_low": [1, 1, 0, 0], "p_current_intermediate": [0, 0, 1, 0],
        "p_current_high": [0, 0, 0, 1], "state_current": [0, 0, 1, 2],
    })
    accuracy = regime_forecast_accuracy(probabilities)
    check("forecast table has detector and persistence", list(accuracy.series) == ["Regime detector h1", "Persistence benchmark"])

    regime_daily = pd.DataFrame({"date": dates, "state_h1": [0, 0, 2, 2, 1, 1]})
    raw, summary = transition_event_study(daily, regime_daily, pre=1, post=1)
    check("transition event centered at entry into state 2", set(raw.relative_day) == {-1, 0, 1})
    check("event summary contains all strategies", set(summary.strategy) == {"C0", "C1", "R0", "R1"})

    crisis = crisis_window_table(daily, {"test": (dates[1], dates[4])})
    check("crisis table retains every path", len(crisis) == 6)

    fake_inference = {name: {
        "estimate_annualized_mean_daily_net_log_return_difference": i * .01,
        "unadjusted_95": [i * .01 - .02, i * .01 + .02],
    } for i, name in enumerate(("H1", "H2", "H3", "H4"), start=1)}
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        plot_exposure_paths(daily, root / "exposure.png")
        plot_exposure_by_state(state, root / "state.png")
        plot_event_study(summary, root / "event.png")
        plot_wealth_and_drawdown(daily, root / "wealth.png", root / "drawdown.png")
        plot_contrast_forest(fake_inference, root / "forest.png")
        plot_sleeve_heatmap(weekly, root / "heatmap.png")
        plot_c0_c1_mechanism(weekly, root / "mechanism.png")
        check("all eight publication figures render",
              len(list(root.glob("*.png"))) == 8 and all(p.stat().st_size > 0 for p in root.glob("*.png")))

    try:
        build_evaluation_panel("WRONG")
        check("wrong acknowledgement fails before I/O", False)
    except PermissionError:
        check("wrong acknowledgement fails before I/O", True)
    print("ALL GENERATION-3 RESULT TESTS PASSED")


if __name__ == "__main__":
    main()
