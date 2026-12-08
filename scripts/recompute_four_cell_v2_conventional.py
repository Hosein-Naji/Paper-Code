"""Documentation-only corrected clean C0/C1 validation metrics; never opens evaluation data."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.four_cell_v2_diagnostic import load_diagnostic_config
from src.rl.four_cell_v2_conventional import (
    clean_conventional_spec, path_metrics, simulate_conventional_validation,
)
from src.rl.four_cell_v2_panel import build_panel


def main():
    panel = build_panel(load_diagnostic_config())
    spec = clean_conventional_spec(panel)
    paths = simulate_conventional_validation(panel, spec)
    metrics = {name: path_metrics(path) for name, path in paths.items()}
    frozen = np.tile(spec["c0_probability"], (len(panel["decisions"]), 1))
    known = simulate_conventional_validation(panel, spec, frozen)
    if not np.array_equal(known["C0"]["daily_net_returns"], known["C1"]["daily_net_returns"]):
        raise AssertionError("clean one-input known answer failed")
    payload = {
        "schema": "four_cell_v2_corrected_conventional/v1",
        "status": "documentation_only_no_selection",
        "panel_signature": panel["signature"],
        "weights": spec["weights"].tolist(),
        "state_variances": spec["state_variances"].tolist(),
        "state_sample_counts": spec["state_sample_counts"],
        "c0_probability": spec["c0_probability"].tolist(),
        "c0_exposure": spec["c0_exposure"],
        "metrics": metrics,
        "frozen_probability_known_answer_byte_exact": True,
        "evaluation_data_accessed": False,
    }
    out_dir = ROOT / "outputs" / "four_cell_v2" / "stage2"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "corrected_conventional_validation.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# Corrected clean C0/C1 validation metrics", "",
             "Documentation only; no further selection; evaluation data remain sealed.", "",
             f"- Panel signature: `{panel['signature']}`",
             f"- Frozen C0 p_h1 mean: `{spec['c0_probability'].tolist()}`",
             f"- Training state variances: `{spec['state_variances'].tolist()}`",
             f"- C0 exposure: `{spec['c0_exposure']:.12f}`", "",
             "| Cell | Wealth | CAGR | Vol | Sharpe | Max DD | CVaR 5% | Turnover | Mean exposure |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ("C0", "C1"):
        m = metrics[name]
        lines.append(f"| {name} | {m['terminal_wealth']:.6f} | {m['net_cagr']:.6f} | "
                     f"{m['annualized_volatility']:.6f} | {m['net_sharpe']:.6f} | "
                     f"{m['maximum_drawdown']:.6f} | {m['cvar_5pct']:.6f} | "
                     f"{m['total_turnover']:.6f} | {m['mean_exposure']:.6f} |")
    lines += ["", "Replacing every C1 probability vector with the frozen C0 vector reproduces "
              "C0 exposures and returns byte-exactly: **PASS**.", ""]
    (ROOT / "ROUND_C_AMENDED_CONVENTIONAL_RESULTS.md").write_text(
        "\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
