"""Materialize selected-model fold beliefs and compact Stage-1 diagnostics."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.regime_allocator_bakeoff.core import HARD_MAX, STATES, build_weekly_features, fit_one_engine, load_inputs, load_macro

OUT = ROOT / "outputs/regime_allocator_bakeoff"
CFG_PATH = ROOT / "config/regime_allocator_bakeoff.yaml"
ENGINES = ("E1_gaussian_hmm", "E2_student_t_hmm", "E3_gaussian_tvtp_hmm", "E4_causal_jump")


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def outcome_rows(fit, targets: pd.DataFrame, mask: np.ndarray, period: str) -> list[dict]:
    labels = fit.beliefs[[f"p_h1_{s}" for s in STATES]].to_numpy().argmax(1)
    rows = []
    for asset in ("market_log_return", "vustx_log_return", "stock_bond_spread"):
        y = targets[asset].shift(-1).to_numpy()
        for k, state in enumerate(STATES):
            take = mask & (labels == k) & np.isfinite(y); z = y[take]
            rows.append({"engine": fit.name, "period": period, "state": state, "asset": asset, "n": int(len(z)),
                         "mean": float(z.mean()) if len(z) else None, "volatility": float(z.std(ddof=1)) if len(z) > 1 else None,
                         "downside_rate": float(np.mean(z < 0)) if len(z) else None})
    return rows


def parameter_count(engine: str, d: int) -> int | None:
    # Initial probabilities, transition logits, diagonal means/variances;
    # Student-t adds one df per state, TVTP has 4 transition regressors.
    if engine == "E1_gaussian_hmm": return 2 + 3 * 2 + 3 * d * 2
    if engine == "E2_student_t_hmm": return 2 + 3 * 2 + 3 * d * 2 + 3
    if engine == "E3_gaussian_tvtp_hmm": return 2 + 3 * 2 * 4 + 3 * d * 2
    return None


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default=str(OUT))
    args = parser.parse_args()
    OUT = Path(args.output_root).resolve()
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8")); inputs = load_inputs(cfg)
    macro, _ = load_macro(inputs["calendar_common"])
    features, targets = build_weekly_features(inputs["u0_shadow"], inputs["factors_common"].market_total_return, inputs["ub"].vustx_total_return)
    macro_w = macro.reindex(features.index, method="ffill")
    selected = json.loads((OUT / "selected_hyperparameters.json").read_text())["engines"]
    seeds = cfg["training"]["restarts"]; iterations = cfg["training"]["max_iterations"]; cols = cfg["features"]["enhanced"]
    fold_beliefs = []; fold_outcomes = []; crises = []; summaries = []; verification = {}
    full_fits = {}
    for engine in ENGINES:
        hp = {**selected[engine], "features": cols}
        full = fit_one_engine(engine, features, macro_w, pd.Timestamp("2013-12-31"), seeds, iterations, hp); full_fits[engine] = full
        stored = pd.read_parquet(OUT / f"beliefs/{engine}.parquet").set_index("signal_date")
        prob_cols = [f"p_{h}_{s}" for h in ("current", "h1", "h2", "h3", "h4") for s in STATES]
        maxdiff = float(np.max(np.abs(full.beliefs[prob_cols].to_numpy() - stored[prob_cols].to_numpy())))
        cutoff = pd.Timestamp("2016-06-30"); prefix_features = features.loc[:cutoff]
        prefix = fit_one_engine(engine, prefix_features, macro_w.loc[prefix_features.index], pd.Timestamp("2013-12-31"), seeds, iterations, hp)
        prefixdiff = float(np.max(np.abs(full.beliefs.loc[prefix_features.index, prob_cols].to_numpy() - prefix.beliefs[prob_cols].to_numpy())))
        verification[engine] = {"full_rerun_max_probability_difference": maxdiff, "full_rerun_identical_hard_states": bool(np.array_equal(full.hard_aligned, stored.aligned_state_index.to_numpy())),
                                "future_append_cutoff": "2016-06-30", "future_append_max_probability_difference": prefixdiff,
                                "future_append_identical_hard_states": bool(np.array_equal(full.hard_aligned[:len(prefix_features)], prefix.hard_aligned)),
                                "passed_at_1e_12": bool(maxdiff <= 1e-12 and prefixdiff <= 1e-12)}
        n = int((features.index <= "2013-12-31").sum()); k = parameter_count(engine, len(cols)); ll = full.objective if k is not None else None
        summaries.append({"engine": engine, "objective_name": full.objective_name, "selected_objective": full.objective, "best_seed": full.best_seed,
                          "successful_restarts": full.convergence["successful_restarts"], "failed_restarts": full.convergence["failed_restarts"],
                          "restart_objective_min": full.convergence["objective_min"], "restart_objective_max": full.convergence["objective_max"],
                          "degrees_of_freedom_ordered": full.convergence.get("degrees_of_freedom_ordered"), "parameter_count": k,
                          "aic": None if k is None else float(2*k - 2*ll), "bic": None if k is None else float(math.log(n)*k - 2*ll),
                          "aic_bic_note": "not defined for penalized jump objective" if k is None else "descriptive likelihood IC; compare E1/E2 directly, interpret ridge-regularized E3 cautiously",
                          "aligned_transition_matrix": full.transition.tolist(), "expected_duration_weeks": [float(1/(1-full.transition[i,i])) if full.transition[i,i] < 1 else None for i in range(3)],
                          "state_order": list(STATES), "training_rows": n, "feature_count": len(cols)})
    for fi, fold in enumerate(cfg["training"]["folds"], 1):
        end = pd.Timestamp(fold["assess_end"]); frame = features.loc[:end]; z = macro_w.loc[frame.index]
        assess = (frame.index >= fold["assess_start"]) & (frame.index <= fold["assess_end"])
        for engine in ENGINES:
            fit = fit_one_engine(engine, frame, z, pd.Timestamp(fold["fit_end"]), seeds, iterations, {**selected[engine], "features": cols})
            b = fit.beliefs.loc[assess].copy(); b.insert(0, "signal_date", b.index); b.insert(0, "fold", fi); b.insert(0, "engine", engine)
            b["aligned_state_index"] = fit.hard_aligned[assess]; b["economic_label"] = [STATES[i] for i in fit.hard_aligned[assess]]; fold_beliefs.append(b.reset_index(drop=True))
            fold_outcomes += outcome_rows(fit, targets.reindex(frame.index), assess, f"fold_{fi}")
            dates = frame.index[assess]; stress = fit.beliefs.loc[assess, "p_h1_stress"].to_numpy(); hard = fit.hard_aligned[assess]
            crisis = ((dates >= "2000-01-01") & (dates <= "2002-12-31")) | ((dates >= "2008-01-01") & (dates <= "2008-12-31"))
            if crisis.any():
                crises.append({"engine": engine, "fold": fi, "fit_end": fold["fit_end"], "assessment": f"{fold['assess_start']} to {fold['assess_end']}",
                               "crisis_window": "2000-2002" if dates[crisis][0].year < 2008 else "2008",
                               "crisis_weeks": int(crisis.sum()), "crisis_mean_h1_stress_probability": float(stress[crisis].mean()),
                               "noncrisis_mean_h1_stress_probability": float(stress[~crisis].mean()), "crisis_hard_stress_rate": float(np.mean(hard[crisis] == 2)),
                               "noncrisis_hard_stress_rate": float(np.mean(hard[~crisis] == 2)), "causal_identification": bool(stress[crisis].mean() > stress[~crisis].mean())})
    year_rows = []
    for engine, fit in full_fits.items():
        for year in range(2014, 2019): year_rows += outcome_rows(fit, targets, features.index.year == year, str(year))
    pd.concat(fold_beliefs, ignore_index=True).to_parquet(OUT / "rolling_fold_beliefs.parquet", index=False)
    pd.DataFrame(fold_outcomes).to_csv(OUT / "conditional_asset_outcomes_by_fold.csv", index=False)
    pd.DataFrame(year_rows).to_csv(OUT / "conditional_asset_outcomes_by_year.csv", index=False)
    pd.DataFrame(crises).to_csv(OUT / "crisis_identification.csv", index=False)
    write_json(OUT / "engine_fit_summary.json", summaries); write_json(OUT / "model_rerun_verification.json", verification)
    print(json.dumps({"status": "completed", "fold_belief_rows": sum(len(x) for x in fold_beliefs), "crisis_rows": len(crises), "verification": verification}, indent=2))


if __name__ == "__main__":
    main()
