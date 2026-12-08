#!/usr/bin/env python
"""One-shot Generation-3 evaluation and paper-exhibit pipeline.

Examples
--------
Readiness check (never opens evaluation rows):
  python scripts/evaluate_four_cell_v2_results.py --check-readiness

One authorized evaluation after all 20 runs complete:
  python scripts/evaluate_four_cell_v2_results.py \
    --unseal OPEN-GENERATION3-EVALUATION-2019-2025
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
import torch
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.four_cell_v2_confirmatory_inference import (
    PROTOCOL, construct_contrasts, infer_contrasts, make_shared_resample_plan, net_log_returns,
)
from src.four_cell_v2_results import (
    STRATEGIES, crisis_window_table, ensure_output_directories, exposure_by_state,
    paired_seed_differences, performance_metrics, plot_c0_c1_mechanism,
    plot_contrast_forest, plot_event_study, plot_exposure_by_state, plot_exposure_paths,
    plot_sleeve_heatmap, plot_wealth_and_drawdown, regime_forecast_accuracy,
    seed_distribution_table, summarize_paths, transition_event_study,
)
from src.rl.four_cell_v2_actor import DirectSimplexExposureActor
from src.rl.four_cell_v2_conventional import clean_conventional_spec, conventional_exposures
from src.rl.four_cell_v2_env import FourCellV2Env
from src.rl.four_cell_v2_evaluation_panel import (
    UNSEAL_ACKNOWLEDGEMENT, build_evaluation_panel,
)

FREEZE_PATH = ROOT / "config" / "four_cell_v2_freeze.yaml"
OUTPUT_ROOT = ROOT / "outputs" / "four_cell_v2" / "evaluation_confirmatory"
EXPECTED_RUNS = {f"{cell}_seed{seed}" for cell in ("R0", "R1") for seed in range(1, 11)}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def verify_production_complete():
    freeze = yaml.safe_load(FREEZE_PATH.read_text(encoding="utf-8"))
    freeze_sha = sha256_file(FREEZE_PATH)
    production_root = ROOT / freeze["paths"]["production_output_root"]
    completion_path = production_root / "production_complete.json"
    if not completion_path.exists():
        complete = sum((production_root / name / "run_complete.json").exists() for name in EXPECTED_RUNS)
        raise RuntimeError(f"production is incomplete ({complete}/20 complete); evaluation remains sealed")
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    if completion.get("status") != "complete" or completion.get("freeze_sha256") != freeze_sha:
        raise ValueError("production completion manifest/freeze mismatch")
    if set(completion.get("runs", [])) != EXPECTED_RUNS:
        raise ValueError("production completion run set is not exactly matched R0/R1 seeds 1-10")
    records = []
    for run_name in sorted(EXPECTED_RUNS):
        run = production_root / run_name
        complete = json.loads((run / "run_complete.json").read_text(encoding="utf-8"))
        status = json.loads((run / "run_status.json").read_text(encoding="utf-8"))
        if complete.get("freeze_sha256") != freeze_sha or status.get("status") != "complete":
            raise ValueError(f"incomplete or wrong-freeze run: {run_name}")
        if complete["best_actor_sha256"] != sha256_file(run / "best_actor.pt"):
            raise ValueError(f"actor hash mismatch: {run_name}")
        if complete["metric_sha256"] != sha256_file(run / "metric.json"):
            raise ValueError(f"metric hash mismatch: {run_name}")
        metric = json.loads((run / "metric.json").read_text(encoding="utf-8"))
        if metric.get("alpha_reached_clamp") or metric.get("freeze_sha256") != freeze_sha:
            raise ValueError(f"failed training diagnostic: {run_name}")
        records.append(metric)
    return freeze, freeze_sha, production_root, pd.DataFrame(records)


def load_actor(path):
    actor = DirectSimplexExposureActor(36, sleeves=12, hidden_sizes=(128, 128))
    actor.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    actor.eval()
    return actor


def deterministic_action(actor, observation):
    with torch.no_grad():
        action, _, _ = actor.sample(torch.as_tensor(observation).unsqueeze(0), deterministic=True)
    return action.squeeze(0).cpu().numpy()


def evaluate_action_path(panel, strategy, seed, action_function):
    evaluation_panel = dict(panel)
    evaluation_panel["validation_decisions"] = panel["evaluation_decisions"]
    environment = FourCellV2Env(evaluation_panel, "R1" if strategy == "R1" else "R0",
                                seed=seed, partition="validation", episode_decisions=10 ** 9)
    observation = environment.reset(start=0)
    daily_rows, weekly_rows = [], []
    while True:
        row = environment.decision_ids[environment.offset + environment.ptr]
        decision = panel["decisions"].iloc[row]
        action = action_function(observation, row)
        next_observation, _, done, truncated, info = environment.step(action)
        weights = info["weights"]
        h1 = np.asarray(panel["conventional_h1"][row], dtype=float)
        current = np.asarray(panel["treatment_obs"][row][:3], dtype=float)
        weekly_record = {
            "decision_date": pd.Timestamp(decision["decision"]),
            "signal_date": pd.Timestamp(decision["signal"]),
            "strategy": strategy, "seed": int(seed), "exposure": info["exposure"],
            "turnover": info["turnover"],
            "effective_assets": float(1.0 / np.square(weights).sum()),
            "state_h1": int(np.argmax(h1)), "state_current": int(np.argmax(current)),
            "p_h1_low": h1[0], "p_h1_intermediate": h1[1], "p_h1_high": h1[2],
            "p_current_low": current[0], "p_current_intermediate": current[1],
            "p_current_high": current[2],
        }
        weekly_record.update({f"weight_{name}": float(value)
                              for name, value in zip(panel["industries"], weights)})
        weekly_rows.append(weekly_record)
        dates = panel["dates"][int(decision["start"]):int(decision["end"])]
        for date, value in zip(dates, info["net_returns"]):
            daily_rows.append({"date": pd.Timestamp(date), "strategy": strategy,
                               "seed": int(seed), "net_return": float(value),
                               "exposure": float(info["exposure"])})
        observation = next_observation
        if done or truncated:
            break
    return pd.DataFrame(daily_rows), pd.DataFrame(weekly_rows)


def evaluate_all_paths(panel, production_root):
    daily, weekly = [], []
    conventional_specification = clean_conventional_spec(panel)
    exposures = conventional_exposures(panel, conventional_specification)
    for strategy in ("C0", "C1"):
        d, w = evaluate_action_path(
            panel, strategy, 0,
            lambda observation, row, name=strategy: np.r_[
                conventional_specification["weights"], exposures[name][row]])
        daily.append(d); weekly.append(w)
    for strategy in ("R0", "R1"):
        for seed in range(1, 11):
            actor = load_actor(production_root / f"{strategy}_seed{seed}" / "best_actor.pt")
            d, w = evaluate_action_path(
                panel, strategy, seed,
                lambda observation, row, policy=actor: deterministic_action(policy, observation))
            daily.append(d); weekly.append(w)
    daily_frame = pd.concat(daily, ignore_index=True)
    weekly_frame = pd.concat(weekly, ignore_index=True)
    expected_dates = None
    for _, group in daily_frame.groupby(["strategy", "seed"]):
        dates = group["date"].to_numpy()
        if expected_dates is None:
            expected_dates = dates
        elif not np.array_equal(dates, expected_dates):
            raise AssertionError("strategy daily-date paths are not exactly aligned")
    return daily_frame, weekly_frame, conventional_specification


def confirmatory_inference(daily):
    by_path = {(strategy, int(seed)): group.sort_values("date")["net_return"].to_numpy()
               for (strategy, seed), group in daily.groupby(["strategy", "seed"])}
    log_returns = {
        "C0": net_log_returns(by_path[("C0", 0)]),
        "C1": net_log_returns(by_path[("C1", 0)]),
        "R0": np.stack([net_log_returns(by_path[("R0", seed)]) for seed in range(1, 11)]),
        "R1": np.stack([net_log_returns(by_path[("R1", seed)]) for seed in range(1, 11)]),
    }
    contrasts = construct_contrasts(log_returns)
    bootstrap = PROTOCOL["bootstrap"]
    plan = make_shared_resample_plan(10, log_returns["C0"].shape[0],
                                     bootstrap["draws"], bootstrap["expected_block_length_trading_days"],
                                     bootstrap["rng_seed"])
    return infer_contrasts(contrasts, plan, PROTOCOL)


def static_design_table():
    return pd.DataFrame([
        {"strategy": "C0", "class": "Conventional", "regime_input": "Frozen training-mean causal p_h1",
         "risky_weights": "Shared capped-20% static Ledoit-Wolf GMV", "role": "Baseline for H1"},
        {"strategy": "C1", "class": "Conventional", "regime_input": "Causal time-varying p_h1,t",
         "risky_weights": "Shared capped-20% static Ledoit-Wolf GMV", "role": "Baseline for H3"},
        {"strategy": "R0", "class": "Reinforcement learning", "regime_input": "None (six exact zeros)",
         "risky_weights": "Learned 12-sleeve simplex", "role": "RL control / H1 treatment"},
        {"strategy": "R1", "class": "Reinforcement learning", "regime_input": "Causal current + h8 probabilities",
         "risky_weights": "Learned 12-sleeve simplex", "role": "Central H2 treatment / H3 treatment"},
    ])


def plot_training_diagnostics(metrics, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for cell, color in (("R0", "#2563EB"), ("R1", "#DC2626")):
        cell_metrics = metrics[metrics.cell == cell]
        for _, record in cell_metrics.iterrows():
            history = pd.DataFrame(record["history"])
            axes[0].plot(history.step, history.log_wealth, color=color, alpha=.18, lw=.8)
        axes[1].scatter(cell_metrics.best_step, cell_metrics.alpha_finish,
                        label=cell, color=color, alpha=.8)
    axes[0].set(title="Validation log wealth during training", xlabel="Gradient step", ylabel="Log wealth")
    axes[1].set(title="Selected step and final alpha", xlabel="Best checkpoint step", ylabel="Final alpha")
    axes[1].legend(frameon=False); figure.tight_layout(); figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def write_outputs(panel, daily, weekly, conventional_specification, training_metrics,
                  inference, inference_audit, freeze_sha):
    if OUTPUT_ROOT.exists():
        raise FileExistsError(f"one-shot evaluation output already exists: {OUTPUT_ROOT}")
    staging = OUTPUT_ROOT.with_name(OUTPUT_ROOT.name + ".building")
    if staging.exists():
        raise FileExistsError(f"incomplete staging output requires inspection: {staging}")
    tables, figures, data = ensure_output_directories(staging)
    daily.to_parquet(data / "daily_paths.parquet", index=False)
    weekly.to_parquet(data / "weekly_actions.parquet", index=False)

    per_seed = summarize_paths(daily, weekly)
    distribution = seed_distribution_table(per_seed)
    state_table = exposure_by_state(weekly)
    state_seed = (weekly.groupby(["strategy", "seed", "state_h1"], as_index=False)
                  ["exposure"].mean().pivot(index=["strategy", "seed"],
                                            columns="state_h1", values="exposure")
                  .reindex(columns=[0, 1, 2]))
    stress_responsiveness = state_seed.reset_index()
    stress_responsiveness["high_to_low_exposure_ratio"] = state_seed[2].to_numpy() / state_seed[0].to_numpy()
    probability_table = (weekly[["signal_date", "p_h1_low", "p_h1_intermediate", "p_h1_high",
                                 "p_current_low", "p_current_intermediate", "p_current_high",
                                 "state_current"]].drop_duplicates("signal_date")
                         .rename(columns={"signal_date": "date"}).sort_values("date"))
    accuracy = regime_forecast_accuracy(probability_table)

    all_dates = pd.DataFrame({"date": sorted(daily.date.unique())})
    common_state = (weekly[weekly.strategy == "C0"][["decision_date", "state_h1"]]
                    .drop_duplicates("decision_date").rename(columns={"decision_date": "date"}))
    regime_daily = pd.merge_asof(all_dates.sort_values("date"), common_state.sort_values("date"),
                                 on="date", direction="backward").dropna()
    event_raw, event_summary = transition_event_study(daily, regime_daily)
    event_raw.to_parquet(data / "transition_event_paths.parquet", index=False)

    crisis_windows = {
        "COVID-19 selloff": ("2020-02-19", "2020-03-23"),
        "2022 drawdown": ("2022-01-04", "2022-09-30"),
    }
    crisis = crisis_window_table(daily, crisis_windows)
    inference_rows = []
    for name, record in inference.items():
        inference_rows.append({"hypothesis": name, **record})

    static_design_table().to_csv(tables / "table_01_four_cell_design.csv", index=False)
    accuracy.to_csv(tables / "table_02_regime_forecast_accuracy.csv", index=False)
    stress_responsiveness.to_csv(tables / "table_03_stress_responsiveness.csv", index=False)
    state_table.to_csv(tables / "table_03b_exposure_by_state.csv", index=False)
    per_seed.to_csv(tables / "table_04_performance_per_seed.csv", index=False)
    distribution.to_csv(tables / "table_04_performance_seed_distribution.csv", index=False)
    pd.DataFrame(inference_rows).to_json(tables / "table_05_confirmatory_contrasts.json",
                                         orient="records", indent=2)
    crisis.to_csv(tables / "table_06_crisis_windows.csv", index=False)
    crisis[crisis.window == "2022 drawdown"].to_csv(tables / "table_07_2022_drawdown.csv", index=False)
    training_metrics.to_csv(tables / "table_A1_training_and_checkpoint_diagnostics.csv", index=False)
    weekly.groupby(["strategy", "state_h1"])[
        [column for column in weekly if column.startswith("weight_")] +
        ["exposure", "turnover", "effective_assets"]].mean().reset_index().to_csv(
            tables / "table_A2_allocation_by_state.csv", index=False)
    for left, right in (("R0", "C0"), ("R1", "R0"), ("R1", "C1")):
        paired_seed_differences(per_seed, left, right).to_csv(
            tables / f"table_A3_seed_differences_{left}_minus_{right}.csv", index=False)

    plot_exposure_paths(daily, figures / "figure_01_executed_exposure.png")
    plot_exposure_by_state(state_table, figures / "figure_02_exposure_by_state.png")
    plot_event_study(event_summary, figures / "figure_03_transition_event_study.png")
    plot_wealth_and_drawdown(daily, figures / "figure_04_cumulative_wealth.png",
                             figures / "figure_05_drawdown.png")
    plot_contrast_forest(inference, figures / "figure_06_contrast_forest.png")
    plot_sleeve_heatmap(weekly, figures / "figure_07_sleeve_weights_by_state.png")
    plot_c0_c1_mechanism(weekly, figures / "figure_08_c0_c1_mechanism.png")
    plot_training_diagnostics(training_metrics, figures / "figure_A1_training_diagnostics.png")

    metadata = {
        "schema": "four_cell_v2_evaluation_results/v1",
        "freeze_sha256": freeze_sha,
        "evaluation_acknowledgement": UNSEAL_ACKNOWLEDGEMENT,
        "evaluation_window": ["2019-01-01", "2025-12-31"],
        "panel_signature": panel["signature"],
        "strategies": list(STRATEGIES),
        "macro_arm_included": False, "placebo_included": False,
        "soft_vs_hard_included": False,
        "conventional_specification": {key: np.asarray(value).tolist()
                                       if isinstance(value, np.ndarray) else value
                                       for key, value in conventional_specification.items()},
        "confirmatory_inference": inference, "inference_audit": inference_audit,
    }
    atomic_json(metadata, staging / "evaluation_manifest.json")
    staging.replace(OUTPUT_ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-readiness", action="store_true",
                        help="verify production only; never open evaluation data")
    parser.add_argument("--unseal", help="exact one-time evaluation acknowledgement")
    args = parser.parse_args()
    freeze, freeze_sha, production_root, metrics = verify_production_complete()
    if args.check_readiness:
        print(f"READY: 20/20 final-freeze runs; evaluation remains sealed; freeze={freeze_sha}")
        return
    if args.unseal != UNSEAL_ACKNOWLEDGEMENT:
        raise SystemExit(f"refusing evaluation: pass --unseal {UNSEAL_ACKNOWLEDGEMENT}")
    if OUTPUT_ROOT.exists() or OUTPUT_ROOT.with_name(OUTPUT_ROOT.name + ".building").exists():
        raise SystemExit(f"refusing a second or ambiguous evaluation write: {OUTPUT_ROOT}")
    panel = build_evaluation_panel(args.unseal)
    daily, weekly, conventional_specification = evaluate_all_paths(panel, production_root)
    inference, inference_audit = confirmatory_inference(daily)
    write_outputs(panel, daily, weekly, conventional_specification, metrics,
                  inference, inference_audit, freeze_sha)
    print(f"GENERATION-3 EVALUATION COMPLETE: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
