"""Targeted tests for the demonstrated HMM-coordinate and sample-boundary defects."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .signal import (build_corrected, labeled_transform, historical_loaded_transform,
                     stationary_indices, bootstrap_auc, HIST, OUT, PERIODS, digest)
from experiments.final_methodology_run.data_stage1 import (
    FEATURES, BASE, raw_features, weekly_last, fit_transform, model_bytes, make_model)
from experiments.final_methodology_run.panel_env import build_panel, PortfolioEnv
from .environment import RevisionEnv


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def test_coordinate_and_dictionary_order(data, stage):
    xd, bd, _ = raw_features(data)
    xw = weekly_last(xd)
    spec = json.loads((HIST / "stage1/stage1_transforms.json").read_text())
    x = labeled_transform(xw, spec["X"], FEATURES)
    # Independently reconstruct each coordinate by its semantic name.
    independent = np.column_stack([
        (xw[c].clip(spec["X"]["lower"][c], spec["X"]["upper"][c]) -
         spec["X"]["mean"][c]) / spec["X"]["scale"][c] for c in FEATURES])
    check(np.array_equal(x, independent), "numerical X coordinate meaning differs")
    reversed_spec = {k: dict(reversed(list(v.items()))) if isinstance(v, dict) else v
                     for k, v in spec["X"].items()}
    changed = labeled_transform(xw.loc[:, list(reversed(FEATURES))], reversed_spec, FEATURES)
    check(np.array_equal(x, changed), "dictionary or input column order changes X")
    train = xw.index <= "2013-12-31"
    fitted, _ = fit_transform(xw.loc[train], xw)
    check(np.max(np.abs(fitted - x)) < 1e-12, "load path differs from fitting path")
    loaded = historical_loaded_transform(xw, spec["X"], FEATURES)
    check(tuple(loaded.columns) != FEATURES and
          np.max(np.abs(loaded.to_numpy() - x)) > 1,
          "demonstrated historical loader failure not reproduced")
    arrays = stage["arrays"]
    fitted_p = make_model(arrays).filtered(fitted)
    # Serialize actual model parameters; compare back to independent fitting path.
    with np.load(io.BytesIO(model_bytes(arrays))) as file:
        loaded_arrays = {key: file[key] for key in file.files}
    roundtrip_p = make_model(loaded_arrays).filtered(changed)
    check(np.max(np.abs(fitted_p - roundtrip_p)) < 1e-12,
          "model + labeled transform roundtrip differs from fit path")
    bad = {**spec["X"], "mean": {k: v for k, v in spec["X"]["mean"].items()
                                  if k != FEATURES[0]}}
    try:
        labeled_transform(xw, bad, FEATURES)
    except ValueError:
        pass
    else:
        raise AssertionError("missing transform coordinate accepted")


def test_q_normalization_and_dates(data, stage):
    audit, contract = stage["audit"], stage["contract"]
    fitting = audit.loc[audit.event_fit_eligible]
    check(len(fitting) == 1173 and fitting.realized_event.sum() == 235,
          "eligible training event count differs from authority")
    check(fitting.signal_date.min() == pd.Timestamp("1991-07-05") and
          fitting.signal_date.max() == pd.Timestamp("2013-12-20"),
          "exact eligible dates differ from authority")
    check(fitting.target_week_end.max() == pd.Timestamp("2013-12-27"),
          "q consumes non-training target")
    for j, name in enumerate(("p_low_fitted_order", "p_high_fitted_order")):
        weighted = np.average(fitting.realized_event, weights=fitting[name])
        check(abs(weighted - contract["q"][j]) < 1e-12, "q weighted-event identity failed")
    signal_fit = audit.signal_normalization_fit_eligible.to_numpy()
    check(signal_fit.sum() == 1174, "normalization signal rows changed")
    for name in ("S1", "S2", "S3", "S4"):
        values = audit.loc[signal_fit, name].to_numpy()
        mom = contract["moments"][name]
        check(mom["mean"] == float(values.mean()) and mom["scale"] == float(values.std()),
              "normalization uses rows other than declared training signals")
        check(abs(audit.loc[signal_fit, name + "_standardized"].mean()) < 1e-12,
              "standardized training mean is not zero")
    equivalence = stage["equivalence"]
    check(equivalence.same_after_float32.all() and
          equivalence.standardized_max_abs_difference.max() < 1e-12 and
          (equivalence.affine_slope > 0).all(), "S1-S4 standardized duplicates differ")
    check(audit.loc[audit.signal_date.eq("2025-12-31"), "realized_event"].isna().all(),
          "unavailable final event converted to zero")
    check(not bool(audit.loc[audit.signal_date.eq("2013-12-27"),
                             "partition_pure_diagnostic_eligible"].iloc[0]),
          "training forecast target crosses into validation")
    check(not bool(audit.loc[audit.signal_date.eq("2018-12-28"),
                             "partition_pure_diagnostic_eligible"].iloc[0]),
          "validation forecast target crosses into evaluation")
    last = audit.loc[audit.signal_date.eq("2025-12-26")].iloc[0]
    check(bool(last.partition_pure_diagnostic_eligible) and
          bool(last.target_week_final_sample_partial) and
          int(last.target_observed_market_dates) == 3,
          "last partial target treatment unclear")


def test_R0_numerical_equivalence(data, stage):
    historical = stage["historical_signals"]
    base = pd.read_parquet(HIST / "stage1/base_B_standardized.parquet").to_numpy(np.float32)
    old = {"signals": historical, "B": base,
           "zstd": historical.z_standardized.to_numpy(np.float32),
           "z": historical.z_t.to_numpy(),
           "p": historical[["p_low", "p_high"]].to_numpy()}
    old_panel = build_panel(data, old, write_timing=False)
    new_panel = build_panel(data, stage, write_timing=False)
    new_panel["X"] = stage["x"].astype(np.float32)
    for name in ("B", "returns", "rf", "starts", "ends", "dates"):
        check(np.array_equal(old_panel[name], new_panel[name]),
              f"R0 common panel changed {name}")
    for seed in (11, 23, 47, 59, 71):
        old_env = PortfolioEnv(old_panel, "R0", seed)
        new_env = RevisionEnv(new_panel, "R0", seed)
        check(np.array_equal(old_env.reset(), new_env.reset()),
              "R0 reset/input random stream mismatch")
        for t in range(52):
            action = np.r_[np.full(13, 1 / 13), .4 + .2 * np.sin(t)]
            left = old_env.step(action)
            right = new_env.step(action)
            check(np.array_equal(left[0], right[0]) and left[1:4] == right[1:4],
                  "R0 observation/reward/truncation changed")
            for field in ("gross", "net", "pretrade", "target", "daily_weights"):
                check(np.array_equal(left[4][field], right[4][field]),
                      f"R0 accounting changed {field}")
        check(right[3] and not right[2], "artificial episode boundary semantics changed")
    train_ids = new_panel["partitions"]["training"]
    maximum = len(train_ids) - 52 - 1
    env = RevisionEnv(new_panel, "R0", 11)
    env.reset(start=maximum)
    for _ in range(52):
        nxt, _, terminated, truncated, info = env.step(np.r_[np.full(13, 1 / 13), .5])
    check(new_panel["signals"][info["row"]] == pd.Timestamp("2013-12-20"),
          "latest sampled training reward date changed")
    check(truncated and not terminated and np.array_equal(nxt[:17], new_panel["B"][train_ids[-1]]),
          "final continuation observation missing")
    check(new_panel["signals"][train_ids[-1]] == pd.Timestamp("2013-12-27"),
          "latest training continuation date changed")
    for part, (start, end) in PERIODS.items():
        ids = new_panel["partitions"][part]
        check(new_panel["dates"][new_panel["starts"][ids]].min() >= pd.Timestamp(start) and
              new_panel["dates"][new_panel["ends"][ids] - 1].max() <= pd.Timestamp(end),
              "reward holding intervals escape sample boundary")
    for cell in ("R0", "R1", "RX0", "RX1"):
        env = RevisionEnv(new_panel, cell, 11)
        obs = env.reset(start=0)
        row = int(env.ids[0])
        check(np.count_nonzero(obs[34:45]) == 0, "unused input channels nonzero")
        check(np.array_equal(obs[17:34], new_panel["X"][row]) if cell.startswith("RX")
              else np.count_nonzero(obs[17:34]) == 0,
              "registered current-X channels differ")
        check(obs[45] == new_panel["z"][row, 0] if cell.endswith("1") else obs[45] == 0,
              "registered treatment channel differs")


def test_bootstrap_ties_single_class_and_pairing(data, stage):
    event = np.array([0, 1, 0, 1, 1, 0.])
    score = np.array([0., .7, .5, .7, .2, .5])
    indices = stationary_indices(len(event), draws=30, seed=5)
    values = bootstrap_auc(event, score, indices)
    for draw, result in zip(indices, values):
        if len(np.unique(event[draw])) == 2:
            check(abs(result - roc_auc_score(event[draw], score[draw])) < 1e-12,
                  "weighted bootstrap AUC differs from exact tied-score ROC AUC")
        else:
            check(np.isnan(result), "single-class AUC draw not explicitly missing")
    single = np.array([[0, 2, 5, 0, 2, 5]], dtype=int)
    check(np.isnan(bootstrap_auc(event, score, single)[0]), "one-class draw accepted")
    check(np.array_equal(indices, stationary_indices(len(event), draws=30, seed=5)),
          "bootstrap resampling not reproducible")


def main():
    data, stage = build_corrected(write=False)
    tests = (test_coordinate_and_dictionary_order, test_q_normalization_and_dates,
             test_R0_numerical_equivalence, test_bootstrap_ties_single_class_and_pairing)
    passed = []
    for test in tests:
        test(data, stage)
        passed.append(test.__name__)
        print("PASS " + test.__name__)
    result = {"status": "PASS", "groups": passed, "count": len(passed),
              "historical_hashes_unchanged": stage["contract"]["historical_hashes_before"] ==
                                           stage["contract"]["historical_hashes_after"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tests_signal.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
