"""Narrow fitted-coordinate HMM repair; never writes to historical namespaces.

API: ``data, stage = build_corrected(write=True)``. ``stage`` preserves the
historical build_panel keys and adds corrected current X, S1-S4 and row audit.
The HMM and all historical fitted transforms remain numerical constants.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.final_methodology_run.common import ROOT, SLEEVES, TRAIN_END
from experiments.final_methodology_run.data_stage1 import (
    FEATURES, BASE, load_data, raw_features, weekly_last, weekly_sum,
    fit_transform, load_model, make_model, model_bytes,
)

HIST = ROOT / "outputs/final_methodology_run"
OUT = ROOT / "outputs/paper_revision_round1_20261002/signal"
PERIODS = {"training": ("1991-01-01", "2013-12-31"),
           "validation": ("2014-01-01", "2018-12-31"),
           "test": ("2019-01-01", "2025-12-31")}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False, default=str) + "\n", encoding="utf-8")


def labeled_transform(frame, spec, columns):
    """Always restore meanings after pandas alignment, before array conversion."""
    columns = list(columns)
    if len(set(columns)) != len(columns) or set(frame.columns) != set(columns):
        raise ValueError("input columns do not match the declared coordinate contract")
    for field in ("lower", "upper", "mean", "scale"):
        if set(spec[field]) != set(columns):
            raise ValueError(f"transform {field} differs from declared feature set")
    transformed = ((frame.loc[:, columns].clip(pd.Series(spec["lower"]),
                    pd.Series(spec["upper"]), axis=1) - pd.Series(spec["mean"])) /
                    pd.Series(spec["scale"]))
    return transformed.loc[:, columns].to_numpy(dtype=float)


def historical_loaded_transform(frame, spec, columns):
    """Read-only reconstruction of the historical alignment defect."""
    return ((frame.loc[:, list(columns)].clip(pd.Series(spec["lower"]),
             pd.Series(spec["upper"]), axis=1) - pd.Series(spec["mean"])) /
             pd.Series(spec["scale"]))


def fit_normalize(values, train):
    mean, scale = float(np.mean(values[train])), float(np.std(values[train], ddof=0))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("degenerate training-only signal normalization")
    return (values - mean) / scale, {"mean": mean, "scale": scale,
                                    "fit_end": TRAIN_END, "rows": int(train.sum())}


def build_corrected(write=True):
    """Return (data, legacy-compatible stage); write only the isolated namespace."""
    authority = [HIST / "stage1" / name for name in
                 ("stage1_model.npz", "stage1_transforms.json", "stage1_complete.json",
                  "stage1_signals.parquet", "base_B_standardized.parquet")]
    before = {str(p.relative_to(ROOT)): digest(p) for p in authority}
    data = load_data(write_provenance=False)
    xd, bd, variance = raw_features(data)
    xw = weekly_last(xd)
    bw = weekly_last(bd).reindex(xw.index)
    vw = weekly_sum(variance).reindex(xw.index)
    spec = json.loads((HIST / "stage1/stage1_transforms.json").read_text())
    hmeta = json.loads((HIST / "stage1/stage1_complete.json").read_text())
    if tuple(spec["feature_order"]) != FEATURES or tuple(spec["base_order"]) != BASE:
        raise ValueError("historical declared contracts have changed")
    model, arrays = load_model(HIST / "stage1/stage1_model.npz")
    x = labeled_transform(xw, spec["X"], FEATURES)
    loaded_x = historical_loaded_transform(xw, spec["X"], FEATURES)
    p = model.filtered(x)
    old_p = model.filtered(loaded_x.to_numpy(float))
    train = np.asarray(xw.index <= pd.Timestamp(TRAIN_END))
    fitted_x, fitted_spec = fit_transform(xw.loc[train], xw)
    fit_array_error = float(np.max(np.abs(fitted_x - x)))
    if fit_array_error > 1e-12:
        raise ValueError(f"corrected loaded transformation differs from fit: {fit_array_error}")
    fitted_p = make_model(arrays).filtered(fitted_x)
    fit_probability_error = float(np.max(np.abs(fitted_p - p)))
    reload_arrays = {k: v for k, v in np.load(io.BytesIO(model_bytes(arrays))).items()}
    roundtrip_p = make_model(reload_arrays).filtered(labeled_transform(xw, spec["X"], FEATURES))
    future = vw.shift(-1)
    eligible = train & future.notna().to_numpy() & np.asarray(
        xw.index <= pd.Timestamp(TRAIN_END) - pd.Timedelta(days=7))
    threshold = float(future.loc[eligible].quantile(.8))
    events = (future.loc[eligible] > threshold).astype(float).to_numpy()
    q = np.array([np.average(events, weights=p[eligible, j]) for j in range(2)])
    q_error = float(np.max(np.abs(q - np.asarray(hmeta["q"])) ))
    if q_error > 1e-12 or abs(threshold - hmeta["threshold"]) > 1e-15:
        raise ValueError("historical q/eligible event definition no longer reconciles")
    q = np.asarray(hmeta["q"], dtype=float)  # retained, not a fitted replacement
    pred = p @ arrays["A"]
    old_pred = old_p @ arrays["A"]
    raw = {"S1": pred @ q, "S2": p @ q, "S3": p[:, 1], "S4": pred[:, 1]}
    normalized, moments = {}, {}
    for name, values in raw.items():
        normalized[name], moments[name] = fit_normalize(values, train)
    old_z = old_pred @ q
    old_zstd = (old_z - spec["z"]["mean"]) / spec["z"]["scale"]
    loaded_b = historical_loaded_transform(bw, spec["B"], BASE)
    b_order = list(loaded_b.columns)
    bvalid = bw.notna().all(axis=1).to_numpy()
    dates = data["u1"].index
    execution_pos = dates.searchsorted(xw.index, side="right")
    execution = pd.DatetimeIndex([dates[i] if i < len(dates) else pd.NaT
                                for i in execution_pos])
    keep = bvalid & execution.notna()
    sig = pd.DataFrame({"signal_date": xw.index[keep], "execution_date": execution[keep],
                        "p_low": p[keep, 0], "p_high": p[keep, 1],
                        "z_t": raw["S1"][keep], "z_standardized": normalized["S1"][keep]})
    for name in raw:
        sig[name] = raw[name][keep]
        sig[name + "_standardized"] = normalized[name][keep]
    B = loaded_b.to_numpy(float)[keep].astype(np.float32)
    stored_b = pd.read_parquet(HIST / "stage1/base_B_standardized.parquet")
    if not np.array_equal(B, stored_b.to_numpy(np.float32)):
        raise ValueError("narrow repair changed historical numerical B")
    stored_signals = pd.read_parquet(HIST / "stage1/stage1_signals.parquet")
    if not np.array_equal(sig.signal_date.to_numpy(), stored_signals.signal_date.to_numpy()):
        raise ValueError("narrow repair changed historical decision rows")
    old_p_error = float(np.max(np.abs(old_p[keep] - stored_signals[["p_low", "p_high"]])))
    old_z_error = float(np.max(np.abs(old_z[keep] - stored_signals.z_t.to_numpy())))
    if max(old_p_error, old_z_error) > 1e-12:
        raise ValueError("historical loaded path could not be reproduced")
    # Calendar topology is computed before dropping the final no-execution row.
    iso = variance.index.isocalendar()
    key = pd.Series(list(zip(iso.year, iso.week)), index=variance.index)
    grouped = list(key.groupby(key, sort=False).groups.values())
    week_start = pd.Series([pd.DatetimeIndex(g)[0] for g in grouped],
                           index=[pd.DatetimeIndex(g)[-1] for g in grouped])
    week_count = pd.Series([len(g) for g in grouped], index=week_start.index)
    next_start = week_start.reindex(xw.index).shift(-1)
    next_end = pd.Series(xw.index, index=xw.index).shift(-1)
    next_count = week_count.reindex(xw.index).shift(-1)
    previous = pd.DatetimeIndex([dates[i - 1] if i > 0 else pd.NaT
                                for i in dates.searchsorted(xw.index)])
    audit = pd.DataFrame({"signal_date": xw.index, "market_cutoff": xw.index,
                          "macro_market_calendar_cutoff": previous,
                          "execution_date": execution,
                          "execution_date_T0": execution, "execution_date_T1": execution,
                          "T1_first_new_holdings_return": [dates[i + 1] if i + 1 < len(dates)
                                                          else pd.NaT for i in execution_pos],
                          "target_week_start": next_start.to_numpy(),
                          "target_week_end": next_end.to_numpy(),
                          "target_observed_market_dates": next_count.to_numpy(),
                          "target_week_final_sample_partial": next_end.eq(dates[-1]).to_numpy(),
                          "usable_decision": keep, "signal_normalization_fit_eligible": train,
                          "event_fit_eligible": eligible,
                          "realized_target_variance": future.to_numpy(),
                          "realized_event": np.where(future.notna(), (future > threshold).astype(float), np.nan),
                          "p_low_fitted_order": p[:, 0], "p_high_fitted_order": p[:, 1],
                          "p_low_loaded_order": old_p[:, 0], "p_high_loaded_order": old_p[:, 1],
                          "one_step_low_fitted_order": pred[:, 0],
                          "one_step_high_fitted_order": pred[:, 1],
                          "one_step_low_loaded_order": old_pred[:, 0],
                          "one_step_high_loaded_order": old_pred[:, 1],
                          "historical_raw": old_z, "historical_standardized": old_zstd,
                          "raw_difference_corrected_minus_historical": raw["S1"] - old_z,
                          "standardized_difference_corrected_minus_historical": normalized["S1"] - old_zstd})
    # Observation dates actually retained by legacy reindex/ffill/lag; this is
    # an observation-date cutoff, not evidence about publication availability.
    for series in ("VIXCLS", "BAA10Y", "T10Y2Y"):
        macro = pd.read_csv(ROOT / f"outputs/final_paper_evaluation/raw/{series}_FRED.csv")
        date_column = "observation_date" if "observation_date" in macro else "DATE"
        observation_dates = pd.to_datetime(macro[date_column])
        valid = pd.to_numeric(macro[series], errors="coerce").notna()
        actual_dates = pd.Series(observation_dates.where(valid).to_numpy(), index=observation_dates)
        aligned_dates = actual_dates.reindex(dates).ffill().shift(1)
        audit[f"macro_{series}_latest_observation_date"] = aligned_dates.reindex(xw.index).to_numpy()
    audit["macro_publication_time_verified"] = False
    audit["point_in_time_vintage_available"] = False
    audit["partition"] = "outside"
    audit["partition_pure_diagnostic_eligible"] = False
    audit["training_reward_eligible_under_reset_sampler"] = False
    audit["training_continuation_only"] = False
    for part, (start, end) in PERIODS.items():
        in_part = (audit.signal_date >= start) & (audit.signal_date <= end)
        pure = in_part & audit.target_week_start.ge(start) & audit.target_week_end.le(end)
        audit.loc[in_part, "partition"] = part
        audit.loc[pure, "partition_pure_diagnostic_eligible"] = True
    train_decisions = np.flatnonzero(keep & (xw.index <= pd.Timestamp(TRAIN_END)) &
                                    (execution <= pd.Timestamp(TRAIN_END)))
    audit.loc[train_decisions[:-1], "training_reward_eligible_under_reset_sampler"] = True
    audit.loc[train_decisions[-1:], "training_continuation_only"] = True
    for name in raw:
        audit[name] = raw[name]
        audit[name + "_standardized"] = normalized[name]
    equivalence = []
    for i, lhs in enumerate(raw):
        for rhs in list(raw)[i + 1:]:
            slope, intercept = np.polyfit(raw[lhs][train], raw[rhs][train], 1)
            equivalence.append({"lhs": lhs, "rhs": rhs,
                                "raw_max_abs_difference": float(np.max(np.abs(raw[lhs] - raw[rhs]))),
                                "standardized_max_abs_difference": float(np.max(np.abs(normalized[lhs] - normalized[rhs]))),
                                "correlation": float(np.corrcoef(raw[lhs], raw[rhs])[0, 1]),
                                "affine_slope": float(slope), "affine_intercept": float(intercept),
                                "affine_max_abs_residual": float(np.max(np.abs(raw[rhs] - slope * raw[lhs] - intercept))),
                                "same_after_float32": bool(np.array_equal(normalized[lhs].astype(np.float32), normalized[rhs].astype(np.float32)))})
    contract = {"schema": "paper_revision_round1_signal/v1",
                "X_order": list(FEATURES), "B_numerical_order": b_order,
                "historical_B_labels": list(BASE), "observation": {
                    "B": [0, 16], "full_X": [17, 33], "remaining_zero": [34, 44],
                    "score": 45, "previous_composition": [46, 58], "previous_exposure": 59},
                "q": q.tolist(), "threshold": threshold, "event_fit_rows": int(eligible.sum()),
                "event_fit_events": int(events.sum()), "event_fit_rate": float(events.mean()),
                "signal_fit_rows": int(train.sum()), "usable_rows": int(keep.sum()),
                "moments": moments, "fit_array_max_abs_error": fit_array_error,
                "fit_probability_max_abs_error": fit_probability_error,
                "roundtrip_probability_max_abs_error": float(np.max(np.abs(roundtrip_p - fitted_p))),
                "q_reconciliation_max_abs_error": q_error,
                "q_weighted_identity_max_abs_error": float(max(abs(np.sum(p[eligible, j] * events) - q[j] * np.sum(p[eligible, j])) for j in range(2))),
                "historical_path_probability_error": old_p_error,
                "historical_path_score_error": old_z_error, "B_exact_equivalence": True,
                "historical_hashes_before": before,
                "historical_hashes_after": {str(p.relative_to(ROOT)): digest(p) for p in authority},
                "transforms": {"X": spec["X"], "B": spec["B"], "feature_order": list(FEATURES),
                               "base_numerical_order": b_order, "S1": moments["S1"]}}
    if contract["historical_hashes_before"] != contract["historical_hashes_after"]:
        raise RuntimeError("historical authority changed during read-only reconstruction")
    stage = {"signals": sig, "B": B, "p": p[keep], "z": raw["S1"][keep],
             "zstd": normalized["S1"][keep].astype(np.float32), "x": x[keep],
             "meta": {**hmeta, "q": q.tolist(), "threshold": threshold,
                      "corrected_signal_normalization": moments["S1"]},
             "arrays": arrays, "weekly_variance": vw.to_numpy()[keep], "s4": raw["S4"][keep],
             "candidates": {name: values[keep] for name, values in raw.items()},
             "audit": audit, "contract": contract, "equivalence": pd.DataFrame(equivalence),
             "historical_signals": stored_signals}
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        sig.to_parquet(OUT / "corrected_signals.parquet", index=False)
        pd.DataFrame(B, index=sig.signal_date, columns=b_order).to_parquet(OUT / "B_preserved_relabeled.parquet")
        pd.DataFrame(x[keep], index=sig.signal_date, columns=FEATURES).to_parquet(OUT / "full_X_standardized.parquet")
        audit.to_csv(OUT / "signal_audit.csv", index=False, na_rep="NA")
        audit.to_parquet(OUT / "signal_audit.parquet", index=False)
        stage["equivalence"].to_csv(OUT / "score_equivalence.csv", index=False)
        json_write(OUT / "signal_contract.json", contract)
    return data, stage


def stationary_indices(n, draws=10000, expected_block=4, seed=2026100201):
    rng = np.random.default_rng(seed)
    indices = np.empty((draws, n), dtype=np.int32)
    indices[:, 0] = rng.integers(n, size=draws)
    for t in range(1, n):
        restart = rng.random(draws) < 1 / expected_block
        indices[:, t] = np.where(restart, rng.integers(n, size=draws), (indices[:, t - 1] + 1) % n)
    return indices


def bootstrap_auc(event, values, indices):
    """Weighted Mann-Whitney AUC handles duplicated draws and exact score ties."""
    order = np.argsort(values, kind="stable")
    _, inverse = np.unique(values[order], return_inverse=True)
    groups = int(inverse.max()) + 1
    original_group = np.empty(len(values), dtype=int)
    original_group[order] = inverse
    result = np.full(len(indices), np.nan)
    for start in range(0, len(indices), 250):
        idx = indices[start:start + 250]
        rows = len(idx)
        offset = np.arange(rows)[:, None] * groups
        pos = np.bincount((offset + original_group[idx]).ravel(),
                          weights=event[idx].ravel(), minlength=rows * groups).reshape(rows, groups)
        neg = np.bincount((offset + original_group[idx]).ravel(),
                          weights=(1 - event[idx]).ravel(), minlength=rows * groups).reshape(rows, groups)
        denominator = pos.sum(axis=1) * neg.sum(axis=1)
        numerator = (pos * (np.cumsum(neg, axis=1) - .5 * neg)).sum(axis=1)
        result[start:start + rows] = np.divide(numerator, denominator,
            out=np.full(rows, np.nan), where=denominator > 0)
    return result


def forecast_panel(stage, draws=10000):
    """Partition-pure comparisons; reference and bins use event-fit training only."""
    audit = stage["audit"]
    reference = stage["contract"]["event_fit_rate"]
    names = ["S1", "S2", "S3", "S4", "historical_raw"]
    rows, calibration, states, paired = [], [], [], []
    boundaries = {}
    fit = audit.event_fit_eligible.to_numpy(bool)
    for name in names:
        interior = np.unique(np.quantile(audit.loc[fit, name].to_numpy(float), np.arange(.1, 1, .1)))
        boundaries[name] = interior.tolist()
    distributions = []
    for part in PERIODS:
        base = audit.partition.eq(part).to_numpy()
        samples = {"all_usable_decision_rows": base & audit.usable_decision.to_numpy(),
                   "event_fit_rows": base & audit.event_fit_eligible.to_numpy(),
                   "partition_pure_targets": base & audit.partition_pure_diagnostic_eligible.to_numpy()}
        for sample, mask in samples.items():
            if not mask.any():
                continue
            sub = audit.loc[mask]
            known = sub.realized_event.dropna()
            for name in names:
                std_name = name + "_standardized" if name != "historical_raw" else "historical_standardized"
                value, std = sub[name].to_numpy(), sub[std_name].to_numpy()
                row = {"partition": part, "sample": sample, "candidate": name, "rows": len(sub),
                       "known_target_rows": len(known), "event_count": int(known.sum()),
                       "event_rate": float(known.mean()), "threshold": stage["contract"]["threshold"],
                       "raw_mean": float(value.mean()), "raw_sd": float(value.std()),
                       "standardized_mean": float(std.mean()), "standardized_sd": float(std.std()),
                       "fitted_high_state_share": float((sub.p_high_fitted_order >= .5).mean()),
                       "loaded_high_state_share": float((sub.p_high_loaded_order >= .5).mean())}
                row.update({f"raw_p{int(100*q):02}": float(np.quantile(value, q)) for q in (0,.05,.25,.5,.75,.95,1)})
                row.update({f"standardized_p{int(100*q):02}": float(np.quantile(std, q)) for q in (0,.05,.25,.5,.75,.95,1)})
                distributions.append(row)
    pd.DataFrame(distributions).to_csv(OUT / "forecast_sample_distributions.csv", index=False)
    for part, _ in PERIODS.items():
        pure = (audit.partition.eq(part) & audit.partition_pure_diagnostic_eligible).to_numpy()
        eligible = audit.loc[pure].copy()
        event = eligible.realized_event.to_numpy(float)
        indices = stationary_indices(len(event), draws=draws,
                                     seed=2026100201 + list(PERIODS).index(part))
        reference_loss = np.square(reference - event)
        values = {name: eligible[name].to_numpy(float) for name in names}
        losses = {name: np.square(value - event) for name, value in values.items()}
        for name, value in values.items():
            auc_draws = bootstrap_auc(event, value, indices)
            valid_auc = auc_draws[np.isfinite(auc_draws)]
            difference = losses[name] - reference_loss
            brier_delta = difference[indices].mean(axis=1)
            std_name = name + "_standardized" if name != "historical_raw" else "historical_standardized"
            row = {"partition": part, "candidate": name, "target_rows": len(event),
                   "event_count": int(event.sum()), "event_rate": float(event.mean()),
                   "threshold": stage["contract"]["threshold"], "constant_training_rate": reference,
                   "constant_training_rate_brier": float(reference_loss.mean()),
                   "brier": float(losses[name].mean()), "paired_brier_minus_reference": float(difference.mean()),
                   "brier_difference_ci_low": float(np.quantile(brier_delta, .025)),
                   "brier_difference_ci_high": float(np.quantile(brier_delta, .975)),
                   "auc": float(roc_auc_score(event, value)) if len(np.unique(event)) == 2 else None,
                   "auc_ci_low": float(np.quantile(valid_auc, .025)) if len(valid_auc) else None,
                   "auc_ci_high": float(np.quantile(valid_auc, .975)) if len(valid_auc) else None,
                   "auc_valid_draws": len(valid_auc), "auc_single_class_draws": int(draws - len(valid_auc)),
                   "draws": draws, "expected_block_weeks": 4,
                   "raw_mean": float(value.mean()), "raw_sd": float(value.std()),
                   "raw_min": float(value.min()), "raw_max": float(value.max()),
                   "standardized_mean": float(eligible[std_name].mean()),
                   "standardized_sd": float(eligible[std_name].std(ddof=0)),
                   "standardized_min": float(eligible[std_name].min()),
                   "standardized_max": float(eligible[std_name].max()),
                   "high_state_share_argmax": float((eligible.p_high_fitted_order >= .5).mean())}
            rows.append(row)
            bins = np.searchsorted(boundaries[name], value, side="right")
            for group in range(len(boundaries[name]) + 1):
                mask = bins == group
                calibration.append({"partition": part, "candidate": name, "training_bin": group,
                    "count": int(mask.sum()), "mean_raw_score": float(value[mask].mean()) if mask.any() else None,
                    "realized_event_rate": float(event[mask].mean()) if mask.any() else None,
                    "lower_boundary": boundaries[name][group - 1] if group else None,
                    "upper_boundary": boundaries[name][group] if group < len(boundaries[name]) else None})
        for name in names:
            if name == "historical_raw":
                continue
            diff = losses[name] - losses["historical_raw"]
            draws_diff = diff[indices].mean(axis=1)
            paired.append({"partition": part, "candidate": name, "comparator": "historical_raw",
                           "paired_brier_difference": float(diff.mean()),
                           "ci_low": float(np.quantile(draws_diff, .025)),
                           "ci_high": float(np.quantile(draws_diff, .975)),
                           "rows": len(event), "draws": draws, "expected_block_weeks": 4})
        for model in ("fitted", "loaded"):
            state = eligible[f"p_high_{model}_order"].to_numpy() >= .5
            for high in (False, True):
                mask = state == high
                states.append({"partition": part, "path": model, "state": int(high),
                               "rule": "high iff p_high >= 0.5", "rows": int(mask.sum()),
                               "share": float(mask.mean()),
                               "next_variance_mean": float(eligible.loc[mask, "realized_target_variance"].mean()),
                               "event_rate": float(event[mask].mean()) if mask.any() else None})
    pd.DataFrame(rows).to_csv(OUT / "forecast_summary.csv", index=False)
    pd.DataFrame(calibration).to_csv(OUT / "forecast_calibration.csv", index=False, na_rep="NA")
    pd.DataFrame(states).to_csv(OUT / "state_conditioned_forecasts.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "forecast_paired_brier.csv", index=False)
    json_write(OUT / "forecast_protocol.json", {"schema": "round1_forecast/v1", "draws": draws,
               "stationary_expected_block_weeks": 4, "bootstrap_seed_by_partition": [2026100201, 2026100202, 2026100203],
               "target_policy": "signal and entire next ISO-week market target within same calendar partition; final observed partial week retained and flagged",
               "reference": "event-fit training event frequency, held fixed", "reference_rate": reference,
               "calibration": "training event-fit raw-score deciles; unique interior boundaries; searchsorted side right; empty groups retained",
               "calibration_interiors": boundaries, "probability_warning": "S3/S4 are state probabilities; S1/S2 heuristic event mappings are not automatically calibrated event probabilities"})
    # Reconstruct original diagnostic sample explicitly (including boundary-crossing targets).
    historical_rows = []
    for part in PERIODS:
        sub = audit.loc[audit.partition.eq(part) & audit.usable_decision].copy()
        # Legacy diagnostics shift AFTER dropping last no-execution signal, losing its target.
        sub = sub.loc[sub.signal_date.lt(audit.loc[audit.usable_decision, "signal_date"].max())]
        sub = sub.loc[sub.realized_event.notna()]
        event = sub.realized_event.to_numpy()
        historical_rows.append({"partition": part, "rows": len(sub), "event_count": int(event.sum()),
                                "reference_brier": float(np.mean(np.square(reference - event))),
                                "historical_brier": float(np.mean(np.square(sub.historical_raw.to_numpy() - event)))})
    pd.DataFrame(historical_rows).to_csv(OUT / "historical_forecast_reproduction.csv", index=False)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--forecast", action="store_true")
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    _, stage = build_corrected(write=True)
    if args.forecast:
        print(forecast_panel(stage, args.draws).to_string(index=False))
    else:
        print(json.dumps({k: stage["contract"][k] for k in
                          ("event_fit_rows", "event_fit_events", "q", "moments", "B_exact_equivalence")}, indent=2))


if __name__ == "__main__":
    main()
