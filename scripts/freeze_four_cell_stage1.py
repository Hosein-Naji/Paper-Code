#!/usr/bin/env python
"""Reproduce and freeze the exact Stage-1 engine used by the four-cell experiment.

This is a provenance operation, not a model search.  It repeats the already-declared
SLV-1 fit recipe, verifies the resulting filtered and one-step forecast posteriors
against the frozen CSV inputs, and persists the fitted scaler/HMM parameters.
"""
import hashlib
import json
import os
import random
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import JOINT_FEATURES, REGIME_K, TRAIN_END
from src.macro_lags import MACRO_ENGINE_COLS, MACRO_RELEASE_LAGS, load_engine_macro
from src.regime_engines import StudentTHMMDiagonal
from src.regimes import construct_daily_joint_features


RV_IDX = JOINT_FEATURES.index("realized_variance")
FEATURE_NAMES = list(JOINT_FEATURES) + list(MACRO_ENGINE_COLS)
POSTERIOR_TOL = 1e-10


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _fit_student_t(X_train, states=3, restarts=8):
    best = None
    for restart in range(restarts):
        candidate = StudentTHMMDiagonal(states, random_state=restart).fit(X_train)
        if best is None or candidate.loglik_ > best.loglik_:
            best = candidate
    return best


def freeze_stage1(output_path=None):
    """Fit, verify, and atomically persist the exact frozen SLV-1 engine."""
    os.chdir(ROOT)
    np.random.seed(42)
    random.seed(42)

    output_path = output_path or os.path.join(
        "artifacts", "four_cell", "stage1_engine_slv1.json"
    )
    canonical_path = os.path.join(
        "artifacts", "four_cell", "regime_primary_daily_slv1.csv"
    )

    daily_log_returns = pd.read_parquet("log_returns.parquet")
    daily_log_returns = daily_log_returns[sorted(daily_log_returns.columns)]
    availability = daily_log_returns.notna()
    simple_returns = np.expm1(daily_log_returns.fillna(0.0))
    book_return = (
        (simple_returns * availability).sum(axis=1)
        / availability.sum(axis=1).clip(lower=1)
    )
    market_features = construct_daily_joint_features(
        daily_log_returns, book_return
    ).dropna()
    macro = load_engine_macro(market_features.index)
    features = pd.concat([market_features, macro], axis=1).dropna()

    train_mask = features.index <= TRAIN_END
    scaler = StandardScaler().fit(features.loc[train_mask, FEATURE_NAMES].values)
    X_train = scaler.transform(features.loc[train_mask, FEATURE_NAMES].values)
    X_full = scaler.transform(features[FEATURE_NAMES].values)
    model = _fit_student_t(X_train, states=REGIME_K, restarts=8)

    order = np.argsort(model.mu[:, RV_IDX])
    old_to_new = {int(old): int(new) for new, old in enumerate(order)}

    def relabel_probabilities(probabilities):
        out = np.zeros_like(probabilities)
        for old, new in old_to_new.items():
            out[:, new] = probabilities[:, old]
        return out

    filtered = relabel_probabilities(model.filtered(X_full))
    transition = np.zeros_like(model.A)
    for old_from, new_from in old_to_new.items():
        for old_to, new_to in old_to_new.items():
            transition[new_from, new_to] = model.A[old_from, old_to]
    initial = relabel_probabilities(model.pi[None, :])[0]
    forecast = np.vstack([initial @ transition, filtered[:-1] @ transition])

    frozen = pd.read_csv(canonical_path, index_col=0, parse_dates=True)
    if not frozen.index.equals(features.index):
        raise RuntimeError("Stage-1 feature grid does not match the frozen posterior grid")
    filtered_cols = [f"p_regime_{state}" for state in range(REGIME_K)]
    forecast_cols = [f"pred_p_regime_{state}" for state in range(REGIME_K)]
    filtered_error = float(
        np.max(np.abs(frozen[filtered_cols].values - filtered))
    )
    forecast_error = float(
        np.max(np.abs(frozen[forecast_cols].values - forecast))
    )
    hard_match = bool(
        np.array_equal(frozen["hard_label"].astype(int).values, filtered.argmax(1))
    )
    if filtered_error > POSTERIOR_TOL or forecast_error > POSTERIOR_TOL or not hard_match:
        raise RuntimeError(
            "Re-fitted Stage-1 engine does not reproduce the frozen signal: "
            f"filtered={filtered_error:.3e}, forecast={forecast_error:.3e}, "
            f"hard_match={hard_match}"
        )

    stationary_eigenvalues, stationary_vectors = np.linalg.eig(transition.T)
    stationary_idx = int(np.argmin(np.abs(stationary_eigenvalues - 1.0)))
    stationary = np.real(stationary_vectors[:, stationary_idx])
    stationary = stationary / stationary.sum()

    payload = {
        "schema": "four_cell_stage1_engine/v1",
        "status": "exact_reproduction_of_frozen_signal",
        "engine": "StudentTHMMDiagonal",
        "state_count": int(REGIME_K),
        "state_order": "ascending realized-variance emission mean",
        "feature_names": FEATURE_NAMES,
        "macro_release_lags_trading_days": {
            str(key): int(value) for key, value in MACRO_RELEASE_LAGS.items()
        },
        "fit_recipe": {
            "training_end": str(pd.Timestamp(TRAIN_END).date()),
            "training_rows": int(train_mask.sum()),
            "random_seed": 42,
            "restarts": 8,
            "selected_train_loglik": float(model.loglik_),
        },
        "source_sha256": {
            "log_returns.parquet": _sha256("log_returns.parquet"),
            "macro_features_daily_fred.csv": _sha256("macro_features_daily_fred.csv"),
            canonical_path.replace("\\", "/"): _sha256(canonical_path),
        },
        "scaler": {
            "mean": scaler.mean_.astype(float).tolist(),
            "scale": scaler.scale_.astype(float).tolist(),
        },
        "parameters_rv_ordered": {
            "initial_probability": initial.astype(float).tolist(),
            "transition_matrix": transition.astype(float).tolist(),
            "emission_mean": model.mu[order].astype(float).tolist(),
            "emission_diagonal_scale": model.var[order].astype(float).tolist(),
            "degrees_of_freedom": model.nu[order].astype(float).tolist(),
            "stationary_distribution": stationary.astype(float).tolist(),
            "expected_duration_trading_days": (
                1.0 / (1.0 - np.diag(transition))
            ).astype(float).tolist(),
        },
        "reproduction_check": {
            "posterior_tolerance": POSTERIOR_TOL,
            "max_abs_filtered_posterior_error": filtered_error,
            "max_abs_one_step_forecast_error": forecast_error,
            "hard_label_exact_match": hard_match,
            "verified_rows": int(len(features)),
        },
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    temporary = output_path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(temporary, output_path)
    return payload


def main():
    payload = freeze_stage1()
    check = payload["reproduction_check"]
    print(
        "Stage-1 engine frozen with exact signal reproduction: "
        f"filtered max error={check['max_abs_filtered_posterior_error']:.3e}; "
        f"forecast max error={check['max_abs_one_step_forecast_error']:.3e}; "
        f"rows={check['verified_rows']}"
    )


if __name__ == "__main__":
    main()
