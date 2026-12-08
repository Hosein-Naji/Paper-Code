"""Fail-closed validator for the Generation-3 production freeze."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..four_cell_v2_data import load_config as load_data_config
from ..four_cell_v2_diagnostic import load_diagnostic_config
from .four_cell_v2_env import (
    ACTION_DIM, COST_RATE, EPISODE_DECISIONS, REWARD_GAMMA, RL_CELLS, assert_cell_parity,
)
from .four_cell_v2_conventional import (
    clean_conventional_spec, simulate_conventional_validation,
)
from .four_cell_v2_panel import (
    BASE_SLICE, MARKET_FEATURES, OBS_DIM, TREATMENT_COLUMNS, TREATMENT_SLICE,
    TRAIN_END, VALIDATION_END, build_panel,
)
from .four_cell_v2_sac import SACConfig, uniform_entropy_upper_bound

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FREEZE = ROOT / "config" / "four_cell_v2_freeze.yaml"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _nested(mapping, dotted):
    value = mapping
    for key in dotted.split("."):
        value = value[key]
    return value


def _require_equal(cfg, dotted, expected):
    observed = _nested(cfg, dotted)
    _require(observed == expected,
             f"freeze drift at {dotted}: observed {observed!r}, expected {expected!r}")


def load_freeze(path=DEFAULT_FREEZE):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    _require(cfg.get("schema") == "four_cell_v2_production_freeze/v1",
             "unexpected production-freeze schema")
    _require(cfg.get("status") == "production_frozen_evaluation_sealed",
             "production freeze is not armed with evaluation sealed")
    return path, cfg


def validate_freeze(path=DEFAULT_FREEZE, build_runtime_panel=True):
    """Validate every frozen constant, file hash, teacher, and date boundary."""
    freeze_path, cfg = load_freeze(path)

    expected_scalars = {
        "governance.train_start": "1991-01-01",
        "governance.train_end": "2013-12-31",
        "governance.validation_start": "2014-01-01",
        "governance.validation_end": "2018-12-31",
        "governance.hard_max_return_date": "2018-12-31",
        "governance.evaluation_start": "2019-01-01",
        "governance.evaluation_end": "2025-12-31",
        "governance.evaluation_status": "sealed_unopened",
        "governance.permit_evaluation_returns": False,
        "design.cells": list(RL_CELLS),
        "design.matched_seeds": list(range(1, 11)),
        "observation.dimension": OBS_DIM,
        "observation.action_dimension": ACTION_DIM,
        "observation.base_dimensions_one_based": [1, 30],
        "observation.treatment_dimensions_one_based": [31, 36],
        "observation.base_byte_identical": True,
        "observation.R0_treatment_exact_zeros": True,
        "observation.treatment_channel_order": list(TREATMENT_COLUMNS),
        "observation.market_channel_order": list(MARKET_FEATURES),
        "portfolio.transaction_cost_rate": COST_RATE,
        "portfolio.risk_aversion": REWARD_GAMMA,
        "portfolio.episode_decisions": EPISODE_DECISIONS,
        "portfolio.exposure_bounds": [0.0, 1.0],
        "portfolio.terminal_transition": 52,
        "portfolio.terminal_target": "observed_reward_exactly_no_Q_or_entropy_bootstrap",
        "portfolio.ordinary_truncations_expected": 0,
        "conventional.C0.id": "clean_frozen_mean_p_h1",
        "conventional.C1.id": "clean_causal_time_varying_p_h1",
        "conventional.shared_risky_weights": True,
        "conventional.shared_state_variances": True,
        "conventional.only_differing_input": "probability_vector",
        "behavior_cloning.teacher_conventional_id": "corrected_C0",
        "behavior_cloning.teacher_kind": "clean_c0",
        "behavior_cloning.smoke": False,
        "training.max_gradient_steps": 100000,
        "training.validation_interval": 10000,
        "training.early_stop_armed_at": 60000,
        "training.patience": 3,
        "training.restore_best_checkpoint": True,
        "training.atomic_checkpoints": True,
        "training.safe_resume": True,
        "training.parallel_workers": 2,
        "training.deterministic_algorithms": True,
        "inference.primary_family": ["H1", "H2", "H3"],
        "inference.H2_contrast": "R1_minus_R0",
        "inference.H4_role": "prespecified_secondary_descriptive",
        "inference.H4_representation_mismatch": "R1_current_plus_h8_vs_C1_causal_h1",
    }
    for dotted, expected in expected_scalars.items():
        _require_equal(cfg, dotted, expected)

    # SACConfig itself is a second independent fail-closed specification.
    frozen_rl = cfg["rl"]
    sac = SACConfig()
    rl_fields = {
        "obs_dim": sac.obs_dim, "sleeves": sac.sleeves, "hidden": list(sac.hidden),
        "gamma": sac.gamma, "tau": sac.tau, "actor_lr": sac.actor_lr,
        "critic_lr": sac.critic_lr, "alpha_lr": sac.alpha_lr,
        "alpha_mode": sac.alpha_mode, "init_alpha": sac.init_alpha,
        "target_entropy": sac.target_entropy, "alpha_min": sac.alpha_min,
        "alpha_max": sac.alpha_max, "batch_size": sac.batch_size,
        "replay_capacity": sac.buffer_capacity, "learning_starts": sac.learning_starts,
        "updates_per_env_step": sac.updates_per_env_step,
    }
    for key, expected in rl_fields.items():
        _require(frozen_rl.get(key) == expected,
                 f"RL freeze drift at {key}: {frozen_rl.get(key)!r} != {expected!r}")
    upper = uniform_entropy_upper_bound(sac.sleeves)
    _require(float(frozen_rl["target_entropy"]) <= upper,
             "target entropy exceeds the uniform-density entropy upper bound")
    _require(abs(float(cfg["rl"]["uniform_entropy_upper_bound"]) - upper) < 1e-12,
             "recorded uniform entropy upper bound drift")

    diagnostic = load_diagnostic_config(ROOT / "config" / "four_cell_v2_diagnostic.yaml")
    stage1 = cfg["stage1"]
    _require(stage1["underlying"] == "ff_market" and stage1["frequency"] == "weekly",
             "Stage-1 must remain weekly ff_market")
    _require(stage1["states"] == 3, "Stage-1 state count drift")
    _require(stage1["emissions"] == diagnostic["stage1"]["features"],
             "Stage-1 emissions drift")
    _require(stage1["transition_covariates"] == diagnostic["stage1"]["transition_covariates"],
             "Stage-1 transition covariates drift")
    _require(stage1["macro_in_emissions"] is False and stage1["calibration"] == "none",
             "Stage-1 macro-emission/calibration drift")

    data_cfg = load_data_config(ROOT / "config" / "four_cell_v2_data.yaml")
    _require(str(data_cfg["partitions"]["evaluation"]["start"]) == "2019-01-01"
             and str(data_cfg["partitions"]["evaluation"]["end"]) == "2025-12-31",
             "data-layer evaluation partition drift")
    _require(cfg["declared_raw_source_archive_sha256"] == {
        key: value["archive_sha256"] for key, value in data_cfg["sources"].items()},
        "declared raw-source hashes drift from the data configuration")

    checked_hashes = {}
    for relative, expected in cfg["hashes"]["files"].items():
        target = (ROOT / relative).resolve()
        try:
            target.relative_to(ROOT.resolve())
        except ValueError as exc:
            raise ValueError(f"hashed path escapes repository: {relative}") from exc
        _require(target.is_file(), f"frozen source/artifact missing: {relative}")
        observed = sha256_file(target)
        _require(observed == expected,
                 f"frozen source/artifact hash mismatch: {relative}")
        checked_hashes[relative] = observed

    teacher_path = (ROOT / cfg["behavior_cloning"]["path"]).resolve()
    teacher_meta_path = (ROOT / cfg["behavior_cloning"]["metrics_path"]).resolve()
    teacher_meta = json.loads(teacher_meta_path.read_text(encoding="utf-8"))
    _require(teacher_meta["smoke"] is False, "production teacher is a smoke artifact")
    _require(teacher_meta["teacher"] == "clean_c0", "production teacher is not corrected C0")
    _require(teacher_meta["obs_dim"] == 36 and teacher_meta["step0_action_parity"] is True,
             "production teacher dimension/parity drift")
    _require(teacher_meta["treatment_input_weights_zero"] is True,
             "teacher treatment input weights are not frozen at zero")

    output_root = (ROOT / cfg["paths"]["production_output_root"]).resolve()
    try:
        output_root.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError("production output path escapes the repository") from exc

    panel = None
    parity = None
    if build_runtime_panel:
        panel = build_panel(diagnostic)
        _require(panel["signature"] == cfg["hashes"]["development_panel_signature"],
                 "frozen development-panel signature mismatch")
        _require(teacher_meta["panel_signature"] == panel["signature"],
                 "teacher was fitted on a different panel")
        _require(pd.DatetimeIndex(panel["dates"]).max() == VALIDATION_END,
                 "runtime panel does not end exactly at 2018-12-31")
        _require(panel["decisions"]["decision"].max() <= VALIDATION_END,
                 "runtime decision calendar crosses the sealed boundary")
        _require(panel["stage1_meta"]["emissions"] == stage1["emissions"],
                 "runtime Stage-1 emissions differ from freeze")
        _require(panel["stage1_meta"]["transition_covariates"] == stage1["transition_covariates"],
                 "runtime Stage-1 transition covariates differ from freeze")
        spec = clean_conventional_spec(panel)
        for key, observed in (("frozen_probability", spec["c0_probability"]),
                              ("state_variances", spec["state_variances"]),
                              ("risky_weights", spec["weights"])):
            _require(np.array_equal(np.asarray(cfg["conventional"][key], dtype=np.float64),
                                    np.asarray(observed, dtype=np.float64)),
                     f"corrected conventional {key} drift")
        _require(float(cfg["conventional"]["C0"]["frozen_exposure"]) == spec["c0_exposure"],
                 "corrected C0 exposure drift")
        frozen = np.tile(spec["c0_probability"], (len(panel["decisions"]), 1))
        known = simulate_conventional_validation(panel, spec, frozen)
        _require(np.array_equal(known["C0"]["daily_net_returns"],
                                known["C1"]["daily_net_returns"]),
                 "C0/C1 one-input known-answer return parity failed")
        parity = {
            "train": assert_cell_parity(panel, partition="train"),
            "validation": assert_cell_parity(panel, partition="validation"),
        }
        _require(parity["train"]["base_dims_compared"] == BASE_SLICE.stop
                 and parity["validation"]["base_dims_compared"] == BASE_SLICE.stop,
                 "R0/R1 base observation dimension drift")
        _require(TREATMENT_SLICE.start == 30 and TREATMENT_SLICE.stop == 36,
                 "treatment slice drift")

    return {
        "freeze_path": str(freeze_path),
        "freeze_sha256": sha256_file(freeze_path),
        "checked_file_hashes": checked_hashes,
        "entropy_upper_bound": upper,
        "panel_signature": panel["signature"] if panel is not None else None,
        "parity": parity,
        "teacher_path": str(teacher_path),
        "teacher_meta": teacher_meta,
        "output_root": str(output_root),
        "config": cfg,
        "panel": panel,
        "status": "VALID",
    }
