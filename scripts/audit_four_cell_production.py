#!/usr/bin/env python
"""Fail-closed integrity audit for the isolated 20-fit four-cell production sweep."""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src.rl.four_cell_config import FREEZE, architecture
from src.rl.four_cell_panel import build_four_cell_panel, four_cell_panel_signature


EXPECTED = [f"{cell}_seed{seed}" for cell in ("R0", "R1") for seed in range(1, 11)]
FINITE_METRIC_KEYS = (
    "best_sharpe", "best_logwealth", "best_worst_fold_logwealth",
    "train_mean_exposure", "val_mean_exposure", "final_mean_exposure",
    "median_L_over_bt", "mean_L_over_bt", "train_exp_cap_frac", "train_exp_mean",
)
WARMUP_OPTIONAL_COLUMNS = {
    "critic_loss", "actor_loss", "alpha", "entropy", "actor_q_term", "actor_ent_term",
    "score_logstd_mean", "lev_logstd_mean", "score_capfrac",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def checkpoint_step_and_finite(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    finite = True
    for block in ("actor", "critic1", "critic2", "critic1_target", "critic2_target"):
        for value in state.get(block, {}).values():
            if torch.is_tensor(value) and not bool(torch.isfinite(value).all()):
                finite = False
    return int(state.get("global_step", -1)), finite


def audit(sweep_root, require_complete=True):
    errors, warnings, rows = [], [], []
    expected_set = set(EXPECTED)
    actual_dirs = sorted(
        name for name in os.listdir(sweep_root)
        if os.path.isdir(os.path.join(sweep_root, name))
    ) if os.path.isdir(sweep_root) else []
    unexpected = sorted(set(actual_dirs) - expected_set)
    missing = sorted(expected_set - set(actual_dirs))
    if unexpected:
        errors.append(f"unexpected seed directories: {unexpected}")
    if require_complete and missing:
        errors.append(f"missing seed directories: {missing}")

    manifest_path = os.path.join("artifacts", "four_cell", "manifest_sha256.json")
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    freeze_path = os.path.join("config", "four_cell_freeze.yaml")
    recorded_freeze = manifest["sources"]["config/four_cell_freeze.yaml"]
    if sha256(freeze_path) != recorded_freeze:
        errors.append("four-cell freeze hash differs from the input manifest")

    panel = build_four_cell_panel(FREEZE["artifacts"]["regime_engine"])
    panel_sig = four_cell_panel_signature(panel)
    bc_path = FREEZE["artifacts"]["bc_path"]
    bc_metric_path = os.path.splitext(bc_path)[0] + "_metric.json"
    bc_metric = json.load(open(bc_metric_path, encoding="utf-8"))
    if bc_metric.get("smoke") is not False:
        errors.append("shared BC is not a production clone")
    if bc_metric.get("panel_signature") != panel_sig:
        errors.append("shared BC panel signature mismatch")
    if bc_metric.get("step0_action_parity") is not True:
        errors.append("shared BC step-0 parity is not attested")
    if bc_metric.get("teacher") != "C0_VolTarget" or bc_metric.get("shared_between") != ["R0", "R1"]:
        errors.append("shared BC teacher/arm declaration mismatch")

    summary_path = os.path.join(sweep_root, "four_cell_summary.json")
    summary = json.load(open(summary_path, encoding="utf-8")) if os.path.exists(summary_path) else None
    if require_complete and summary is None:
        errors.append("four_cell_summary.json is missing")
    if summary is not None:
        if summary.get("smoke") is not False or summary.get("cells") != ["R0", "R1"]:
            errors.append("summary is not the exact production R0/R1 sweep")
        if summary.get("seeds") != list(range(1, 11)) or int(summary.get("steps", -1)) != 100000:
            errors.append("summary seed set or maximum-step cap differs from freeze")
        sm_bc = summary.get("bc_metric", {})
        if sm_bc.get("panel_signature") != panel_sig or sm_bc.get("smoke") is not False:
            errors.append("summary shared-BC/panel signature mismatch")
        if require_complete and set(summary.get("runs", {})) != expected_set:
            errors.append("summary run keys are not exactly the expected 20 fits")

    actor_hidden, critic_hidden = architecture()
    for name in EXPECTED:
        cell, seed_text = name.split("_seed")
        seed = int(seed_text)
        seed_dir = os.path.join(sweep_root, name)
        row = {"cell": cell, "seed": seed, "status": "missing", "warnings": []}
        if not os.path.isdir(seed_dir):
            rows.append(row)
            continue
        required = ("DONE", "metric.json", "history.npy", "best.pt", "checkpoint.pt")
        absent = [f for f in required if not os.path.exists(os.path.join(seed_dir, f))]
        if absent:
            row["status"] = "incomplete"
            row["warnings"].append("missing " + ", ".join(absent))
            if require_complete:
                errors.append(f"{name}: incomplete ({', '.join(absent)})")
            rows.append(row)
            continue

        try:
            metric = json.load(open(os.path.join(seed_dir, "metric.json"), encoding="utf-8"))
            history = np.load(os.path.join(seed_dir, "history.npy"), allow_pickle=True).item()
            best_step_file, best_finite = checkpoint_step_and_finite(os.path.join(seed_dir, "best.pt"))
            restored_step_file, restored_finite = checkpoint_step_and_finite(os.path.join(seed_dir, "checkpoint.pt"))
        except Exception as exc:
            errors.append(f"{name}: unreadable artifact: {exc}")
            row["status"] = "invalid"
            row["warnings"].append(str(exc))
            rows.append(row)
            continue

        run_errors = []
        if metric.get("variant") != cell or int(metric.get("seed", -1)) != seed:
            run_errors.append("metric identity mismatch")
        if metric.get("arm") != "four_cell" or metric.get("algo") != "sac":
            run_errors.append("arm/algorithm mismatch")
        if int(metric.get("total_timesteps", -1)) != 100000:
            run_errors.append("maximum-step cap mismatch")
        if metric.get("actor_hidden_dims") != list(actor_hidden) or metric.get("critic_hidden_dims") != list(critic_hidden):
            run_errors.append("architecture mismatch")
        if metric.get("alpha_mode") != "fixed" or float(metric.get("alpha", float("nan"))) != 0.003:
            run_errors.append("entropy-temperature mismatch")
        if float(metric.get("r1_oversample", float("nan"))) != 1.0:
            run_errors.append("replay is not attested uniform")
        es = metric.get("early_stopping", {})
        if not (es.get("enabled") is True and int(es.get("earliest_step", -1)) == 60000 and
                int(es.get("patience", -1)) == 3):
            run_errors.append("early-stopping configuration mismatch")
        completed = int(metric.get("completed_steps", -1))
        if completed <= 0 or completed > 100000 or completed % 10000:
            run_errors.append("invalid completed step")
        if es.get("stopped"):
            if int(es.get("stop_step", -1)) != completed or completed < 60000:
                run_errors.append("invalid early-stop record")
        elif completed != 100000:
            run_errors.append("run ended below cap without an early stop")
        if metric.get("restored_best_checkpoint") is not True:
            run_errors.append("best checkpoint was not restored")
        best_step = int(metric.get("best_step", -1))
        if best_step_file != best_step or restored_step_file != best_step:
            run_errors.append("best/restored checkpoint step mismatch")
        if not best_finite or not restored_finite:
            run_errors.append("non-finite model tensor")
        for key in FINITE_METRIC_KEYS:
            if not finite_number(metric.get(key)):
                run_errors.append(f"non-finite required metric {key}")
        if metric.get("selection_fail") is True:
            run_errors.append("checkpoint selection eligibility failed")

        val_steps = np.asarray(history.get("val_step", []), dtype=float)
        val_lw = np.asarray(history.get("val_logwealth", []), dtype=float)
        val_sh = np.asarray(history.get("val_sharpe", []), dtype=float)
        if not (len(val_steps) and len(val_steps) == len(val_lw) == len(val_sh) and
                np.isfinite(val_steps).all() and np.isfinite(val_lw).all() and np.isfinite(val_sh).all()):
            run_errors.append("invalid validation history")
        if len(val_steps) and (best_step not in set(val_steps.astype(int))):
            run_errors.append("best step absent from validation history")
        train_exp = np.asarray(history.get("train_exposure_all", []), dtype=float)
        if not len(train_exp) or not np.isfinite(train_exp).all():
            run_errors.append("non-finite or empty training exposure history")

        warmup_nan_placeholders = 0
        with open(os.path.join(seed_dir, "train_log.csv"), newline="", encoding="utf-8") as f:
            train_rows = list(csv.DictReader(f))
        if not train_rows:
            run_errors.append("empty train_log.csv")
        for train_row in train_rows:
            step = int(train_row["step"])
            for key, text in train_row.items():
                if key == "step":
                    continue
                try:
                    value = float(text)
                except (TypeError, ValueError):
                    run_errors.append(f"non-numeric train log value at step {step}: {key}={text!r}")
                    continue
                if math.isinf(value):
                    run_errors.append(f"infinite train log value at step {step}: {key}")
                elif math.isnan(value):
                    if step <= int(FREEZE["training"]["learning_starts"]) and key in WARMUP_OPTIONAL_COLUMNS:
                        warmup_nan_placeholders += 1
                    else:
                        run_errors.append(f"unexpected NaN train log value at step {step}: {key}")

        summary_metric = (summary or {}).get("runs", {}).get(name, {})
        runtime = summary_metric.get("wall_runtime_seconds")
        if summary is not None and not finite_number(runtime):
            run_errors.append("missing/non-finite runtime in summary")
        if run_errors:
            errors.extend(f"{name}: {message}" for message in run_errors)
        row.update({
            "status": "valid" if not run_errors else "invalid",
            "completed_step": completed,
            "best_checkpoint_step": best_step,
            "early_stopped": bool(es.get("stopped")),
            "early_stop_step": es.get("stop_step"),
            "best_validation_log_wealth": float(metric["best_logwealth"]),
            "selected_checkpoint_sharpe": float(metric["best_sharpe"]),
            "runtime_seconds": float(runtime) if finite_number(runtime) else None,
            "restored_best_checkpoint": bool(metric.get("restored_best_checkpoint")),
            "warmup_nan_placeholders": int(warmup_nan_placeholders),
            "warnings": row["warnings"] + run_errors,
        })
        rows.append(row)

    result = {
        "schema": "four_cell_production_integrity/v1",
        "gate": "GO" if not errors and len(rows) == 20 and all(r["status"] == "valid" for r in rows) else "HOLD",
        "sweep_root": sweep_root,
        "expected": EXPECTED,
        "actual_seed_directories": actual_dirs,
        "panel_signature": panel_sig,
        "freeze_sha256": sha256(freeze_path),
        "bc_metric": bc_metric,
        "errors": errors,
        "warnings": warnings,
        "runs": rows,
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-root", default=os.path.join("outputs", "four_cell", "sweep"))
    ap.add_argument("--allow-incomplete", action="store_true")
    ap.add_argument("--out", default=os.path.join("outputs", "four_cell", "evaluation", "validation",
                                                   "production_integrity.json"))
    args = ap.parse_args()
    result = audit(args.sweep_root, require_complete=not args.allow_incomplete)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    os.replace(args.out + ".tmp", args.out)
    print(json.dumps({"gate": result["gate"], "valid": sum(r["status"] == "valid" for r in result["runs"]),
                      "incomplete": sum(r["status"] in ("missing", "incomplete") for r in result["runs"]),
                      "errors": result["errors"]}, indent=2))
    if result["gate"] != "GO" and not args.allow_incomplete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
