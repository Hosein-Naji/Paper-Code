#!/usr/bin/env python
"""Create the immutable post-validation/pre-holdout four-cell protocol manifest."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = Path("config/four_cell_confirmatory_protocol.yaml")
OUTPUT_PATH = Path("artifacts/four_cell/confirmatory_protocol_manifest.json")

# These files define or document the evaluation. The existing input manifest is
# included and remains responsible for fail-closed verification of its source and
# generated data artifacts.
LOCKED_FILES = [
    Path("config/four_cell_freeze.yaml"),
    PROTOCOL_PATH,
    Path("artifacts/four_cell/manifest_sha256.json"),
    Path("artifacts/four_cell/stage1_engine_slv1.json"),
    Path("outputs/four_cell/bc/shared_c0_actor.pt"),
    Path("outputs/four_cell/bc/shared_c0_actor_metric.json"),
    Path("outputs/four_cell/evaluation/validation/production_integrity.json"),
    Path("outputs/four_cell/sweep/four_cell_summary.json"),
    Path("src/four_cell_confirmatory_inference_v2.py"),
    Path("src/baselines.py"),
    Path("src/stats.py"),
    Path("src/rl/agent.py"),
    Path("src/rl/four_cell_config.py"),
    Path("src/rl/four_cell_env.py"),
    Path("src/rl/four_cell_panel.py"),
    Path("src/rl/four_cell_rules.py"),
    Path("src/rl/sleeve_env.py"),
    Path("src/rl/sleeve_rules.py"),
    Path("scripts/audit_four_cell_production.py"),
    Path("scripts/evaluate_four_cell_confirmatory_v2.py"),
    Path("scripts/test_four_cell_confirmatory_v2.py"),
    Path("scripts/freeze_four_cell_confirmatory_protocol.py"),
    Path("docs/four_cell_confirmatory_protocol_amendment.md"),
    Path("docs/four_cell_production_validation_report.md"),
    Path("docs/four_cell_production_validation_report_v2.md"),
    Path("outputs/four_cell/evaluation/validation/production_validation_diagnostics.json"),
    Path("outputs/four_cell/evaluation/validation/hypothesis_contrasts_per_seed.csv"),
    Path("outputs/four_cell/evaluation/validation/confirmatory_inference_validation_v2.json"),
    Path("outputs/four_cell/evaluation/validation/confirmatory_contrasts_validation_v2.csv"),
    Path("outputs/four_cell/evaluation/validation/posterior_policy_sensitivity_validation.csv"),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized(path: Path) -> str:
    return path.as_posix()


def selected_checkpoints(protocol: dict) -> list[Path]:
    expected_cells = ["R0", "R1"]
    expected_seeds = list(range(1, 11))
    if list(protocol.get("matched_seeds", [])) != expected_seeds:
        raise SystemExit("protocol must retain matched seeds 1-10 in order")

    selected = protocol.get("selected_checkpoints", {})
    if list(selected) != expected_cells:
        raise SystemExit("protocol must select exactly R0 and R1 checkpoints")

    paths: list[Path] = []
    for cell in expected_cells:
        if list(selected[cell]) != expected_seeds:
            raise SystemExit(f"protocol must select exactly seeds 1-10 for {cell}")
        for seed in expected_seeds:
            expected = Path(f"outputs/four_cell/sweep/{cell}_seed{seed}/best.pt")
            actual = Path(selected[cell][seed])
            if normalized(actual) != normalized(expected):
                raise SystemExit(f"selected checkpoint drift: {cell} seed {seed}")
            paths.append(actual)
    return paths


def main() -> None:
    os.chdir(ROOT)
    protocol = yaml.safe_load(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "four_cell_confirmatory_v2":
        raise SystemExit("unexpected confirmatory protocol id")
    if protocol.get("confirmatory_gate", {}).get("holdout_status_at_freeze") != "unopened":
        raise SystemExit("protocol does not declare an unopened holdout")

    forbidden_dirs = [
        Path("outputs/four_cell/evaluation/exploratory"),
        Path("outputs/four_cell/evaluation/confirmatory"),
    ]
    existing = [normalized(path) for path in forbidden_dirs if path.exists()]
    if existing:
        raise SystemExit("refusing pre-holdout freeze; forbidden output exists: " + ", ".join(existing))

    checkpoints = selected_checkpoints(protocol)
    all_paths = LOCKED_FILES + checkpoints
    duplicates = sorted({normalized(path) for path in all_paths if all_paths.count(path) > 1})
    if duplicates:
        raise SystemExit("duplicate locked paths: " + ", ".join(duplicates))

    missing = [normalized(path) for path in all_paths if not path.is_file()]
    if missing:
        raise SystemExit("cannot freeze; missing file(s): " + ", ".join(missing))

    files = {
        normalized(path): {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
        for path in sorted(all_paths, key=normalized)
    }
    manifest = {
        "schema": "four_cell_confirmatory_protocol_manifest/v1",
        "protocol_id": protocol["protocol_id"],
        "freeze_date": str(protocol["amendment_date"]),
        "timing": "post_validation_pre_holdout",
        "holdout_status": "unopened",
        "selected_cells": ["R0", "R1"],
        "matched_seeds": list(range(1, 11)),
        "selected_checkpoint_count": len(checkpoints),
        "forbidden_evaluation_outputs_absent": [normalized(path) for path in forbidden_dirs],
        "files": files,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH} with {len(files)} locked files")
    print(f"Protocol SHA-256: {files[normalized(PROTOCOL_PATH)]['sha256']}")
    print(f"Selected checkpoints: {len(checkpoints)}")
    print("Holdout status: unopened")


if __name__ == "__main__":
    main()
