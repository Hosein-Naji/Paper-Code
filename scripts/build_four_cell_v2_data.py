#!/usr/bin/env python
"""Acquire/reuse frozen French archives and materialize the isolated four_cell_v2 data layer."""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.four_cell_v2_data import (  # noqa: E402
    DEFAULT_CONFIG,
    construct_from_frozen_raw,
    load_config,
    sha256_file,
)


def _repo_key(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _file_record(path: Path) -> dict[str, Any]:
    return {"sha256": sha256_file(path), "size_bytes": int(path.stat().st_size)}


def verify_historical_integrity(config: dict[str, Any]) -> dict[str, str]:
    verified: dict[str, str] = {}
    for relative_path, expected in config["historical_integrity_baseline_sha256"].items():
        path = ROOT / relative_path
        if not path.is_file():
            raise SystemExit(f"historical frozen file is missing: {relative_path}")
        actual = sha256_file(path)
        if actual != expected:
            raise SystemExit(f"historical frozen file changed: {relative_path}")
        verified[relative_path] = actual
    return verified


def acquire_or_verify_raw(config: dict[str, Any], allow_download: bool) -> dict[str, Any]:
    raw_root = ROOT / config["paths"]["raw_root"]
    raw_root.mkdir(parents=True, exist_ok=True)
    records: dict[str, Any] = {}
    for source_id, source in config["sources"].items():
        destination = raw_root / source["archive_filename"]
        downloaded = False
        if not destination.exists():
            if not allow_download:
                raise SystemExit(
                    f"missing official raw archive {destination}; rerun with --download-missing"
                )
            partial = destination.with_suffix(destination.suffix + ".partial")
            if partial.exists():
                partial.unlink()
            try:
                with urllib.request.urlopen(source["official_url"], timeout=120) as response:
                    payload = response.read()
                partial.write_bytes(payload)
            except Exception as exc:
                if partial.exists():
                    partial.unlink()
                raise SystemExit(
                    f"official source download failed for {source_id}; no substitute is permitted: {exc}"
                ) from exc
            actual = sha256_file(partial)
            if actual != source["archive_sha256"]:
                partial.unlink()
                raise SystemExit(
                    f"official archive bytes changed for {source_id}: {actual}; "
                    "freeze a reviewed new data version instead of silently accepting them"
                )
            partial.replace(destination)
            downloaded = True
        actual = sha256_file(destination)
        if actual != source["archive_sha256"]:
            raise SystemExit(f"raw checksum mismatch for {destination}")
        records[source_id] = {
            "name": source["name"],
            "official_url": source["official_url"],
            "retrieved_at_utc": config["retrieved_at_utc"],
            "archive_path": _repo_key(destination),
            "archive_filename": source["archive_filename"],
            "archive_member": source["archive_member"],
            "archive_sha256": actual,
            "archive_size_bytes": int(destination.stat().st_size),
            "source_release": source["source_release"],
            "downloaded_this_run": downloaded,
        }
    return records


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, engine="pyarrow", compression="zstd", index=True)
    temporary.replace(path)


def materialize(
    config_path: str | Path = DEFAULT_CONFIG,
    output_root_override: str | Path | None = None,
    allow_download: bool = False,
) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    historical = verify_historical_integrity(config)
    raw_records = acquire_or_verify_raw(config, allow_download)
    raw_root = ROOT / config["paths"]["raw_root"]
    output_root = (
        Path(output_root_override).resolve()
        if output_root_override is not None
        else (ROOT / config["paths"]["artifact_root"]).resolve()
    )
    output_root.mkdir(parents=True, exist_ok=True)

    built = construct_from_frozen_raw(config, raw_root)
    frames = {
        "vw_simple_returns": built.vw_simple,
        "vw_log_returns": built.vw_log,
        "vw_wealth_index": built.vw_wealth,
        "ew_simple_returns": built.ew_simple,
        "ew_log_returns": built.ew_log,
        "ew_wealth_index": built.ew_wealth,
        "factors": built.factors,
        "calendar": built.calendar,
    }
    output_paths: dict[str, Path] = {}
    for output_id, frame in frames.items():
        path = output_root / config["outputs"][output_id]
        _write_parquet(frame, path)
        output_paths[output_id] = path

    if not built.vw_simple.index.equals(built.ew_simple.index):
        raise AssertionError("VW and EW artifact date grids differ")
    if not built.vw_simple.index.equals(built.factors.index):
        raise AssertionError("industry and factor artifact date grids differ")
    if not built.vw_simple.index.equals(built.calendar.index):
        raise AssertionError("calendar and return artifact date grids differ")

    code_paths = [
        config_path,
        ROOT / "src" / "four_cell_v2_data.py",
        ROOT / "scripts" / "build_four_cell_v2_data.py",
    ]
    all_frozen_paths = [
        ROOT / record["archive_path"] for record in raw_records.values()
    ] + code_paths + list(output_paths.values())
    file_records = {_repo_key(path): _file_record(path) for path in sorted(all_frozen_paths, key=_repo_key)}

    partition_rows = {
        name: int((built.calendar["partition"] == name).sum()) for name in config["partitions"]
    }
    manifest = {
        "schema": "four_cell_v2_data_manifest/v1",
        "namespace": "four_cell_v2",
        "manifest_version_date": "2026-08-30",
        "retrieval_timestamp_utc": config["retrieved_at_utc"],
        "status": "data_layer_complete_pre_stage1_no_performance_evaluation",
        "sources": raw_records,
        "panels": {
            "vw": {
                "designation": "primary",
                "description": "12 value-weighted historically reconstructed industry portfolio total returns",
            },
            "ew": {
                "designation": "prespecified robustness; materialized but not evaluated",
                "description": "12 equal-weighted historically reconstructed industry portfolio total returns",
            },
        },
        "source_coverage": built.metadata["source_coverage"],
        "retained_coverage": built.metadata["retained_coverage"],
        "partitions": {
            name: {
                **config["partitions"][name],
                **built.metadata["calendar"]["partition_statistics"][name],
            }
            for name in config["partitions"]
        },
        "partition_row_counts": partition_rows,
        "source_parsing": built.metadata["source_parsing"],
        "columns": built.metadata["columns"],
        "units": built.metadata["units"],
        "alignment": built.metadata["alignment"],
        "calendar_diagnostics": built.metadata["calendar"],
        "wealth_index": {
            "generated": True,
            "method": config["processing"]["wealth_index_method"],
            "interpretation": "mechanically reconstructed and normalized wealth index, not an observed tradable price",
        },
        "evaluation_isolation": {
            "evaluation_partition_name": "evaluation",
            "evaluation_used_for_fitting": False,
            "evaluation_used_for_scaling": False,
            "evaluation_used_for_imputation": False,
            "evaluation_used_for_validation": False,
            "evaluation_used_for_quality_threshold_selection": False,
            "evaluation_or_descriptive_performance_calculated": False,
            "training_derived_transformations": config["processing"]["training_derived_transformations"],
        },
        "scientific_limits": {
            **config["scientific_limits"],
            "statement": (
                "Internal constituent turnover and transaction costs inside the French research "
                "portfolios are not observed or modeled. A future transaction-cost model may apply "
                "only to reallocations between the 12 industry sleeves."
            ),
        },
        "artifact_inventory": {
            output_id: {
                "path": _repo_key(path),
                **_file_record(path),
                "rows": int(len(frames[output_id])),
                "columns": list(map(str, frames[output_id].columns)),
            }
            for output_id, path in output_paths.items()
        },
        "parser_and_configuration_hashes": {
            _repo_key(path): sha256_file(path) for path in code_paths
        },
        "historical_integrity": {
            "verified_unchanged": True,
            "files": historical,
        },
        "files": file_records,
    }
    manifest_path = output_root / "data_manifest_v1.json"
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary_manifest.replace(manifest_path)
    print(json.dumps({
        "status": "COMPLETE",
        "artifact_root": _repo_key(output_root),
        "manifest": _repo_key(manifest_path),
        "canonical_rows": int(len(built.calendar)),
        "partition_rows": partition_rows,
        "source_last_date": built.metadata["source_coverage"]["industries_vw"]["last_date"],
        "historical_integrity": "PASS",
        "performance_evaluation": "NOT_RUN",
    }, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--download-missing", action="store_true")
    args = parser.parse_args()
    materialize(args.config, args.output_root, args.download_missing)


if __name__ == "__main__":
    main()
