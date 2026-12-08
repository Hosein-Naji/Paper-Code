"""Build the final preparation manifest after report and tests exist."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "stage1_lock_rl_information_test"
REPORT = ROOT / "docs" / "stage1_lock_rl_information_test_preparation_report.md"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    required = [
        "stage1_final_lock.json", "stage1_signal_provenance.json", "stage1_signal_weekly.csv",
        "raw_feature_block_X.csv", "base_feature_block_B.csv", "observation_schema.json",
        "universe_lock.json", "benchmark_lock.json", "c0_c1_reconciliation.json",
        "rl_registry_prepared.json", "paired_seed_plan.json", "hypothesis_registry.json",
        "commands_to_run.txt", "expected_output_schema.json", "integrity_audit.json", "test_results.json",
    ]
    missing = [name for name in required if not (OUT / name).is_file()]
    if missing or not REPORT.is_file():
        raise FileNotFoundError(f"missing required preparation artifacts: {missing}")
    tests = json.loads((OUT / "test_results.json").read_text(encoding="utf-8"))
    registry = json.loads((OUT / "rl_registry_prepared.json").read_text(encoding="utf-8"))
    integrity = json.loads((OUT / "integrity_audit.json").read_text(encoding="utf-8"))
    if tests["status"] != "pass" or registry["status"] != "frozen_not_executed":
        raise ValueError("preparation not in a finalizable state")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                capture_output=True, timeout=10).stdout.strip() or None
    except Exception:
        commit = None
    manifest = {
        "schema": "stage1_lock_rl_information_artifact_manifest/v1",
        "status": "prepared_not_executed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "canonical_project_root": str(ROOT),
        "git_commit": commit,
        "hard_max_date": "2018-12-31",
        "training_period": ["1991-01-01", "2013-12-31"],
        "validation_period": ["2014-01-01", "2018-12-31"],
        "rl_training_executed": False,
        "integrity_status": integrity["status"],
        "test_summary": {"status": tests["status"], "passed": tests["passed"], "total": tests["total"]},
        "artifacts": {name: {"sha256": digest(OUT / name), "bytes": (OUT / name).stat().st_size}
                      for name in required},
        "report": {"path": str(REPORT.relative_to(ROOT)).replace("\\", "/"),
                   "sha256": digest(REPORT), "bytes": REPORT.stat().st_size},
        "registry_source_hashes": registry["source_hashes"],
    }
    path = OUT / "artifact_manifest.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(json.dumps({"status": manifest["status"], "artifacts": len(required) + 1,
                      "tests": manifest["test_summary"]}, indent=2))


if __name__ == "__main__":
    main()
