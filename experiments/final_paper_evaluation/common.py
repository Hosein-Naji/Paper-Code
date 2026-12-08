from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "final_paper_evaluation"
DOC = ROOT / "docs" / "final_paper_evaluation_report.md"
LOCK_NAMES = ("final_design_lock.json", "analysis_plan.json", "checkpoint_manifest.json", "source_manifest.json")
SLEEVES = ("NoDur", "Durbl", "Manuf", "Enrgy", "Chems", "BusEq", "Telcm", "Utils", "Shops", "Hlth", "Money", "Other", "VUSTX")
SEEDS = (11, 23, 47)
CONFIGS = ("Q0_CORRECTED_CURRENT", "Q1_LOG")
ARMS = ("R0", "R1")
STEPS = (80000, 90000, 100000)
TRAIN_END = "2013-12-31"
DEV_END = "2018-12-31"
TEST_START = "2019-01-01"
TEST_END = "2025-12-31"
ACK = "I_ACKNOWLEDGE_THIS_OPENS_THE_LOCKED_2019_2025_EVALUATION"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(value, encoding="utf-8")
    os.replace(tmp, path)


def verify_seal() -> dict:
    seal = read_json(OUT / "pre_evaluation_seal.json")
    if seal.get("schema") != "final_paper_pre_evaluation_seal/v1" or seal.get("status") not in ("SEALED_BEFORE_TEST_OPEN", "SEALED_WITH_TRANSPORT_AMENDMENT_001", "SEALED_WITH_RECONCILIATION_AMENDMENT_002", "SEALED_WITH_FILTER_ANCHOR_AMENDMENT_003", "SEALED_WITH_BENCHMARK_INDEX_AMENDMENT_004"):
        raise RuntimeError("pre-evaluation seal is absent or invalid")
    if seal.get("status") == "SEALED_WITH_TRANSPORT_AMENDMENT_001":
        amendment = OUT / "seal_amendment_001.json"
        if not amendment.is_file() or digest(amendment) != seal.get("amendment_sha256"):
            raise RuntimeError("transport seal amendment is absent or changed")
    if seal.get("status") == "SEALED_WITH_RECONCILIATION_AMENDMENT_002":
        for name,key in (("seal_amendment_001.json","amendment_001_sha256"),("seal_amendment_002.json","amendment_002_sha256")):
            amendment=OUT/name
            if not amendment.is_file() or digest(amendment)!=seal.get(key):
                raise RuntimeError(f"sealed amendment is absent or changed: {name}")
    if seal.get("status") == "SEALED_WITH_FILTER_ANCHOR_AMENDMENT_003":
        for i in (1,2,3):
            name=f"seal_amendment_{i:03d}.json";amendment=OUT/name
            if not amendment.is_file() or digest(amendment)!=seal.get(f"amendment_{i:03d}_sha256"):
                raise RuntimeError(f"sealed amendment is absent or changed: {name}")
    if seal.get("status") == "SEALED_WITH_BENCHMARK_INDEX_AMENDMENT_004":
        for i in (1,2,3,4):
            name=f"seal_amendment_{i:03d}.json";amendment=OUT/name
            if not amendment.is_file() or digest(amendment)!=seal.get(f"amendment_{i:03d}_sha256"):
                raise RuntimeError(f"sealed amendment is absent or changed: {name}")
    for name in LOCK_NAMES:
        path = OUT / name
        if not path.is_file() or digest(path) != seal["lock_sha256"][name]:
            raise RuntimeError(f"sealed lock changed: {name}")
    checkpoints = read_json(OUT / "checkpoint_manifest.json")
    for row in checkpoints["checkpoints"]:
        path = ROOT / row["path"]
        if not path.is_file() or digest(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise RuntimeError(f"checkpoint integrity failure: {row['path']}")
    sources = read_json(OUT / "source_manifest.json")
    for row in sources["frozen_files"] + sources["evaluation_source_code"]:
        path = ROOT / row["path"]
        if not path.is_file() or digest(path) != row["sha256"]:
            raise RuntimeError(f"frozen source changed: {row['path']}")
    return {"seal": seal, "checkpoints": checkpoints, "sources": sources}
