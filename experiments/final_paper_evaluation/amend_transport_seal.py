"""One-time, documented seal amendment for acquisition transport resilience only."""
from __future__ import annotations

import shutil
from datetime import datetime, timezone

from .common import LOCK_NAMES, OUT, atomic_json, digest, read_json
from .prepare_evaluation import source_manifest


def run():
    original=OUT/"pre_evaluation_seal_original.json";current=OUT/"pre_evaluation_seal.json"
    if original.exists():raise RuntimeError("transport seal amendment already applied")
    shutil.copy2(current,original);old_hash=digest(original)
    # The analysis plan, checkpoints, scientific design, estimands, and reporting rules are unchanged.
    sources=source_manifest();atomic_json(OUT/"source_manifest.json",sources)
    design=read_json(OUT/"final_design_lock.json")
    design["source_manifest_sha256"]=digest(OUT/"source_manifest.json")
    design["seal_amendment"]={"id":"transport_timeout_001","scope":"data acquisition transport only",
      "reason":"FRED HTTPS response timed out before any downloaded return file was parsed or any policy inference began",
      "changes":["five bounded retries","300-second per-attempt timeout","1990-01-01 to 2025-12-31 FRED query bounds","payload validation"],
      "scientific_specification_changed":False,"checkpoint_selection_changed":False,"analysis_plan_changed":False,
      "post_2018_outcome_loaded_before_amendment":False,"raw_vustx_download_completed_before_amendment":True}
    atomic_json(OUT/"final_design_lock.json",design)
    amendment={"schema":"final_paper_seal_amendment/v1","id":"transport_timeout_001","created_utc":datetime.now(timezone.utc).isoformat(),
      "original_seal_path":"outputs/final_paper_evaluation/pre_evaluation_seal_original.json","original_seal_sha256":old_hash,
      "trigger":{"type":"TimeoutError","stage":"FRED acquisition","policy_inference_started":False,"post_2018_data_parsed":False},
      "scientific_design_change":False,"analysis_plan_change":False,"checkpoint_change":False,
      "new_lock_sha256":{name:digest(OUT/name) for name in LOCK_NAMES}}
    atomic_json(OUT/"seal_amendment_001.json",amendment)
    seal=read_json(original);seal["status"]="SEALED_WITH_TRANSPORT_AMENDMENT_001";seal["lock_sha256"]=amendment["new_lock_sha256"]
    seal["amendment_path"]="outputs/final_paper_evaluation/seal_amendment_001.json";seal["amendment_sha256"]=digest(OUT/"seal_amendment_001.json")
    atomic_json(current,seal)


if __name__=="__main__":run()
