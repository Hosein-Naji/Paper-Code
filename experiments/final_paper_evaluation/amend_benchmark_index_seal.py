"""Document a dimensional-index correction in the predeclared C1 benchmark."""
from __future__ import annotations
import shutil
from datetime import datetime, timezone
from .common import LOCK_NAMES, OUT, atomic_json, digest, read_json
from .prepare_evaluation import source_manifest

def run():
    prior=OUT/"pre_evaluation_seal.json";snapshot=OUT/"pre_evaluation_seal_after_filter_anchor_amendment.json";target=OUT/"seal_amendment_004.json"
    if target.exists():raise RuntimeError("benchmark-index amendment already applied")
    shutil.copy2(prior,snapshot);atomic_json(OUT/"source_manifest.json",source_manifest())
    design=read_json(OUT/"final_design_lock.json");design["source_manifest_sha256"]=digest(OUT/"source_manifest.json")
    design["benchmark_index_correction"]={"id":"benchmark_index_004","error":"weekly-return boolean mask length 1827 was applied to signal index length 1800",
      "correction":"intersect the weekly-return dates with signal dates independently bounded at 2013-12-31",
      "benchmark_definition_changed":False,"training_data_changed":False,"analysis_plan_changed":False,"checkpoint_change":False,
      "policy_paths_written_before_correction":True,"benchmark_results_or_statistical_tests_finalized_before_correction":False}
    atomic_json(OUT/"final_design_lock.json",design)
    amendment={"schema":"final_paper_seal_amendment/v1","id":"benchmark_index_004","created_utc":datetime.now(timezone.utc).isoformat(),
      "prior_seal_path":"outputs/final_paper_evaluation/pre_evaluation_seal_after_filter_anchor_amendment.json","prior_seal_sha256":digest(snapshot),
      "scope":"dimensional date-index correction only","scientific_design_change":False,"analysis_plan_change":False,"checkpoint_change":False,
      "policy_evaluation_had_started":True,"final_results_had_been_generated":False,"new_lock_sha256":{name:digest(OUT/name) for name in LOCK_NAMES}}
    atomic_json(target,amendment)
    seal=read_json(snapshot);seal["status"]="SEALED_WITH_BENCHMARK_INDEX_AMENDMENT_004";seal["lock_sha256"]=amendment["new_lock_sha256"]
    for i in (1,2,3,4):seal[f"amendment_{i:03d}_sha256"]=digest(OUT/f"seal_amendment_{i:03d}.json")
    seal["amendment_path"]="outputs/final_paper_evaluation/seal_amendment_004.json";atomic_json(prior,seal)

if __name__=="__main__":run()
