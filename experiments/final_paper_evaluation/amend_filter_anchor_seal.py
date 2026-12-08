"""Resolve a frozen Stage-1 serialization/path inconsistency without refitting."""
from __future__ import annotations

import shutil
from datetime import datetime, timezone

from .common import LOCK_NAMES, OUT, atomic_json, digest, read_json
from .prepare_evaluation import source_manifest


def run():
    prior=OUT/"pre_evaluation_seal.json";snapshot=OUT/"pre_evaluation_seal_after_vustx_amendment.json";target=OUT/"seal_amendment_003.json"
    if target.exists():raise RuntimeError("filter-anchor amendment already applied")
    shutil.copy2(prior,snapshot);sources=source_manifest();atomic_json(OUT/"source_manifest.json",sources)
    design=read_json(OUT/"final_design_lock.json");design["source_manifest_sha256"]=digest(OUT/"source_manifest.json")
    design["stage1_serialization_discrepancy"]={"id":"filter_anchor_003",
      "evidence":{"raw_F_RVM_max_abs_error":1.7763568394002505e-15,"base_B_max_abs_error":2.220446049250313e-16,
        "serialized_parameter_from_origin_z_max_abs_error":.361234217759751,"stored_signal_integrity":"verified source artifact"},
      "cause_classification":"serialized HMM bundle does not regenerate its accompanying stored causal belief path from the original initial distribution; exact internal cause unavailable from artifacts",
      "resolution":"use stored integrity-verified causal beliefs and z through 2018; anchor at final 2018 belief; continue causally with frozen transition and Student-t emission parameters from first new completed week",
      "refit":False,"recalibration":False,"smoothing":False,"historical_signal_changed":False,"analysis_plan_changed":False,"policy_inference_started_before_amendment":False}
    atomic_json(OUT/"final_design_lock.json",design)
    amendment={"schema":"final_paper_seal_amendment/v1","id":"filter_anchor_003","created_utc":datetime.now(timezone.utc).isoformat(),
      "prior_seal_path":"outputs/final_paper_evaluation/pre_evaluation_seal_after_vustx_amendment.json","prior_seal_sha256":digest(snapshot),
      "trigger":{"stage":"frozen Stage-1 feature/signal overlap","policy_inference_started":False,"B_max_abs_error":2.220446049250313e-16,"z_regeneration_max_abs_error":.361234217759751},
      "resolution":"artifact-truth historical signal plus frozen recursive continuation from final belief anchor","scientific_model_change":False,"analysis_plan_change":False,"checkpoint_change":False,
      "new_lock_sha256":{name:digest(OUT/name) for name in LOCK_NAMES}}
    atomic_json(target,amendment)
    seal=read_json(snapshot);seal["status"]="SEALED_WITH_FILTER_ANCHOR_AMENDMENT_003";seal["lock_sha256"]=amendment["new_lock_sha256"]
    for i in (1,2,3):seal[f"amendment_{i:03d}_sha256"]=digest(OUT/f"seal_amendment_{i:03d}.json")
    seal["amendment_path"]="outputs/final_paper_evaluation/seal_amendment_003.json";atomic_json(prior,seal)


if __name__=="__main__":run()
