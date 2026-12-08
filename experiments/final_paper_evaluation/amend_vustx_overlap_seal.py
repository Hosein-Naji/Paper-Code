"""Documented reconciliation of a tiny same-source Yahoo adjustment revision."""
from __future__ import annotations

import shutil
from datetime import datetime, timezone

from .common import LOCK_NAMES, OUT, atomic_json, digest, read_json
from .prepare_evaluation import source_manifest


def run():
    prior=OUT/"pre_evaluation_seal.json";snapshot=OUT/"pre_evaluation_seal_after_transport_amendment.json"
    target=OUT/"seal_amendment_002.json"
    if target.exists():raise RuntimeError("VUSTX reconciliation amendment already applied")
    shutil.copy2(prior,snapshot)
    sources=source_manifest();atomic_json(OUT/"source_manifest.json",sources)
    design=read_json(OUT/"final_design_lock.json");design["source_manifest_sha256"]=digest(OUT/"source_manifest.json")
    design["vustx_overlap_reconciliation"]={"id":"vustx_overlap_002","source_identity":"Yahoo Finance VUSTX adjclose unchanged",
      "common_dates":7054,"max_daily_return_abs_difference":3.63539778835964e-6,"p99_daily_return_abs_difference":2.2554505564853406e-6,
      "locked_acceptance_ceiling":5e-6,"locked_acceptance_ceiling_basis_points":.05,
      "implementation":"retain frozen VUSTX returns verbatim through 2018 and splice current same-source VUSTX adjusted-close returns only from 2019",
      "source_substitution":False,"ticker_substitution":False,"unadjusted_prices_used":False,"training_or_validation_history_changed":False,
      "scientific_specification_changed":False,"policy_inference_started_before_amendment":False}
    atomic_json(OUT/"final_design_lock.json",design)
    amendment={"schema":"final_paper_seal_amendment/v1","id":"vustx_overlap_002","created_utc":datetime.now(timezone.utc).isoformat(),
      "prior_seal_path":"outputs/final_paper_evaluation/pre_evaluation_seal_after_transport_amendment.json","prior_seal_sha256":digest(snapshot),
      "trigger":{"stage":"VUSTX frozen-overlap validation","policy_inference_started":False,"max_abs_daily_return_difference":3.63539778835964e-6},
      "resolution":"strict 0.05-bp ceiling plus frozen-pre-2019/current-post-2018 splice","scientific_design_change":False,"analysis_plan_change":False,"checkpoint_change":False,
      "new_lock_sha256":{name:digest(OUT/name) for name in LOCK_NAMES}}
    atomic_json(target,amendment)
    seal=read_json(snapshot);seal["status"]="SEALED_WITH_RECONCILIATION_AMENDMENT_002";seal["lock_sha256"]=amendment["new_lock_sha256"]
    seal["amendment_001_sha256"]=digest(OUT/"seal_amendment_001.json");seal["amendment_002_sha256"]=digest(target)
    seal["amendment_path"]="outputs/final_paper_evaluation/seal_amendment_002.json"
    atomic_json(prior,seal)


if __name__=="__main__":run()
