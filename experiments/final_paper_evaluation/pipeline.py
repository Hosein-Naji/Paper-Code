from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.final_paper_evaluation.common import ACK, DOC, OUT, atomic_json, digest, rel, verify_seal


def _write_csv(frame,name):
    path=OUT/name;tmp=path.with_suffix(path.suffix+".tmp");frame.to_csv(tmp,index=False);os.replace(tmp,path)


def main():
    parser=argparse.ArgumentParser(description="Locked inference-only final-paper evaluation")
    parser.add_argument("--execute-evaluation",action="store_true",help="open the sealed 2019-2025 evaluation")
    parser.add_argument("--resume",action="store_true",help="reuse verified raw downloads or a verified completed result")
    parser.add_argument("--ack",default="")
    args=parser.parse_args()
    if not args.execute_evaluation or not args.resume or args.ack!=ACK:
        parser.error("the exact --execute-evaluation, --resume, and locked acknowledgement are required")
    seal=verify_seal()
    manifest_path=OUT/"artifact_manifest.json"
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status")=="COMPLETE" and all((ROOT/r["path"]).is_file() and digest(ROOT/r["path"])==r["sha256"] for r in manifest["files"]):
            print("Verified complete evaluation; nothing to recompute.");return
    state={"schema":"final_paper_pipeline_state/v1","status":"RUNNING","started_utc":datetime.now(timezone.utc).isoformat(),"stages":{}}
    atomic_json(OUT/"pipeline_state.json",state)
    try:
        # Torch must initialize before NumPy/Pandas native runtimes on this Windows installation.
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK","TRUE")
        import torch
        import pandas as pd
        from experiments.final_paper_evaluation.data_runtime import acquire_and_build
        from experiments.final_paper_evaluation.features import build_features
        from experiments.final_paper_evaluation.evaluate_runtime import run_evaluation
        from experiments.final_paper_evaluation.analysis_runtime import inference, mechanism, year_checkpoint_table
        from experiments.final_paper_evaluation.reporting import make_figures, make_tables, write_report
        data,test_manifest=acquire_and_build();state["stages"]["data_overlap"]="passed";atomic_json(OUT/"test_data_manifest.json",test_manifest)
        features=build_features(data);test_manifest["frozen_feature_overlap"]=features["overlap"];atomic_json(OUT/"test_data_manifest.json",test_manifest);state["stages"]["feature_overlap"]="passed"
        result=run_evaluation(data,features,seal["checkpoints"]);state["stages"]["policy_and_benchmarks"]="complete"
        plan=json.loads((OUT/"analysis_plan.json").read_text(encoding="utf-8"));tests,contrast=inference(result["paths"],plan)
        mech=mechanism(result,data,features,seal["checkpoints"]);year=year_checkpoint_table()
        _write_csv(result["summary"],"portfolio_summary.csv");_write_csv(result["seeds"],"seed_level_results.csv")
        _write_csv(result["checkpoints"],"checkpoint_level_results.csv")
        merged=result["seeds"].merge(result["seeds"],on=["strategy","seed"],suffixes=("_r1","_r0"));merged=merged[(merged.arm_r1=="R1")&(merged.arm_r0=="R0")]
        metric_cols=[c for c in result["seeds"] if c not in ("strategy","arm","seed","aggregation")]
        paired=contrast.copy()
        for c in metric_cols:
            if pd.api.types.is_numeric_dtype(result["seeds"][c]):
                map1=result["seeds"].query("arm=='R1'").set_index(["strategy","seed"])[c];map0=result["seeds"].query("arm=='R0'").set_index(["strategy","seed"])[c]
                paired[f"r1_minus_r0_{c}"]=[map1.loc[(x.strategy,x.seed)]-map0.loc[(x.strategy,x.seed)] for x in paired.itertuples()]
        _write_csv(paired,"paired_contrasts.csv");atomic_json(OUT/"statistical_tests.json",tests);_write_csv(result["benchmarks"],"benchmark_results.csv")
        _write_csv(year,"year_seed_checkpoint_results.csv");_write_csv(mech["regime"],"regime_allocation_diagnostics.csv");_write_csv(mech["decomposition"],"exposure_composition_decomposition.csv")
        _write_csv(mech["ablations"],"regime_input_ablations.csv");_write_csv(mech["matched"],"matched_risk_diagnostics.csv");_write_csv(mech["cross_seed"],"cross_seed_policy_ensemble.csv")
        checkpoint_verification={"schema":"final_checkpoint_verification/v1","verified":True,"count":len(seal["checkpoints"]["checkpoints"]),"checked_after_evaluation":True,
          "files":[{"path":r["path"],"sha256":digest(ROOT/r["path"]),"unchanged":digest(ROOT/r["path"])==r["sha256"]} for r in seal["checkpoints"]["checkpoints"]]}
        if not all(x["unchanged"] for x in checkpoint_verification["files"]):raise RuntimeError("checkpoint changed during evaluation")
        atomic_json(OUT/"checkpoint_verification.json",checkpoint_verification)
        make_figures(features,result,tests);make_tables(result,tests,mech,year);write_report(result,tests,mech)
        required=["test_data_manifest.json","checkpoint_verification.json","portfolio_summary.csv","seed_level_results.csv","paired_contrasts.csv","statistical_tests.json","benchmark_results.csv","year_seed_checkpoint_results.csv","regime_allocation_diagnostics.csv","exposure_composition_decomposition.csv","regime_input_ablations.csv"]
        missing=[x for x in required if not (OUT/x).is_file()]
        if missing:raise RuntimeError(f"required outputs missing: {missing}")
        audit={"schema":"final_integrity_audit/v1","status":"PASS","seal_reverified":bool(verify_seal()),"required_outputs_present":True,"missing":[],
          "date_guard":"no outcome after 2025-12-31","constraints":"all computed target weights finite, long-only, unlevered, normalized","accounting":"daily wealth recursions and once-only costs verified",
          "source_overlap":features["overlap"],"rl_training_operations":0,"checkpoint_writes":0,"device":result["device"]}
        atomic_json(OUT/"integrity_audit.json",audit);state["status"]="COMPLETE";state["completed_utc"]=datetime.now(timezone.utc).isoformat();state["stages"]["analysis_and_reporting"]="complete";atomic_json(OUT/"pipeline_state.json",state)
        files=[]
        for p in sorted([x for x in OUT.rglob("*") if x.is_file() and x.name!="artifact_manifest.json"])+[DOC]:files.append({"path":rel(p),"sha256":digest(p),"bytes":p.stat().st_size})
        atomic_json(manifest_path,{"schema":"final_paper_artifact_manifest/v1","status":"COMPLETE","created_utc":datetime.now(timezone.utc).isoformat(),"files":files})
        print(f"Final evaluation complete: {DOC}")
    except Exception as exc:
        state["status"]="FAILED_CLOSED";state["failed_utc"]=datetime.now(timezone.utc).isoformat();state["error"]={"type":type(exc).__name__,"message":str(exc),"traceback":traceback.format_exc()};atomic_json(OUT/"pipeline_state.json",state);atomic_json(OUT/"failure_report.json",state["error"])
        raise


if __name__=="__main__":main()
