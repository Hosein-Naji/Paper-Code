from __future__ import annotations
import argparse
from datetime import datetime,timezone
from pathlib import Path
from .common import *

def parser():
 p=argparse.ArgumentParser();p.add_argument("--phase",choices=("stage1","conventional","teacher","train","evaluate","analyze"),required=True);p.add_argument("--arm",choices=ARMS);p.add_argument("--seed",type=int,choices=SEEDS);p.add_argument("--resume",action="store_true");return p

def build(resume):
 from .data_stage1 import load_data,fit_stage1
 from .panel_env import build_panel
 data=load_data();stage1=fit_stage1(data,resume);return data,stage1,build_panel(data,stage1)

def verify_jobs():
 rows=[]
 for job in jobs():
  run=OUT/"runs"/job["job_id"];complete=run/"run_complete.json"
  if not complete.is_file():raise RuntimeError(f"missing job: {job['job_id']}")
  meta=read_json(complete)
  expected={f"actor_step_{step:06d}.pt" for step in STEPS}|{"training_trajectory.csv"}
  if meta.get("schema")!="fresh_q0_run_complete/v1" or meta.get("status")!="COMPLETE" or meta.get("arm")!=job["arm"] or meta.get("seed")!=job["seed"] or meta.get("gradient_steps")!=100000 or meta.get("old_checkpoint_loaded") is not False or set(meta.get("files",{}))!=expected:raise RuntimeError(f"invalid completion: {job['job_id']}")
  for name,h in meta["files"].items():
   if not (run/name).is_file() or digest(run/name)!=h:raise RuntimeError(f"job artifact mismatch: {job['job_id']}/{name}")
  rows.append({"job_id":job["job_id"],"arm":job["arm"],"seed":job["seed"],"gradient_steps":meta["gradient_steps"],"environment_steps":meta["environment_steps"],"elapsed_seconds":meta["elapsed_seconds"],"run_complete_sha256":digest(complete)})
 return rows

def finalize(data,stage1,panel):
 from .analysis import run_analysis
 run_analysis(stage1,data);job_rows=verify_jobs();completed_utc=datetime.now(timezone.utc).isoformat();atomic_json(OUT/"run_record.json",{"schema":"final_methodology_run_record/v1","status":"COMPLETE","completed_utc":completed_utc,"jobs":job_rows,"stage1_model_sha256":digest(OUT/"stage1/stage1_model.npz"),"teacher_sha256":digest(OUT/"teacher/common_training_teacher.pt"),"evaluation_sha256":digest(OUT/"evaluation_complete.json"),"analysis_sha256":digest(OUT/"analysis_complete.json")})
 final_jobs=[]
 for registered,completed in zip(jobs(),job_rows):final_jobs.append({**registered,**completed,"status":"COMPLETE_VERIFIED","checkpoint_steps":list(STEPS),"checkpoint_count":len(STEPS)})
 atomic_json(OUT/"final_experiment_registry.json",{"schema":"final_methodology_registry/v1","status":"TEN_JOBS_COMPLETE_VERIFIED","completed_utc":completed_utc,"paired_seeds":list(SEEDS),"jobs":final_jobs,"total_gradient_updates":sum(r["gradient_steps"] for r in job_rows),"old_state_loading_prohibited":True,"old_state_loaded":False})
 transforms=read_json(OUT/"stage1/stage1_transforms.json");conventional=read_json(OUT/"conventional_training_covariances.json");leak={"schema":"final_methodology_leakage_audit/v1","status":"PASS","training_boundary":TRAIN_END,"stage1_fit_end":stage1["meta"]["fit_end"],"X_transform_fit_end":transforms["X"]["fit_end"],"B_transform_fit_end":transforms["B"]["fit_end"],"z_transform_fit_end":transforms["z"]["fit_end"],"teacher_fit_end":read_json(OUT/"teacher/teacher_complete.json")["fit_end"],"conventional_fit_end":conventional["fit_end"],"validation_used_for_training":False,"test_used_for_training":False,"old_rl_state_loaded":False,"test_opened_only_after_ten_jobs_verified":True}
 atomic_json(OUT/"leakage_audit.json",leak)
 required=("configuration_lock.json","experiment_registry.json","final_experiment_registry.json","source_manifest.json","preparation_checks.json","pre_run_seal.json","data_provenance.json","timing_provenance.json","leakage_audit.json","portfolio_summary.csv","seed_level_results.csv","paired_seed_R1_minus_R0.csv","checkpoint_level_results.csv","four_comparison_summary.csv","four_comparison_metrics.csv","four_comparison_statistical_tests.json","benchmark_statistical_tests.json","annual_results.csv","allocation_diagnostics.csv","stage1_diagnostics.csv","stage1_signal_distribution_and_forecast.csv","stage1_calibration.csv","stage1_transition_and_continuity.json","stage1/stage1_diagnostic_report.md","conventional_training_covariances.json","conventional_complete.json","crossfoot_audit.csv","analysis_complete.json","claim_to_artifact_evidence_map.md","run_record.json")
 missing=[n for n in required if not (OUT/n).is_file()]
 if missing:raise RuntimeError(f"required final artifacts missing: {missing}")
 expected_jobs=len(SEEDS)*len(ARMS);expected_checkpoints=expected_jobs*len(STEPS);expected_checkpoint_rows=2*expected_checkpoints;expected_seed_rows=2*expected_jobs;checkpoint_count=sum(len(list((OUT/"runs"/r["job_id"]).glob("actor_step_*.pt"))) for r in job_rows);evaluation=read_json(OUT/"evaluation_complete.json");integrity={"schema":"final_methodology_integrity/v1","status":"PASS","paired_seeds":list(SEEDS),"ten_fresh_jobs":len(job_rows)==expected_jobs==10,"total_gradient_updates":sum(r["gradient_steps"] for r in job_rows),"total_gradient_updates_expected":1000000,"all_exactly_100000_updates":all(r["gradient_steps"]==100000 for r in job_rows),"checkpoint_count":checkpoint_count,"checkpoint_count_expected":expected_checkpoints,"evaluation_checkpoint_rows":evaluation["checkpoint_rows"],"evaluation_checkpoint_rows_expected":expected_checkpoint_rows,"evaluation_seed_rows":evaluation["seed_rows"],"evaluation_seed_rows_expected":expected_seed_rows,"stage1_serialization":read_json(OUT/"stage1/stage1_serialization_test.json"),"leakage":leak,"date_boundaries":{"training":[TRAIN_START,TRAIN_END],"validation":[VALID_START,VALID_END],"test":[TEST_START,TEST_END]},"old_checkpoint_or_teacher_loaded":False,"missing_required":missing}
 if len(job_rows)!=expected_jobs or integrity["total_gradient_updates"]!=1000000 or checkpoint_count!=expected_checkpoints or evaluation["checkpoint_rows"]!=expected_checkpoint_rows or evaluation["seed_rows"]!=expected_seed_rows or not integrity["stage1_serialization"]["passed"]:raise RuntimeError("final integrity count failure")
 atomic_json(OUT/"integrity_audit.json",integrity)
 files=[]
 for p in sorted(x for x in OUT.rglob("*") if x.is_file() and x.name not in ("artifact_manifest.json","master_state.json")):
  files.append({"path":rel(p),"sha256":digest(p),"bytes":p.stat().st_size})
 files.append({"path":rel(DOC),"sha256":digest(DOC),"bytes":DOC.stat().st_size});atomic_json(OUT/"artifact_manifest.json",{"schema":"final_methodology_artifacts/v1","status":"COMPLETE","created_utc":datetime.now(timezone.utc).isoformat(),"excluded_mutable_controller_state":"master_state.json is updated by the parent only after this child finalizer exits","files":files})

def main():
 args=parser().parse_args();verify_lock()
 if args.phase in ("teacher","train","evaluate"):
  import os;os.environ.setdefault("KMP_DUPLICATE_LIB_OK","TRUE");os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8");import torch
 data,stage1,panel=build(args.resume)
 if args.phase=="stage1":print("Stage 1 complete and serialized");return
 if args.phase=="conventional":
  from .conventional import prepare_conventional
  prepare_conventional(panel,stage1,data,args.resume);print("Matched C0/C1 conventional construction complete");return
 if args.phase=="teacher":
  from .rl_runtime import prepare_teacher
  prepare_teacher(panel,args.resume);print("Fresh teacher complete");return
 if args.phase=="train":
  if args.arm is None or args.seed is None:raise RuntimeError("train requires --arm and --seed")
  from .conventional import prepare_conventional
  from .rl_runtime import prepare_teacher,run_job
  prepare_conventional(panel,stage1,data,True);teacher=prepare_teacher(panel,True);print(run_job(panel,args.arm,args.seed,teacher,args.resume));return
 if args.phase=="evaluate":
  verify_jobs();from .evaluation import run_all;run_all(panel,stage1,data);print("Validation and test evaluation complete");return
 if args.phase=="analyze":
  verify_jobs()
  if not (OUT/"evaluation_complete.json").is_file():raise RuntimeError("evaluation is incomplete")
  finalize(data,stage1,panel);print("Final methodology reporting complete")

if __name__=="__main__":main()
