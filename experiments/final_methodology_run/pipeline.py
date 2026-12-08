"""Resumable master: fresh Stage 1, teacher, ten Q0 jobs, evaluation, analysis."""
from __future__ import annotations
import argparse,json,subprocess,sys,traceback
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.final_methodology_run.common import *

def parser():
 p=argparse.ArgumentParser(description="Run the definitive frozen methodology from scratch");p.add_argument("--execute-full-run",action="store_true");p.add_argument("--resume",action="store_true");p.add_argument("--workers",type=int,choices=(1,),default=1);p.add_argument("--ack",default="");return p
def call(args):
 cmd=[sys.executable,"-m","experiments.final_methodology_run.runtime",*args];print("Running:"," ".join(cmd),flush=True);subprocess.run(cmd,cwd=ROOT,check=True)
def main():
 a=parser().parse_args();verify_lock()
 if not a.execute_full_run or not a.resume or a.ack!=ACK:raise SystemExit("Exact full-run acknowledgement and --resume are required")
 state={"schema":"final_methodology_master/v1","status":"RUNNING","started_utc":datetime.now(timezone.utc).isoformat(),"workers":1,"completed_phases":[]};atomic_json(OUT/"master_state.json",state)
 try:
  call(["--phase","stage1","--resume"]);state["completed_phases"].append("stage1");atomic_json(OUT/"master_state.json",state)
  call(["--phase","conventional","--resume"]);state["completed_phases"].append("conventional_C0_C1");atomic_json(OUT/"master_state.json",state)
  call(["--phase","teacher","--resume"]);state["completed_phases"].append("teacher");atomic_json(OUT/"master_state.json",state)
  for job in jobs():
   call(["--phase","train","--arm",job["arm"],"--seed",str(job["seed"]),"--resume"]);state["completed_phases"].append(job["job_id"]);atomic_json(OUT/"master_state.json",state)
  call(["--phase","evaluate","--resume"]);state["completed_phases"].append("evaluation");atomic_json(OUT/"master_state.json",state)
  call(["--phase","analyze","--resume"]);state["completed_phases"].append("analysis");state["status"]="COMPLETE";state["completed_utc"]=datetime.now(timezone.utc).isoformat();atomic_json(OUT/"master_state.json",state);print(f"Complete: {DOC}")
 except Exception as e:
  state["status"]="FAILED_RESUMABLE";state["failed_utc"]=datetime.now(timezone.utc).isoformat();state["error"]={"type":type(e).__name__,"message":str(e),"traceback":traceback.format_exc()};atomic_json(OUT/"master_state.json",state);raise

if __name__=="__main__":main()
