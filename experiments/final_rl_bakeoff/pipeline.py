"""Resumable master pipeline. Learning/evaluation imports require explicit acknowledgement."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

OUT=ROOT/"outputs"/"final_rl_bakeoff"
CONFIGS=("Q0_CORRECTED_CURRENT","Q1_LOG","Q2_LOG_CALIBRATED","Q3_LOG_FEATURES","Q4_TAIL_FEATURES")


def digest(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda:handle.read(1 << 20),b""):h.update(block)
    return h.hexdigest()


def validate_registry() -> dict:
    """Validate the frozen launch contract without importing NumPy before Torch."""
    registry=json.loads((OUT/"config_registry.json").read_text(encoding="utf-8"))
    if registry["status"]!="FROZEN_PRE_EXECUTION" or registry["completed_rl_jobs"]!=0:
        raise ValueError("final bake-off registry is not frozen pre-execution")
    if Path(registry["canonical_project_root"]).resolve()!=ROOT.resolve():
        raise ValueError("canonical project root mismatch")
    if registry["hard_max_date"]!="2018-12-31":raise ValueError("hard date lock drift")
    for name,expected in registry["source_hashes"].items():
        path=ROOT/Path(name)
        if not path.is_file() or digest(path)!=expected:raise ValueError(f"source hash mismatch: {name}")
    for name,expected in registry["artifact_hashes"].items():
        path=OUT/name
        if not path.is_file() or digest(path)!=expected:raise ValueError(f"artifact hash mismatch: {name}")
    return registry


def parser():
    p=argparse.ArgumentParser(description="Run the frozen final controlled RL bake-off")
    p.add_argument("--phase",choices=("all","r0","select","r1","final"),default="all")
    p.add_argument("--execute-rl",action="store_true",help="required before any learned-policy training or evaluation")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--workers",type=int,choices=(1,2),default=1)
    return p


def _worker(task):
    config_id,treatment,seed,teacher,resume=task
    # Windows: Torch must initialize before NumPy/Pandas load their native DLLs.
    from experiments.final_rl_bakeoff import rl_runtime
    from experiments.final_rl_bakeoff import core
    try:
        return rl_runtime.run_job(core.build_panel(),config_id,treatment,seed,Path(teacher),resume)
    except Exception as exc:
        root=OUT/("runs_r0" if treatment=="R0" else "runs_r1")
        core.atomic_json(root/f"{config_id}__seed{seed}"/"run_status.json",{"status":"failed","error":repr(exc),"config_id":config_id,"treatment":treatment,"seed":seed})
        raise


def run_tasks(tasks,teacher,resume,workers):
    payload=[(q,t,s,str(teacher),resume) for q,t,s in tasks]
    if workers==1:
        # Keep the same native-library order in the single-process path.
        from experiments.final_rl_bakeoff import rl_runtime
        from experiments.final_rl_bakeoff import core
        panel=core.build_panel()
        for q,t,s,_,r in payload:
            try:
                name,status=rl_runtime.run_job(panel,q,t,s,teacher,r);print(f"{name}: {status}",flush=True)
            except Exception as exc:
                root=OUT/("runs_r0" if t=="R0" else "runs_r1")
                core.atomic_json(root/f"{q}__seed{s}"/"run_status.json",{"status":"failed","error":repr(exc),"config_id":q,"treatment":t,"seed":s})
                raise
    else:
        ctx=multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=ctx) as pool:
            for name,status in pool.map(_worker,payload):print(f"{name}: {status}",flush=True)


def main():
    args=parser().parse_args();registry=validate_registry()
    needs_ack=args.phase in ("all","r0","r1","final")
    if needs_ack and not args.execute_rl:
        raise SystemExit("No RL training or learned-policy evaluation launched. Supply --execute-rl only when authorized.")
    if args.phase=="select":
        from experiments.final_rl_bakeoff.selection import select_finalists
        select_finalists();return
    # This must precede importing core, which imports NumPy and Pandas.
    from experiments.final_rl_bakeoff import rl_runtime
    from experiments.final_rl_bakeoff import core
    panel=core.build_panel();teacher=rl_runtime.prepare_teacher(panel,registry,args.resume)
    if args.phase in ("all","r0"):
        tasks=[(q,"R0",s) for q in CONFIGS for s in registry["seeds"]]
        run_tasks(tasks,teacher,args.resume,args.workers)
        from experiments.final_rl_bakeoff.selection import select_finalists
        select_finalists()
        if args.phase=="r0":return
    lock_path=OUT/"finalists_lock.json"
    if args.phase in ("all","r1"):
        if not lock_path.is_file():raise RuntimeError("R1 is blocked until the R0-only finalists lock exists")
        lock=json.loads(lock_path.read_text(encoding="utf-8"))
        if (lock.get("status")!="LOCKED_FROM_R0_ONLY" or lock.get("config_registry_sha256")!=digest(OUT/"config_registry.json")
                or lock.get("selection_rule_sha256")!=digest(OUT/"selection_rule.json")
                or lock.get("r0_selection_summary_sha256")!=digest(OUT/"r0_selection_summary.csv")):
            raise ValueError("invalid or stale R0-only finalists lock")
        tasks=[(q,"R1",s) for q in lock["selected_ids"] for s in registry["seeds"]]
        run_tasks(tasks,teacher,args.resume,args.workers)
        if args.phase=="r1":
            from experiments.final_rl_bakeoff.final_analysis import run_final_analysis
            run_final_analysis(core.build_panel());return
    if args.phase in ("all","final"):
        from experiments.final_rl_bakeoff.final_analysis import run_final_analysis
        run_final_analysis(core.build_panel())


if __name__=="__main__":main()
