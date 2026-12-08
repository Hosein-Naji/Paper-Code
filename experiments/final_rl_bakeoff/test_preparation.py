"""Strict non-learning tests. This module never imports Torch or evaluates a policy."""
from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from experiments.final_rl_bakeoff.core import (BakeoffEnv, CONFIGS, OUT, action_to_effective,
    bellman_target_numpy, build_panel, named_stream_seeds, reward_components, validate_registry)


def main():
    began=time.perf_counter();checks=[]
    def check(name,condition,detail=""):
        ok=bool(condition);checks.append({"name":name,"pass":ok,"detail":"" if ok else str(detail)})
        if not ok:raise AssertionError(f"{name}: {detail}")
    torch_before="torch" in sys.modules
    registry=validate_registry();panel=build_panel();schema=json.loads((OUT/"feature_schema.json").read_text(encoding="utf-8"))
    check("registry_frozen",registry["status"]=="FROZEN_PRE_EXECUTION" and registry["completed_rl_jobs"]==0)
    check("job_budget",registry["planned_jobs"]=={"R0_screen":15,"R1_maximum":6,"maximum_total":21})
    check("hard_date_guard",panel["dates"].max()<=pd.Timestamp("2018-12-31") and panel["executions"].max()<=pd.Timestamp("2018-12-31"))
    check("feature_training_fit",schema["base_transform"]["fit_end"]==schema["compact_transform"]["fit_end"]==schema["z_transform"]["fit_end"]=="2013-12-31")
    signal=pd.read_csv(OUT/"stage1_signal_weekly.csv",parse_dates=["signal_date","execution_date"])
    check("causal_signal_timing",(signal.signal_date<signal.execution_date).all())

    # Hand-calculated reward formulas and single cost convention.
    net=np.array([.01,-.02]);gross=np.array([.011,-.02]);rf=np.array([.001,.001]);base={"risk_lambda":5.,"tail_threshold":.01,"tail_lambda":2.,"scale":1.}
    q=reward_components(net,gross,rf,.001,base|{"kind":"current"})
    hand=float(np.log1p(net).sum()-2.5*np.square(net).sum())
    check("current_reward_formula",np.isclose(q["reward"],hand,rtol=0,atol=1e-15))
    l=reward_components(net,gross,rf,.001,base|{"kind":"log","scale":10.})
    check("log_reward_formula",np.isclose(l["reward"],10*np.log1p(net).sum(),rtol=0,atol=1e-15))
    h=max(0,-(net[0]-rf[0])-.01)+max(0,-(net[1]-rf[1])-.01)
    t=reward_components(net,gross,rf,.001,base|{"kind":"tail","scale":10.})
    check("tail_reward_formula",np.isclose(t["reward"],10*(np.log1p(net).sum()-2*h),rtol=0,atol=1e-15))

    env=BakeoffEnv(panel,CONFIGS[0],"R0",11,"training",52);obs=env.reset(start=0)
    same=np.r_[env.composition,env.exposure];_,_,_,_,info=env.step(same)
    check("no_reset_formation_cost",np.isclose(info["turnover"],0,atol=1e-14) and np.isclose(info["cost"],0,atol=1e-17))
    new=np.r_[np.full(13,1/13),.5];_,_,_,_,info=env.step(new)
    check("transaction_cost_once",np.isclose((info["gross_returns"]-info["net_returns"]).sum(),info["cost"]) and
          np.count_nonzero(np.abs(info["gross_returns"]-info["net_returns"])>0)==1)

    e0=BakeoffEnv(panel,CONFIGS[0],"R0",23,"training",52);e1=BakeoffEnv(panel,CONFIGS[0],"R1",23,"training",52)
    o0,o1=e0.reset(),e1.reset();zidx=17+panel["F"].shape[1]
    check("paired_episode_dates_holdings",e0.offset==e1.offset and np.array_equal(e0.composition,e1.composition) and e0.exposure==e1.exposure)
    check("r0_r1_only_z_differs",np.array_equal(np.delete(o0,zidx),np.delete(o1,zidx)) and o0[zidx]==0 and o1[zidx]==panel["z"][e1.ids[e1.offset],0])
    check("random_start_feasible",0<=e0.exposure<=1 and np.isclose(e0.composition.sum(),1) and np.all(e0.composition>=0))
    # Paired stream seeds do not depend on treatment/configuration.
    check("named_rng_streams",named_stream_seeds(11)==named_stream_seeds(11) and len(set(named_stream_seeds(11).values()))==5)

    trunc=BakeoffEnv(panel,CONFIGS[0],"R0",47,"training",52);trunc.reset(start=0)
    terminated=truncated=False;next_obs=None
    for _ in range(52):next_obs,_,terminated,truncated,_=trunc.step(np.r_[np.full(13,1/13),.5])
    check("time_limit_is_truncation",truncated and not terminated)
    check("truncation_next_observation_valid",next_obs is not None and np.isfinite(next_obs).all() and np.count_nonzero(next_obs)>0)
    y=bellman_target_numpy(np.array([1.,1.]),np.array([0.,1.]),np.array([3.,3.]),1.)
    check("bellman_bootstraps_truncation",np.array_equal(y,np.array([4.,1.])))

    observations=[]
    for q in CONFIGS:
        x=BakeoffEnv(panel,q,"R0",11,"training",52);observations.append(x.reset(start=0))
    check("equal_observation_shapes",all(o.shape==(panel["obs_dim"],) for o in observations))
    fstart,fend=schema["blocks"]["compact"]
    first_training_row=panel["train_ids"][0]
    check("optional_slots_zero_or_active",all(np.count_nonzero(observations[i][fstart:fend])==0 for i in range(3)) and
          all(np.array_equal(observations[i][fstart:fend],panel["F"][first_training_row]) for i in range(3,5)))
    # Closed-form parameter counts depend only on common dimensions.
    d=panel["obs_dim"];actor_count=d*128+128+128*128+128+2*(128*13+13);critic_count=(d+14)*128+128+128*128+128+128+1
    check("equal_parameter_counts",schema["parameter_counts"]["actor"]==actor_count and
          schema["parameter_counts"]["critic_each"]==critic_count and registry["observation"]["dimension"]==d)
    bound=-math.lgamma(13);entropy=json.loads((OUT/"entropy_audit.json").read_text(encoding="utf-8"))
    check("entropy_bound",np.isclose(bound,entropy["maximum_differential_entropy"]) and np.isclose(bound,-19.987214495661885))
    check("entropy_targets_feasible",-20<=bound and -24<=bound)

    sac_source=(ROOT/"experiments/final_rl_bakeoff/sac_runtime.py").read_text(encoding="utf-8")
    check("runtime_terminal_mask_ignores_truncation","(1 - terminated) * soft_next" in sac_source and "self.truncated" in sac_source)
    selection_source=(ROOT/"experiments/final_rl_bakeoff/selection.py").read_text(encoding="utf-8")
    check("selection_reads_only_r0","runs_r0" in selection_source and "runs_r1" not in selection_source and "treatment")
    pipeline_source=(ROOT/"experiments/final_rl_bakeoff/pipeline.py").read_text(encoding="utf-8")
    tree=ast.parse(pipeline_source);top_imports={a.name for n in tree.body if isinstance(n,ast.Import) for a in n.names}|{n.module for n in tree.body if isinstance(n,ast.ImportFrom)}
    check("launcher_no_top_level_torch","torch" not in top_imports)
    check("launcher_no_top_level_numeric_runtime",not ({"numpy","pandas","experiments.final_rl_bakeoff.core"}&top_imports),top_imports)
    runtime_source=(ROOT/"experiments/final_rl_bakeoff/rl_runtime.py").read_text(encoding="utf-8")
    check("torch_imports_before_numpy_pandas",runtime_source.index("import torch")<runtime_source.index("import numpy as np")<runtime_source.index("import pandas as pd"))
    worker_source=ast.get_source_segment(pipeline_source,next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name=="_worker"))
    check("worker_imports_runtime_before_core",worker_source.index("import rl_runtime")<worker_source.index("import core"))
    check("r1_requires_lock","finalists_lock.json" in pipeline_source and "R1 is blocked" in pipeline_source)
    check("resume_skips_verified","skipped_verified_complete" in runtime_source)
    help_run=subprocess.run([sys.executable,str(ROOT/"experiments/final_rl_bakeoff/pipeline.py"),"--help"],cwd=ROOT,text=True,capture_output=True,timeout=30)
    check("commands_parse_without_execution",help_run.returncode==0 and "--execute-rl" in help_run.stdout,help_run.stderr)
    check("no_rl_import_or_evaluation",not torch_before and "torch" not in sys.modules)
    check("no_real_run_directories",not (OUT/"runs_r0").exists() and not (OUT/"runs_r1").exists())
    result={"status":"pass","passed":len(checks),"total":len(checks),"checks":checks,"runtime_seconds":time.perf_counter()-began,
            "rl_training_executed":False,"learned_policy_evaluated":False,"synthetic_rl_outputs_created":False}
    (OUT/"test_results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"status":"pass","passed":len(checks),"total":len(checks)},indent=2))


if __name__=="__main__":main()
