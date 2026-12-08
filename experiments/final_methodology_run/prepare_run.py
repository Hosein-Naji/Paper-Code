from __future__ import annotations
import json,platform,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
from .common import *

def row(p):return {"path":rel(p),"sha256":digest(p),"bytes":p.stat().st_size}

def run():
 if (OUT/"pre_run_seal.json").exists():raise RuntimeError("definitive run is already sealed")
 compile_check=subprocess.run([sys.executable,"-m","compileall","-q",str(ROOT/"experiments/final_methodology_run")],cwd=ROOT,capture_output=True,text=True,check=False)
 unit_check=subprocess.run([sys.executable,"-m","experiments.final_methodology_run.test_nonlearning"],cwd=ROOT,capture_output=True,text=True,check=False)
 torch_check=subprocess.run([sys.executable,"-c","import json,torch; print(json.dumps({'version':torch.__version__,'cuda_available':torch.cuda.is_available(),'device':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU','vram_bytes':torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0}))"],cwd=ROOT,capture_output=True,text=True,check=False)
 gpu_check=subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,memory.free,driver_version","--format=csv,noheader"],cwd=ROOT,capture_output=True,text=True,check=False)
 if compile_check.returncode or unit_check.returncode or torch_check.returncode:raise RuntimeError(f"preparation check failed:\n{compile_check.stderr}\n{unit_check.stdout}\n{unit_check.stderr}\n{torch_check.stderr}")
 OUT.mkdir(parents=True,exist_ok=True)
 sources=[ROOT/"experiments/final_rl_bakeoff/sac_runtime.py",ROOT/"src/regime_engines.py",
  ROOT/"artifacts/four_cell_v2/data/industry_vw_simple_returns.parquet",ROOT/"artifacts/four_cell_v2/data/factors_daily.parquet",
  ROOT/"artifacts/four_cell_v2/data/data_manifest_v1.json",ROOT/"artifacts/regime_allocator_bakeoff/vustx_daily.parquet",
  ROOT/"artifacts/regime_allocator_bakeoff/vustx_manifest.json",ROOT/"data/raw/french/12_Industry_Portfolios_daily_CSV.zip",
  ROOT/"data/raw/french/F-F_Research_Data_Factors_daily_CSV.zip",ROOT/"outputs/final_paper_evaluation/raw/VUSTX_yahoo_chart.json",
  ROOT/"outputs/final_paper_evaluation/raw/VIXCLS_FRED.csv",ROOT/"outputs/final_paper_evaluation/raw/BAA10Y_FRED.csv",ROOT/"outputs/final_paper_evaluation/raw/T10Y2Y_FRED.csv",
  ROOT/"data/raw/fred/four_cell_v2/VIXCLS.csv",ROOT/"data/raw/fred/four_cell_v2/BAA10Y.csv",ROOT/"data/raw/fred/four_cell_v2/T10Y2Y.csv"]
 code=sorted((ROOT/"experiments/final_methodology_run").glob("*.py"));all_files=sources+code
 if any(not p.is_file() for p in all_files):raise RuntimeError("required source file missing")
 atomic_json(OUT/"source_manifest.json",{"schema":"final_methodology_sources/v1","files":[row(p) for p in all_files],
  "raw_reuse":"Raw Yahoo/FRED downloads from the checkpoint-evaluation namespace are referenced and hashed as source data only; no earlier estimates, policies, signals, teachers, or fitted states are used."})
 lock={"schema":"final_methodology_configuration/v1","status":"FROZEN_PRE_RUN","periods":{"training":[TRAIN_START,TRAIN_END],"validation":[VALID_START,VALID_END],"test":[TEST_START,TEST_END]},
  "universe":{"risky":list(SLEEVES),"cash":"French daily RF","long_only":True,"unlevered":True},
  "timing":{"decision":"completed weekly information","execution":"first subsequent trading date","cost_rate":.001,"turnover":"L1 risky target minus drifted pre-trade risky holdings","validation_test_initial":"100% cash; genuine first allocation cost"},
  "stage1":{"id":"S1_F_RVM_U1_h1","model":"two-state diagonal multivariate Student-t HMM","constant_transition":True,"features":["market_mean5","market_mean21","market_mom63","market_mom126","spread_mean21","market_log_rv5","market_log_rv21","market_log_rv63","market_down21","market_down_semivar21","vol_of_vol21","avg_corr63","pc1_share63","equity_bond_corr63","vix","credit","term"],
   "restarts":[11,23,37,47,59],"selection":"maximum training likelihood only","event_quantile":.8,"filter":"causal only","serialization":"save complete ordered model and require reload equality; no signal splice or boundary anchor"},
  "conventional":{"C0":"S1_C0_pair: 52-week LW capped GMV, 2% L1 band, no regime component","C1":"same C0 machinery; .75 rolling LW + .25[(1-z)Sigma_L+z Sigma_H]","benchmark":"C0_GMV_U1: 252-daily LW capped GMV, no band","caps":{"industries":.2,"VUSTX":1.}},
  "rl":{"configuration":"Q0_CORRECTED_CURRENT","paired_seeds":list(SEEDS),"seeds_per_treatment":5,"jobs":10,"total_gradient_updates":1000000,"observation":{"B":17,"reserved_zero":28,"z":1,"previous_policy":14,"total":60},"R0_z":"training mean, zero standardized","R1_z":"actual standardized causal z","action":"13-simplex composition times exposure [0,1], residual cash",
   "reward":"sum daily [log(1+r_net)-2.5*r_net^2]","hidden":[128,128],"actor_lr":3e-4,"critic_lr":3e-4,"alpha_lr":3e-5,"batch":256,"replay":105000,"learning_starts":5000,"updates_per_step":1,"tau":.005,"gamma":1.,"initial_alpha":.001,"target_entropy":-20.,"updates":100000,"early_stopping":False,
   "episode_weeks":52,"episode_boundary":"truncated and bootstrapped","reset":"Uniform(0,1) exposure and Dirichlet(1,...,1) composition; no formation cost","teacher":"new training-only static capped-GMV behavior clone at 10% volatility target","deterministic_algorithms":True,"named_rng_streams":["model_initialization","exploration","replay_sampling","episode_dates","starting_holdings"],"checkpoints":list(STEPS),"ensemble":list(ENSEMBLE)},
  "analysis":{"primary_metric":"annualized RF-excess Sharpe","bootstrap":{"kind":"paired stationary","draws":10000,"expected_block_weeks":4,"seed":20260907},"comparisons":["C1-C0","R1-R0","R1-C1","(R1-R0)-(C1-C0)"],"cross_seed_ensemble":"descriptive portfolio only; not an additional inference unit","no_further_selection":True},
  "test_disclosure":"2019-2025 is temporally out of sample relative to fitting but was inspected in an earlier checkpoint-only evaluation; it is not pristine or first confirmatory."}
 atomic_json(OUT/"configuration_lock.json",lock)
 registry={"schema":"final_methodology_registry/v1","status":"REGISTERED_FRESH_PRE_RUN","jobs":jobs(),"paired_seeds":list(SEEDS),"total_gradient_updates":len(jobs())*100000,"worker_default":1,"old_state_loading_prohibited":True,"created_utc":datetime.now(timezone.utc).isoformat()}
 atomic_json(OUT/"experiment_registry.json",registry)
 atomic_json(OUT/"preparation_checks.json",{"schema":"final_methodology_preparation_checks/v1","status":"PASS","created_utc":datetime.now(timezone.utc).isoformat(),"compileall":"PASS","non_learning_test_output":unit_check.stdout.strip().splitlines(),"torch":json.loads(torch_check.stdout),"nvidia_smi":gpu_check.stdout.strip() if gpu_check.returncode==0 else None,"five_seed_ten_job_plan":{"paired_seeds":list(SEEDS),"jobs":len(jobs()),"gradient_updates_per_job":100000,"total_gradient_updates":len(jobs())*100000,"required_checkpoints":len(jobs())*len(STEPS),"estimated_runtime_hours_one_worker":[4.0,5.5],"estimated_storage_gib":[0.8,1.1]},"no_rl_training_or_policy_evaluation_executed":True})
 seal={"schema":"final_methodology_pre_run_seal/v1","status":"SEALED_BEFORE_FRESH_TRAINING","created_utc":datetime.now(timezone.utc).isoformat(),"sha256":{n:digest(OUT/n) for n in ("configuration_lock.json","experiment_registry.json","source_manifest.json","preparation_checks.json")},"python":sys.version,"platform":platform.platform()}
 atomic_json(OUT/"pre_run_seal.json",seal)
 atomic_text(DOC,"# Final methodology run\n\nStatus: **SEALED AND NOT STARTED**. Ten fresh Q0 jobs across five paired seeds are registered, totaling 1,000,000 gradient updates. No old learned state, checkpoint, teacher, or test estimate is admissible.\n")

if __name__=="__main__":run()
