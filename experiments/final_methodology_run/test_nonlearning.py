"""Deterministic preparation checks. This module never fits or evaluates an RL policy."""
from __future__ import annotations
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from .common import *
from .data_stage1 import load_data,make_model,model_bytes,load_model
from .panel_env import PortfolioEnv,action_to_effective,effective_to_action,reward_components,stream_seeds,build_panel
from .conventional import capped_gmv,apply_band

def check(condition,message):
 if not condition:raise AssertionError(message)

def synthetic_panel(n=60):
 dates=pd.bdate_range("2000-01-03",periods=n);returns=np.zeros((n,13));returns[0,0]=.10;signals=dates-pd.Timedelta(days=1)
 return {"dates":dates,"returns":returns,"rf":np.zeros(n),"signals":signals,"executions":dates,"starts":np.arange(n),"ends":np.arange(1,n+1),"B":np.zeros((n,17),np.float32),"z":np.linspace(-1,1,n,dtype=np.float32)[:,None],"z_raw":np.linspace(.1,.9,n),"p":np.tile([.8,.2],(n,1)),"partitions":{"training":np.arange(n),"validation":np.arange(n),"test":np.arange(n)},"sleeves":list(SLEEVES),"signature":"synthetic"}

def test_registry_and_dates():
 expected=[("R0",11),("R1",11),("R0",23),("R1",23),("R0",47),("R1",47),("R0",59),("R1",59),("R0",71),("R1",71)]
 check([(j["arm"],j["seed"]) for j in jobs()]==expected,"ten-job pairing/order drift")
 check(len({j["job_id"] for j in jobs()})==10,"job IDs not unique")
 check((TRAIN_START,TRAIN_END,VALID_START,VALID_END,TEST_START,TEST_END)==("1991-01-01","2013-12-31","2014-01-01","2018-12-31","2019-01-01","2025-12-31"),"date boundary drift")
 for seed in SEEDS:
  streams=stream_seeds(seed);check(len(set(streams.values()))==5,f"named RNG streams collide for {seed}")

def test_action_accounting_and_drift():
 panel=synthetic_panel();paired0=PortfolioEnv(panel,"R0",11,"training");paired1=PortfolioEnv(panel,"R1",11,"training");o0=paired0.reset(start=0);o1=paired1.reset(start=0);check(np.max(np.abs(np.delete(o0,45)-np.delete(o1,45)))==0 and o0[45]==0 and o1[45]!=0,"R0/R1 observation treatment is not isolated to z");check(np.max(np.abs(paired0.holdings-paired1.holdings))==0,"paired starting-holdings stream drift")
 panel["starts"][:2]=[0,1];panel["ends"][:2]=[1,2];env=PortfolioEnv(panel,"R1",11,"validation");env.reset();target=np.r_[.5,.5,np.zeros(11),1.]
 _,_,terminated,truncated,first=env.step(target);check(not terminated and not truncated,"unexpected first-step termination");check(abs(first["turnover"]-1)<1e-12,"cash start did not create genuine first allocation turnover");check(abs(first["cost"]-.001)<1e-12,"10 bp cost not applied once");expected=(1-.001)*(1+.05)-1;check(abs(np.prod(1+first["net"])-1-expected)<1e-12,"first allocation wealth accounting failure")
 _,_,_,_,second=env.step(target);expected_pre=np.r_[.5*1.1/1.05,.5/1.05,np.zeros(11),0.];check(np.max(np.abs(second["pretrade"]-expected_pre))<1e-12,"turnover base is not drifted pre-trade holdings");check(abs(second["turnover"]-np.abs(action_to_effective(target)[:13]-expected_pre[:13]).sum())<1e-12,"drifted turnover mismatch")
 rc=reward_components(first["net"],first["gross"],first["cost"]);check(abs(rc["reward"]-(np.log1p(first["net"]).sum()-2.5*np.square(first["net"]).sum()))<1e-14,"Q0 reward formula drift")
 w=action_to_effective(target);check(abs(w.sum()-1)<1e-14 and np.all(w>=0),"action mapping infeasible");check(np.max(np.abs(action_to_effective(effective_to_action(w))-w))<1e-14,"action/effective round trip failure")

def test_truncation_bootstrap_contract():
 panel=synthetic_panel();env=PortfolioEnv(panel,"R0",23,"training",episode_weeks=1);env.reset(start=0);next_obs,_,terminated,truncated,_=env.step(np.r_[np.full(13,1/13),.5]);check(truncated and not terminated,"52-week artificial boundary semantics drift");check(np.isfinite(next_obs).all() and np.count_nonzero(next_obs)>0,"truncation lacks valid bootstrap observation")
 source=(ROOT/"experiments/final_rl_bakeoff/sac_runtime.py").read_text(encoding="utf-8");check("(1 - terminated) * soft_next" in source,"Bellman target no longer masks genuine termination only");check("truncated is recorded for audit only" in source,"truncation bootstrap implementation not explicit")

def test_conventional_contract():
 covariance=np.eye(13);weights=capped_gmv(covariance);check(abs(weights.sum()-1)<1e-12 and np.all(weights>=0),"GMV feasibility failure");check(np.max(weights[:12])<=.2+1e-12 and weights[-1]==0,"frozen conventional caps/cash failure")
 first=np.r_[np.full(13,1/13),0.];second=first.copy();second[0]+=.005;second[1]-=.005;banded=apply_band([first,second],.02);check(np.max(np.abs(banded[1]-first))==0,"2% L1 no-trade band failure")

def test_stage1_roundtrip():
 arrays={"pi":np.array([.7,.3]),"A":np.array([[.95,.05],[.1,.9]]),"mu":np.array([[0.,0.],[2.,-1.]]),"var":np.array([[1.,2.],[1.5,.7]]),"nu":np.array([8.,11.])};x=np.random.default_rng(7).normal(size=(80,2));p=make_model(arrays).filtered(x)
 with tempfile.TemporaryDirectory() as folder:
  path=Path(folder)/"model.npz";path.write_bytes(model_bytes(arrays));loaded,reloaded=load_model(path);p2=loaded.filtered(x)
 check(np.max(np.abs(p-p2))<1e-14,"complete Stage-1 object roundtrip failure");check(set(reloaded)==set(arrays),"serialized Stage-1 parameter set incomplete")

def test_source_isolation_and_inputs():
 runtime=(ROOT/"experiments/final_methodology_run/rl_runtime.py").read_text(encoding="utf-8");check("outputs/final_rl_bakeoff" not in runtime and "outputs/final_paper_evaluation" not in runtime,"fresh RL runtime references old learned outputs");check("fresh_q0_training_state/v1" in runtime and "old_checkpoint_loaded\":False" in runtime,"fresh-state provenance guard absent")
 data=load_data(write_provenance=False);idx=data["u1"].index;check(idx.min()>=pd.Timestamp(TRAIN_START) and idx.max()<=pd.Timestamp(TEST_END),"input calendar escapes frozen dates");check(idx.max().year==2025,"test input does not end in 2025");check(not data["u1"].isna().any().any(),"U1 input missingness")
 iso=idx.isocalendar();key=pd.Series(list(zip(iso.year,iso.week)),index=idx);signal_dates=pd.DatetimeIndex([pd.DatetimeIndex(v)[-1] for v in key.groupby(key,sort=False).groups.values()])[30:];executions=[]
 for date in signal_dates:
  pos=idx.searchsorted(date,side="right");executions.append(idx[pos] if pos<len(idx) else pd.NaT)
 keep=pd.notna(executions);signal_dates=signal_dates[keep];executions=np.asarray(executions)[keep];n=len(signal_dates);signals=pd.DataFrame({"signal_date":signal_dates,"execution_date":executions});stage={"signals":signals,"B":np.zeros((n,17),np.float32),"zstd":np.zeros(n,np.float32),"z":np.full(n,.2),"p":np.tile([.8,.2],(n,1))};panel=build_panel(data,stage,write_timing=False)
 for part,(start,end) in {"training":(TRAIN_START,TRAIN_END),"validation":(VALID_START,VALID_END),"test":(TEST_START,TEST_END)}.items():
  ids=panel["partitions"][part];holding=panel["dates"][np.concatenate([np.arange(panel["starts"][i],panel["ends"][i]) for i in ids])];check(holding.min()>=pd.Timestamp(start) and holding.max()<=pd.Timestamp(end),f"{part} holding dates escape boundary")

def main():
 checks=(test_registry_and_dates,test_action_accounting_and_drift,test_truncation_bootstrap_contract,test_conventional_contract,test_stage1_roundtrip,test_source_isolation_and_inputs)
 for test in checks:test();print(f"PASS {test.__name__}")
 print(f"PASS all {len(checks)} deterministic non-learning check groups")

if __name__=="__main__":main()
