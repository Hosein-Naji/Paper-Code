"""Frozen conventional allocator construction; contains no Torch or RL state."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from .common import *

def weekly_returns(frame):
 iso=frame.index.isocalendar();key=pd.Series(list(zip(iso.year,iso.week)),index=frame.index);rows=[]
 for values in key.groupby(key,sort=False).groups.values():
  ix=pd.DatetimeIndex(values);r=(1+frame.loc[ix]).prod()-1;r.name=ix[-1];rows.append(r)
 return pd.DataFrame(rows)

def capped_gmv(cov):
 caps=np.r_[np.full(12,.2),1.];x=np.minimum(np.full(13,1/13),caps);x/=x.sum();scale=max(float(np.diag(cov).mean()),1e-18)
 result=minimize(lambda w:float(w@(cov/scale)@w),x,method="SLSQP",bounds=list(zip(np.zeros(13),caps)),constraints={"type":"eq","fun":lambda w:w.sum()-1},options={"ftol":1e-12,"maxiter":1500})
 if not result.success:raise RuntimeError(f"conventional GMV failed: {result.message}")
 w=np.clip(result.x,0,caps);w/=w.sum();return np.r_[w,0.]

def apply_band(targets,width=.02):
 out=[];previous=None
 for target in targets:
  if previous is not None and np.abs(target-previous).sum()<width:target=previous.copy()
  out.append(target);previous=target
 return np.asarray(out)

def prepare_conventional(panel,stage1,data,resume=True):
 path=OUT/"conventional_training_covariances.json";complete=OUT/"conventional_complete.json"
 if resume and path.is_file() and complete.is_file():
  meta=read_json(complete)
  if meta.get("schema")!="final_conventional_complete/v1" or meta.get("fit_end")!=TRAIN_END or meta.get("panel_signature")!=panel["signature"] or digest(path)!=meta.get("covariance_sha256"):raise RuntimeError("conventional construction integrity failure")
  return read_json(path)
 # An interrupted two-file commit is recomputed from training data; it is never loaded.
 weekly=weekly_returns(data["u1"]);train_idx=weekly.index[weekly.index<=TRAIN_END];prob=pd.DataFrame(stage1["p"],index=pd.DatetimeIndex(stage1["signals"].signal_date));common=train_idx.intersection(prob.index[prob.index<=TRAIN_END]);pooled=LedoitWolf().fit(weekly.loc[common]).covariance_;state=[]
 for j in range(2):
  arr=weekly.loc[common].to_numpy();weights=prob.loc[common,j].to_numpy();weights/=weights.sum();mu=weights@arr;cov=((arr-mu)*weights[:,None]).T@(arr-mu);state.append(.75*cov+.25*pooled)
 artifact={"schema":"conventional_training_covariances/v1","fit_end":TRAIN_END,"panel_signature":panel["signature"],"assets":list(SLEEVES),"training_weekly_rows":len(common),"pooled_ledoit_wolf":pooled.tolist(),"state_covariances_shrunk_75_25":np.asarray(state).tolist(),"state_weight_sums":[float(prob.loc[common,j].sum()) for j in range(2)],"matched_pair":{"C0":"52-week rolling Ledoit-Wolf capped GMV plus 2% L1 band","C1":"same as C0 with 75% rolling covariance plus 25% z-weighted training-state covariance"},"test_or_validation_inputs":False}
 atomic_json(path,artifact);atomic_json(complete,{"schema":"final_conventional_complete/v1","status":"COMPLETE_BEFORE_RL_TRAINING","fit_end":TRAIN_END,"panel_signature":panel["signature"],"covariance_sha256":digest(path)})
 return artifact

def conventional_targets(panel,stage1,data,partition):
 artifact=prepare_conventional(panel,stage1,data,True);state=np.asarray(artifact["state_covariances_shrunk_75_25"]);ids=panel["partitions"][partition];signals=panel["signals"][ids];u=data["u1"];weekly=weekly_returns(u);z=pd.Series(stage1["z"],index=pd.DatetimeIndex(stage1["signals"].signal_date));c0=[];c1=[];classic=[]
 for signal in signals:
  base=LedoitWolf().fit(weekly.loc[:signal].tail(52)).covariance_;c0.append(capped_gmv(base));c1.append(capped_gmv(.75*base+.25*((1-z.loc[signal])*state[0]+z.loc[signal]*state[1])));classic.append(capped_gmv(LedoitWolf().fit(u.loc[:signal].tail(252)).covariance_))
 return {"C0_S1_pair":apply_band(c0),"C1_S1_U1":apply_band(c1),"C0_GMV_U1":np.asarray(classic),"U1_equal_weight":np.tile(np.r_[np.full(13,1/13),0.],(len(ids),1)),"weekly_60_40":np.tile(np.r_[np.full(12,.05),.4,0.],(len(ids),1))}
