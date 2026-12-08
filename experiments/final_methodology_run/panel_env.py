from __future__ import annotations
import hashlib
import numpy as np
import pandas as pd
from .common import *

def action_to_effective(action):
 a=np.asarray(action,float).reshape(-1)
 if len(a)!=14 or not np.isfinite(a).all():raise ValueError("action must be 14 finite values")
 c=np.clip(a[:13],0,None);c=c/c.sum() if c.sum()>1e-12 else np.full(13,1/13);e=float(np.clip(a[13],0,1));w=np.r_[c*e,1-e];return w/w.sum()
def effective_to_action(w):
 w=np.clip(np.asarray(w,float),0,None);w/=w.sum();e=float(w[:13].sum());c=w[:13]/e if e>1e-12 else np.full(13,1/13);return np.r_[c,e]
def ensemble_actions(actions):return effective_to_action(np.mean([action_to_effective(x) for x in actions],axis=0))

def stream_seeds(seed):
 names=("model_initialization","exploration","replay_sampling","episode_dates","starting_holdings")
 ss=np.random.SeedSequence([20260907,int(seed)]);return {n:int(x.generate_state(1,dtype=np.uint32)[0]) for n,x in zip(names,ss.spawn(len(names)))}

def build_panel(data,stage1,write_timing=True):
 dates=data["u1"].index;positions=pd.Series(np.arange(len(dates)),index=dates);signals=stage1["signals"].reset_index(drop=True);execs=pd.DatetimeIndex(signals.execution_date)
 starts=positions.loc[execs].to_numpy(int);ends=np.r_[starts[1:],len(dates)]
 partitions={"training":np.flatnonzero((signals.signal_date>=TRAIN_START)&(signals.signal_date<=TRAIN_END)&(signals.execution_date>=TRAIN_START)&(signals.execution_date<=TRAIN_END)),
  "validation":np.flatnonzero((signals.signal_date>=VALID_START)&(signals.signal_date<=VALID_END)&(signals.execution_date>=VALID_START)&(signals.execution_date<=VALID_END)),
  "test":np.flatnonzero((signals.signal_date>=TEST_START)&(signals.signal_date<=TEST_END)&(signals.execution_date>=TEST_START)&(signals.execution_date<=TEST_END))}
 boundary={"training":pd.Timestamp(TRAIN_END),"validation":pd.Timestamp(VALID_END),"test":pd.Timestamp(TEST_END)}
 for name,ids in partitions.items():
  if len(ids)<50:raise RuntimeError(f"insufficient {name} decisions")
  limit=int(dates.searchsorted(boundary[name],side="right"));ends[ids]=np.minimum(ends[ids],limit)
  if dates[starts[ids]].min()<pd.Timestamp({"training":TRAIN_START,"validation":VALID_START,"test":TEST_START}[name]) or dates[np.maximum(ends[ids]-1,0)].max()>boundary[name]:raise RuntimeError(f"{name} holding boundary failure")
 if set(partitions["training"])&set(partitions["validation"]) or set(partitions["training"])&set(partitions["test"]) or set(partitions["validation"])&set(partitions["test"]):raise RuntimeError("sample partitions overlap")
 transform_train=np.asarray(stage1["signals"].signal_date<=TRAIN_END)
 if abs(float(np.mean(stage1["zstd"][transform_train])))>1e-6:raise RuntimeError("R0 replacement value is not the standardized training mean zero")
 h=hashlib.sha256()
 for x in (data["u1"].to_numpy(),data["factors"].risk_free_return.reindex(dates).to_numpy(),stage1["B"],stage1["zstd"],starts,ends):h.update(np.ascontiguousarray(x).tobytes())
 if write_timing:
  detail={}
  for name,ids in partitions.items():detail[name]={"calendar_boundary":[{"training":TRAIN_START,"validation":VALID_START,"test":TEST_START}[name],str(boundary[name].date())],"signal_first":str(signals.signal_date.iloc[ids[0]].date()),"signal_last":str(signals.signal_date.iloc[ids[-1]].date()),"execution_first":str(execs[ids[0]].date()),"execution_last":str(execs[ids[-1]].date()),"holding_first":str(dates[starts[ids[0]]].date()),"holding_last":str(dates[ends[ids[-1]]-1].date()),"weekly_decisions":len(ids)}
  atomic_json(OUT/"timing_provenance.json",{"schema":"final_methodology_timing/v1","convention":"completed weekly signal; first subsequent trading-day execution; holding through the day before the next execution, clamped to the partition end","partitions":detail,"panel_signature":h.hexdigest()})
 return {"dates":dates,"returns":data["u1"].to_numpy(float),"rf":data["factors"].risk_free_return.reindex(dates).to_numpy(float),"signals":pd.DatetimeIndex(signals.signal_date),"executions":execs,
  "starts":starts,"ends":ends,"B":stage1["B"],"z":stage1["zstd"][:,None],"z_raw":stage1["z"],"p":stage1["p"],"partitions":partitions,"sleeves":list(SLEEVES),"signature":h.hexdigest()}

def reward_components(net,gross,cost):
 if not np.isfinite(net).all() or np.any(1+net<=0):raise RuntimeError("invalid reward return")
 log=float(np.log1p(net).sum());quadratic=float(2.5*np.square(net).sum())
 return {"reward":log-quadratic,"log_growth":log,"quadratic_penalty":quadratic,"gross_simple_sum":float(gross.sum()),"net_simple_sum":float(net.sum()),"transaction_cost":float(cost)}

class PortfolioEnv:
 def __init__(self,panel,arm,seed,partition="training",episode_weeks=52):
  if arm not in ARMS or partition not in panel["partitions"]:raise ValueError("unknown arm/partition")
  self.panel=panel;self.arm=arm;self.partition=partition;self.ids=np.asarray(panel["partitions"][partition],int);self.episode_weeks=episode_weeks;streams=stream_seeds(seed)
  self.date_rng=np.random.default_rng(streams["episode_dates"]);self.holdings_rng=np.random.default_rng(streams["starting_holdings"]);self.offset=self.ptr=self.steps=0
  self.previous_action=np.r_[np.full(13,1/13),0.];self.holdings=np.r_[np.zeros(13),1.]
 def _obs(self,row):
  z=self.panel["z"][row] if self.arm=="R1" else np.zeros(1,np.float32);obs=np.r_[self.panel["B"][row],np.zeros(28,np.float32),z,self.previous_action].astype(np.float32)
  if obs.shape!=(60,) or not np.isfinite(obs).all():raise RuntimeError("observation contract failure")
  return obs
 def reset(self,start=None):
  self.steps=0
  if self.partition=="training":
   maximum=len(self.ids)-self.episode_weeks-1
   if maximum<0:raise RuntimeError("training partition too short")
   self.offset=int(self.date_rng.integers(0,maximum+1)) if start is None else int(start);e=float(self.holdings_rng.uniform());c=self.holdings_rng.dirichlet(np.ones(13));self.previous_action=np.r_[c,e];self.holdings=action_to_effective(self.previous_action)
  else:self.offset=0 if start is None else int(start);self.previous_action=np.r_[np.full(13,1/13),0.];self.holdings=np.r_[np.zeros(13),1.]
  self.ptr=0;return self._obs(int(self.ids[self.offset]))
 def step(self,action):
  action=effective_to_action(action_to_effective(action));target=action_to_effective(action);row=int(self.ids[self.offset+self.ptr]);start,end=int(self.panel["starts"][row]),int(self.panel["ends"][row])
  if end<=start:raise RuntimeError("empty holding interval")
  pretrade=self.holdings.copy();turnover=float(np.abs(target[:13]-pretrade[:13]).sum());cost=.001*turnover;risky=target[:13].copy();cash=float(target[-1]);gross=[];net=[];daily_weights=[];wealth=1-cost
  for i in range(start,end):
   daily_weights.append(np.r_[risky,cash]);g=float(risky@self.panel["returns"][i]+cash*self.panel["rf"][i]);gross.append(g);before=wealth;wealth*=1+g;net.append(wealth-1 if i==start else wealth/before-1);den=1+g
   if den<=0:break
   risky=risky*(1+self.panel["returns"][i])/den;cash=cash*(1+self.panel["rf"][i])/den
  gross=np.asarray(gross);net=np.asarray(net);terminated=bool(len(net)==0 or np.any(1+net<=0));components=None if terminated else reward_components(net,gross,cost)
  self.holdings=np.r_[risky,cash];self.previous_action=action;self.ptr+=1;self.steps+=1;has_next=self.offset+self.ptr<len(self.ids)
  if not has_next:terminated=True
  truncated=bool(not terminated and self.partition=="training" and self.steps>=self.episode_weeks);next_obs=self._obs(int(self.ids[self.offset+self.ptr])) if has_next and not terminated else np.zeros(60,np.float32)
  return next_obs,(components["reward"] if components else -1e6),terminated,truncated,{"row":row,"start":start,"end":end,"turnover":turnover,"cost":cost,"gross":gross,"net":net,"daily_weights":np.asarray(daily_weights),"target":target,"pretrade":pretrade,"components":components}
 def state(self):return {"offset":self.offset,"ptr":self.ptr,"steps":self.steps,"previous_action":self.previous_action,"holdings":self.holdings,"date_rng":self.date_rng.bit_generator.state,"holdings_rng":self.holdings_rng.bit_generator.state}
 def restore(self,s):
  self.offset,self.ptr,self.steps=int(s["offset"]),int(s["ptr"]),int(s["steps"]);self.previous_action=np.asarray(s["previous_action"]);self.holdings=np.asarray(s["holdings"]);self.date_rng.bit_generator.state=s["date_rng"];self.holdings_rng.bit_generator.state=s["holdings_rng"]
