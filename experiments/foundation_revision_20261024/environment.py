import copy
import numpy as np
import pandas as pd
from .contracts import *
from .accounting import action_to_holdings,daily_close

class SignalEnvironment:
 """Signal-cutoff to next-signal transitions; each daily return exactly once."""
 def __init__(self,dates,returns,rf,signals,b,x,z,*,cutoff,arm='B',seed=11,training=True,chunk=52,config=None):
  self.config=config or LearningConfig();self.arm=arm;self.training=training;self.chunk=chunk
  self.dates=pd.DatetimeIndex(dates);self.returns=np.asarray(returns,float);self.rf=np.asarray(rf,float);self.signals=pd.DatetimeIndex(signals);self.b=np.asarray(b,float);self.x=np.asarray(x,float);self.z=np.asarray(z,float).reshape(-1)
  if not self.dates.is_monotonic_increasing or self.dates.has_duplicates or not self.signals.is_monotonic_increasing or self.signals.has_duplicates:raise ContractError('Nonunique/nonordered dates')
  if self.returns.shape!=(len(self.dates),13) or self.rf.shape!=(len(self.dates),) or self.b.shape!=(len(self.signals),17) or self.x.shape!=self.b.shape or self.z.shape!=(len(self.signals),):raise ContractError('Input shape mismatch')
  if not np.isfinite(self.returns).all() or not np.isfinite(self.rf).all():raise InvalidData('Missing returns cannot be filled')
  self.positions=self.dates.get_indexer(self.signals)
  if (self.positions<0).any():raise ContractError('Signals must be observed market dates')
  self.cutoff=pd.Timestamp(cutoff);allowed=np.flatnonzero(self.signals<=self.cutoff)
  if len(allowed)<2:raise DataCensoring('Need actual in-cutoff next signal')
  self.last=int(allowed[-1]);self.eligible=np.arange(self.last)
  self.starts=np.arange(max(0,self.last-chunk+1)) if training else np.array([0])
  if training and not len(self.starts):raise DataCensoring('Insufficient complete transitions for chunk')
  streams=np.random.SeedSequence([20260907,int(seed)]).spawn(5);self.stream_seeds=[int(s.generate_state(1,dtype=np.uint32)[0]) for s in streams];self.date_rng=np.random.default_rng(self.stream_seeds[3]);self.hold_rng=np.random.default_rng(self.stream_seeds[4]);self.h=np.r_[np.zeros(13),1.];self.wealth=1.;self.ptr=0;self.steps=0
 def obs(self):return observation(self.b[self.ptr],self.x[self.ptr],self.z[self.ptr],self.h,self.arm)
 def reset(self,start=None,initial_holdings=None):
  self.ptr=int(self.date_rng.choice(self.starts)) if start is None and self.training else int(start or 0)
  if self.ptr>=self.last or self.training and self.ptr not in self.starts:raise DataCensoring('Start lacks complete in-cutoff chunk')
  if initial_holdings is not None:self.h=holdings(initial_holdings)
  elif self.training:
   e=float(self.hold_rng.uniform());self.h=np.r_[self.hold_rng.dirichlet(np.ones(13))*e,1-e]
  else:self.h=np.r_[np.zeros(13),1.]
  self.wealth=1.;self.steps=0;return self.obs()
 def step(self,action):
  if self.ptr>=self.last:raise DataCensoring('No valid next signal; censoring is not economic termination')
  target=action_to_holdings(action);i=self.ptr;j=i+1;start=self.positions[i]+1;end=self.positions[j]+1
  if end<=start or self.dates[end-1]>self.cutoff:raise DataCensoring('Missing/future earned interval')
  ledger=[];before=self.wealth;h_signal=self.h.copy()
  for k in range(start,end):
   self.h,self.wealth,row=daily_close(self.h,self.wealth,self.returns[k],self.rf[k],target=target if k==start else None,fee_rate=self.config.fee_rate);ledger.append({'date':str(self.dates[k].date()),'execution':k==start,**row})
  net=np.array([r['net_return'] for r in ledger]);reward=float(np.log1p(net).sum()-self.config.reward_quadratic*(net**2).sum());self.ptr=j;self.steps+=1
  chunk_end=self.training and self.steps>=self.chunk;censored=self.ptr>=self.last
  nxt=self.obs();return nxt,reward,False,bool(chunk_end or censored),{'status':'data_censored_valid_last_transition' if censored else 'chunk_end' if chunk_end else 'continuing','signal':str(self.signals[i].date()),'next_signal':str(self.signals[j].date()),'execution':ledger[0]['date'],'holdings_at_signal':h_signal.tolist(),'next_holdings':self.h.tolist(),'daily':ledger,'wealth_factor':self.wealth/before,'bootstrap_valid':True,'chunk_end':chunk_end,'data_censored':censored}
 def state(self):return copy.deepcopy({'ptr':self.ptr,'steps':self.steps,'h':self.h,'wealth':self.wealth,'date_rng':self.date_rng.bit_generator.state,'hold_rng':self.hold_rng.bit_generator.state})
 def restore(self,s):
  self.ptr=int(s['ptr']);self.steps=int(s['steps']);self.h=holdings(s['h']);self.wealth=float(s['wealth']);self.date_rng.bit_generator.state=s['date_rng'];self.hold_rng.bit_generator.state=s['hold_rng']

def holding_interval_calendar(dates,signals,cutoff):
 """Separate execution-to-execution ledger. No policy returns computed."""
 dates=pd.DatetimeIndex(dates);signals=pd.DatetimeIndex(signals);cutoff=pd.Timestamp(cutoff);rows=[]
 for i,s in enumerate(signals):
  e=dates.searchsorted(s,side='right')
  if e>=len(dates) or dates[e]>cutoff:continue
  ne=dates.searchsorted(signals[i+1],side='right') if i+1<len(signals) else len(dates)
  last=min(ne,len(dates)-1,int(dates.searchsorted(cutoff,side='right'))-1)
  rows.append({'signal':str(s.date()),'execution_close':str(dates[e].date()),'new_target_first_return':str(dates[e+1].date()) if e+1<=last else None,'new_target_last_return':str(dates[last].date()) if e+1<=last else None,'partial_final_interval':ne>=len(dates) or dates[ne]>cutoff})
 return rows
