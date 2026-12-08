import copy,time
import torch
import numpy as np,pandas as pd
from sklearn.covariance import LedoitWolf
from .common import *
from .agent import Agent,atomic_torch,tensor_hash
from experiments.foundation_completion_20261024.conventional import solve_gmv,exposure_from_risk
from experiments.foundation_revision_20261024.accounting import action_to_holdings
from experiments.foundation_revision_20261024.contracts import teacher_input_adapter,SCHEMA as ADAPTER_SCHEMA

def target_definition():
 calendar=pd.read_csv(F5/'conventional/D2/holding_return_calendar.csv',parse_dates=['signal','return_start','return_end']);Y=pd.read_parquet(F5/'conventional/D2/holding_excess_returns.parquet');mask=(calendar.return_end<=pd.Timestamp('2013-12-31')).to_numpy();arr=Y.to_numpy()[mask];cov=LedoitWolf().fit(arr).covariance_;old=read(F5/'conventional/D2/TRAINING_CONSTRUCTION.json');np.testing.assert_allclose(cov,old['pooled_LedoitWolf'],rtol=0,atol=1e-15);shape,solver=solve_gmv(cov,np.ones(13));vol=float(np.sqrt(shape@cov@shape));exposure=exposure_from_risk(old['target_per_holding_period'],vol);epsilon=1e-4;finite_shape=np.clip(shape,epsilon,None);finite_shape/=finite_shape.sum();finite_exposure=float(np.clip(exposure,epsilon,1-epsilon));latent=np.r_[np.log(finite_shape[:-1]/finite_shape[-1]),np.log(finite_exposure/(1-finite_exposure))];exact=np.r_[shape*exposure,1-exposure];effective=np.r_[finite_shape*finite_exposure,1-finite_exposure]
 return {'expert':'training-only regime-agnostic static minimum-variance shape plus accepted common target','cutoff':'2013-12-31','intervals':int(mask.sum()),'first_signal':str(calendar.loc[mask,'signal'].min().date()),'last_return_end':str(calendar.loc[mask,'return_end'].max().date()),'covariance':cov,'covariance_units':'simple risky compounded holding return minus matched compounded RF; per prospective execution-to-execution interval','shape':shape,'nominal_caps':np.ones(13),'vol_forecast_per_interval':vol,'common_target_per_interval':old['target_per_holding_period'],'annualized_target_sqrt52':old['target_annualized_sqrt52'],'exposure':exposure,'exact_portfolio':exact,'epsilon':epsilon,'finite_target_shape':finite_shape,'finite_target_exposure':finite_exposure,'finite_target_portfolio':effective,'endpoint_clipping_L1':float(abs(effective-exact).sum()),'latent_target':latent,'latent_inverse':'ALR log(w_i/w_13) for first12 coordinates; logit(exposure) for13th','solver':solver,'uses_regime_or_validation_labels':False}
def clone_inputs(panel):
 # Each of494 eligible dates has three feasible14-weight portfolios. No label
 # uses these artificial holdings; they are numerical constant-target fixtures.
 ids=np.flatnonzero(panel.train)[:-1];rng=np.random.default_rng(6062004);inputs=[];dates=[]
 for i in ids:
  holding_set=[np.r_[np.zeros(13),1.],np.r_[np.full(13,.5/13),.5],np.r_[rng.dirichlet(np.ones(13))*.8,.2]]
  for h in holding_set:inputs.append(teacher_input_adapter(panel.B[i],panel.X[i],panel.z[i],h,'B',schema=ADAPTER_SCHEMA));dates.append(panel.dates[i])
 return np.asarray(inputs,np.float32),pd.DatetimeIndex(dates)
def actor_diagnostics(actor,inputs,target):
 generator=torch.Generator().manual_seed(60611)
 with torch.no_grad():
  x=torch.as_tensor(inputs);det,_,_=actor.sample(x,generator,True);stoch,_,lp=actor.sample(x,generator,False)
 def info(a):
  aa=a.numpy();weights=np.column_stack([aa[:,:13]*aa[:,-1,None],1-aa[:,-1]]);diff=abs(weights-np.asarray(target)[None,:]).sum(1)
  return {'target_L1_mean':float(diff.mean()),'target_L1_max':float(diff.max()),'exposure_mean':float(aa[:,-1].mean()),'exposure_min':float(aa[:,-1].min()),'exposure_max':float(aa[:,-1].max()),'composition_HHI_mean':float((aa[:,:13]**2).sum(1).mean()),'max_composition_weight':float(aa[:,:13].max())}
 return {'deterministic':info(det),'stochastic':info(stoch),'stochastic_log_probability_mean':float(lp.mean()),'stochastic_log_probability_min':float(lp.min()),'stochastic_log_probability_max':float(lp.max())}
def fit_teacher(panel,seed,config,dest,purpose,budget=None):
 dest=pathlib.Path(dest);dest.mkdir(parents=True,exist_ok=True);definition=read(OUT/'TEACHER_EXPERT.json');inputs,dates=clone_inputs(panel);signature={'purpose':purpose,'source':panel.signature,'seed':seed,'config':config.dictionary(),'expert_sha256':sha(OUT/'TEACHER_EXPERT.json'),'code':read(OUT/'RUNTIME_SEAL.json')['code_hashes'] if (OUT/'RUNTIME_SEAL.json').exists() else code_hashes()};complete=dest/'COMPLETE.json';path=dest/'teacher_actor.pt'
 if complete.exists():
  meta=read(complete)
  if meta['identity']!=signature or sha(path)!=meta['actor_sha256']:raise ValueError('Teacher identity/hash mismatch')
  return torch.load(path,map_location='cpu',weights_only=False)['actor']
 agent=Agent(seed,config);actor=agent.actor;opt=torch.optim.Adam(actor.parameters(),lr=.001,weight_decay=.0001);allids=np.flatnonzero(panel.train)[:-1];cut=int(.82*len(allids));first_tail=panel.dates[allids[cut]];is_tail=np.asarray(dates>=first_tail);x=torch.as_tensor(inputs[~is_tail]);xt=torch.as_tensor(inputs[is_tail]);label=torch.as_tensor(np.asarray(definition['latent_target'],np.float32));y=label.expand(len(x),-1);yt=label.expand(len(xt),-1);best=float('inf');best_state=None;bad=0;start_epoch=0;history=[];progress=dest/'PROGRESS.pt';start=time.perf_counter()
 if progress.exists():
  s=torch.load(progress,map_location='cpu',weights_only=False)
  if s['identity']!=signature:raise ValueError('Interrupted teacher identity mismatch')
  actor.load_state_dict(s['actor']);opt.load_state_dict(s['optimizer']);best=s['best'];best_state=s['best_state'];bad=s['bad'];start_epoch=s['epoch']+1;history=s['history']
 def persist(epoch):atomic_torch(progress,{'identity':signature,'actor':actor.state_dict(),'optimizer':opt.state_dict(),'best':best,'best_state':best_state,'bad':bad,'epoch':epoch,'history':history})
 for epoch in range(start_epoch,config.teacher_epochs):
  if budget:budget.wall()
  mu,_=actor.distribution(x);loss=torch.nn.functional.mse_loss(mu,y)
  if not torch.isfinite(loss):raise FloatingPointError('Nonfinite teacher loss')
  opt.zero_grad(set_to_none=True);loss.backward()
  if not all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None):raise FloatingPointError('Nonfinite teacher gradients')
  opt.step()
  with torch.no_grad():tail=float(torch.nn.functional.mse_loss(actor.distribution(xt)[0],yt))
  history.append({'epoch':epoch+1,'training_latent_MSE':float(loss.detach()),'training_tail_latent_MSE':tail})
  if tail<best-1e-9:best=tail;best_state=copy.deepcopy(actor.state_dict());best_epoch=epoch+1;bad=0
  else:bad+=1
  if epoch%20==0 or bad>=config.teacher_patience or epoch+1==config.teacher_epochs:persist(epoch)
  try:check_stop()
  except Interrupted:persist(epoch);raise
  if bad>=config.teacher_patience:break
 if best_state is None:raise RuntimeError('Teacher has no finite state')
 actor.load_state_dict(best_state);diagnostics=actor_diagnostics(actor,inputs,definition['finite_target_portfolio']);gate=best<.02 and diagnostics['deterministic']['target_L1_mean']<.05 and diagnostics['deterministic']['target_L1_max']<.10
 # A shortened engineering clone is not certified as a production clone.
 if purpose=='user_pilot_development' and not gate:
  save(dest/'FAILED_CLONE.json',{'identity':signature,'tail_mse':best,'diagnostics':diagnostics,'error':'Static expert imitation does not meet declared numeric gate; stop, no automatic recipe changes'})
  raise RuntimeError('COMMON_TEACHER imitation gate failed; analysis review required')
 atomic_torch(path,{'schema':SCHEMA,'purpose':purpose,'actor':actor.state_dict(),'identity':signature});pd.DataFrame(history).to_csv(dest/'imitation_history.csv',index=False);save(complete,{'identity':signature,'actor_sha256':sha(path),'tail_MSE':best,'epochs':len(history),'best_epoch':min(history,key=lambda r:r['training_tail_latent_MSE'])['epoch'],'fit_seconds_this_session':time.perf_counter()-start,'eligible_dates':len(allids),'synthetic_holdings_per_date':3,'rows':len(inputs),'tail_first_date':str(first_tail.date()),'tail_date_fraction':1-cut/len(allids),'full_training_static_expert_retrospective':True,'clone_gate_passed':gate,'engineering_shortened':purpose!='user_pilot_development','diagnostics':diagnostics,'old_state_loaded':False});return copy.deepcopy(actor.state_dict())
