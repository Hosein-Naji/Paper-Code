"""One declared volatility-targeted risky GMV extension; development-only."""
import time,traceback,datetime
import numpy as np,pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from .common import *
from experiments.foundation_revision_20261024.accounting import daily_close
from experiments.foundation_revision_20261024.conventional import covariance_mixture
from experiments.foundation_revision_20261024.contracts import ContractError

VARIANTS=('original_restricted_C0','matched_fully_invested_C0','cash_C0','cash_C1','cash_Cmean')
def solve_gmv(cov,caps):
 cov=np.asarray(cov,float);caps=np.asarray(caps,float);n=len(caps)
 if cov.shape!=(n,n) or not np.isfinite(cov).all() or not np.allclose(cov,cov.T,atol=1e-12) or np.linalg.eigvalsh(cov).min()<=0 or (caps<=0).any() or caps.sum()<1:raise ContractError('Infeasible/invalid positive-definite covariance and caps')
 scale=float(np.diag(cov).mean());C=cov/scale
 result=minimize(lambda w:float(w@C@w),np.full(n,1/n),jac=lambda w:2*C@w,bounds=list(zip(np.zeros(n),caps)),constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(n)},method='SLSQP',options={'ftol':1e-12,'maxiter':1500})
 w=result.x;grad=2*C@w;lower=w<1e-7;upper=w>caps-1e-7;free=~(lower|upper)
 lam=float(grad[free].mean()) if free.any() else float((grad[upper].max()+grad[lower].min())/2) if upper.any() and lower.any() else float(grad.mean())
 kkt=max(np.max(abs(grad[free]-lam),initial=0),np.max(np.maximum(lam-grad[lower],0),initial=0),np.max(np.maximum(grad[upper]-lam,0),initial=0))
 primal=max(abs(w.sum()-1),np.max(np.maximum(-w,0)),np.max(np.maximum(w-caps,0)))
 if not result.success or primal>1e-8 or kkt>1e-4:raise ContractError(f'GMV solver failure: {result.message}; primal={primal}; KKT={kkt}')
 return w,{'primal_residual':float(primal),'KKT_scaled_residual':float(kkt),'condition_number':float(np.linalg.cond(cov)),'objective_variance':float(w@cov@w),'iterations':result.nit}
def exposure_from_risk(target,vol):
 if not np.isfinite(target) or target<=0 or not np.isfinite(vol) or vol<0:raise ContractError('Invalid target/predicted excess-return volatility')
 return 1. if vol<=1e-12 else min(1.,target/vol)
def retain_full(proposed,previous,width=.02):
 return previous.copy() if previous is not None and np.abs(proposed-previous).sum()<width else proposed.copy()
def holding_returns(u,rf,signals):
 rows=[];excess=[];raw=[]
 for i in range(len(signals)-1):
  s=pd.Timestamp(signals[i]);n=pd.Timestamp(signals[i+1]);e=u.index.searchsorted(s,side='right');ne=u.index.searchsorted(n,side='right')
  if ne>=len(u):continue
  first=e+1;last=ne
  if first>last:continue
  a=(1+u.iloc[first:last+1]).prod().to_numpy()-1;c=float((1+rf.iloc[first:last+1]).prod()-1)
  rows.append({'signal':s,'execution_close':u.index[e],'return_start':u.index[first],'return_end':u.index[last],'cash_return':c,'market_dates':last-first+1});excess.append(a-c);raw.append(a)
 return pd.DataFrame(rows),np.asarray(excess),np.asarray(raw)
def weighted_moments(Y,p):
 weights=np.column_stack([1-p,p]);pooled=LedoitWolf().fit(Y).covariance_;means=[];covs=[];support=[]
 for j in range(2):
  w=weights[:,j];norm=w/w.sum();mu=norm@Y;cov=((Y-mu)*norm[:,None]).T@(Y-mu);means.append(mu);covs.append(.75*cov+.25*pooled);support.append({'weight_sum':float(w.sum()),'ESS':float(w.sum()**2/(w*w).sum()),'fraction':float(w.mean())})
 return np.asarray(means),np.asarray(covs),pooled,support
def prepare_fold(fold,kind='MAP05'):
 job=f'C2004_{fold}_baseline_seed11';model=OUT/'regime'/kind/job;path=pd.read_parquet(model/'filtered_path.parquet');u=pd.read_parquet(OLD/'data/C2004/daily_risky.parquet');rf=pd.read_parquet(OLD/'data/C2004/daily_factors.parquet').risk_free_return
 signals=pd.DatetimeIndex(path.signal_date);intervals,Y,raw=holding_returns(u,rf,signals);cut='2008-12-31' if fold=='D1' else '2013-12-31';train=(intervals.return_end<=pd.Timestamp(cut)).to_numpy();p=pd.Series(path.p_high.to_numpy(),index=signals);mean,covs,pooled,support=weighted_moments(Y[train],p.loc[pd.DatetimeIndex(intervals.loc[train,'signal'])].to_numpy());pbar=float(p.loc[pd.DatetimeIndex(intervals.loc[train,'signal'])].mean());rolling={};calibration=[];forecast=[]
 for s in signals:
  eligible=(intervals.return_end<=s).to_numpy();ids=np.flatnonzero(eligible)[-52:]
  if len(ids)<52:continue
  C=LedoitWolf().fit(Y[ids]).covariance_;w,res=solve_gmv(C,np.ones(13));vol=float(np.sqrt(w@C@w));rolling[s]=C
  forecast.append({'signal':s,'last_observed_interval_end':intervals.iloc[ids[-1]].return_end,'interval_count':len(ids),'matched_C0_forecast_vol':vol,**res})
  if s<=pd.Timestamp(cut):calibration.append(vol)
 if not calibration:raise ContractError('No permitted training-only target calibration rows')
 target=float(np.median(calibration));dest=OUT/'conventional'/fold;dest.mkdir(parents=True,exist_ok=True);intervals.to_csv(dest/'holding_return_calendar.csv',index=False);pd.DataFrame(Y,index=pd.DatetimeIndex(intervals.signal),columns=u.columns).to_parquet(dest/'holding_excess_returns.parquet');pd.DataFrame(forecast).to_csv(dest/'trailing_risk_forecasts.csv',index=False);save(dest/'TRAINING_CONSTRUCTION.json',{'fold':fold,'cutoff':cut,'generated_state_model':str(model.relative_to(ROOT)),'model_hash':sha(model/'model.npz'),'state_moment_weights':'filtered current p_high at signal; whole-training fit I1','full_training_intervals':int(train.sum()),'state_support':support,'state_means':mean,'state_covariances':covs,'pooled_LedoitWolf':pooled,'pbar':pbar,'state_shrinkage':'.75 weighted centered covariance + .25 pooled LW','target_per_holding_period':target,'target_annualized_sqrt52':target*np.sqrt(52),'calibration_count':len(calibration),'calibration_rule':'median training-only completed-trailing52 matched fully-invested C0 forecasts','historical_difference':'all five use prospective execution-to-execution excess-return covariance; restricted reference preserves original caps/GMV/fully-invested rule under corrected shared units/clock, not an exact historical-return replication','caps_original':np.r_[np.full(12,.2),1.],'caps_matched':np.ones(13),'H_undecided':True})
 return u,rf,path,p,rolling,mean,covs,pbar,target
def run_path(fold,variant,prepared):
 u,rf,path,p,rolling,means,covs,pbar,target=prepared;start,end=('2009-01-01','2013-12-31') if fold=='D1' else ('2014-01-01','2018-12-31');signals=pd.DatetimeIndex(path.loc[path.development,'signal_date']);orders={};targets=[];previous=None
 for s in signals:
  if s not in rolling:raise ContractError('No complete trailing risk sample at signal')
  C=rolling[s]
  if variant in ('cash_C1','cash_Cmean'):C=.75*C+.25*covariance_mixture([1-(p.loc[s] if variant=='cash_C1' else pbar),p.loc[s] if variant=='cash_C1' else pbar],means,covs)[1]
  caps=np.r_[np.full(12,.2),1.] if variant=='original_restricted_C0' else np.ones(13);shape,res=solve_gmv(C,caps);vol=float(np.sqrt(shape@C@shape));e=exposure_from_risk(target,vol) if variant.startswith('cash_') else 1.;proposed=np.r_[e*shape,1-e];w=retain_full(proposed,previous);retained=not np.array_equal(w,proposed);actual_e=float(w[:-1].sum());actual_shape=w[:-1]/actual_e if actual_e>0 else shape;actual_forecast=actual_e*float(np.sqrt(actual_shape@C@actual_shape));execution=u.index.searchsorted(s,side='right')
  if execution<len(u) and u.index[execution]<=pd.Timestamp(end):orders[u.index[execution]]=w.copy()
  targets.append({'signal':s,'execution_close':u.index[execution] if execution<len(u) else None,'proposed_exposure':e,'executed_exposure':actual_e,'intended_vol':e*vol,'post_retention_forecast_vol':actual_forecast,'common_vol_target':target,'retained_previous_full_target':retained,'risky_shape_HHI':float((actual_shape**2).sum()),'risky_shape_max_weight':float(actual_shape.max()),'cash_weight':w[-1],**res});previous=w.copy()
 h=np.r_[np.zeros(13),1.];wealth=1.;daily=[]
 for d in u.loc[start:end].index:
  h,wealth,row=daily_close(h,wealth,u.loc[d].to_numpy(),float(rf.loc[d]),target=orders.get(d));daily.append({'date':d,'wealth':wealth,'risky_exposure':float(h[:-1].sum()),'cash_weight':float(h[-1]),'holdings':h.tolist(),**row})
 dest=OUT/'conventional'/fold/variant;dest.mkdir(parents=True,exist_ok=False);pd.DataFrame(daily).to_parquet(dest/'daily_path.parquet',index=False);pd.DataFrame(targets).to_csv(dest/'signal_targets.csv',index=False);dd=pd.DataFrame(daily);rr=dd.net_return.to_numpy();gross=dd.gross_return.to_numpy();ex=rr-rf.loc[pd.DatetimeIndex(dd.date)].to_numpy();draw=dd.wealth/dd.wealth.cummax()-1
 result={'fold':fold,'variant':variant,'development_only':True,'start':start,'end':end,'dates':len(dd),'signals':len(targets),'net_total_return':float(wealth-1),'gross_compounded_return':float(np.prod(1+gross)-1),'annualized_daily_excess_vol_sqrt252':float(np.std(ex,ddof=1)*np.sqrt(252)),'max_drawdown':float(draw.min()),'mean_daily_risky_exposure':float(dd.risky_exposure.mean()),'mean_daily_cash':float(dd.cash_weight.mean()),'min_signal_exposure':min(t['executed_exposure'] for t in targets),'max_signal_exposure':max(t['executed_exposure'] for t in targets),'signal_exposure_sd':float(np.std([t['executed_exposure'] for t in targets])),'mean_risky_HHI':float(np.mean([t['risky_shape_HHI'] for t in targets])),'max_risky_shape_weight':max(t['risky_shape_max_weight'] for t in targets),'sum_risky_weight_distance':float(dd.turnover_weight_distance.sum()),'sum_fee_fractions':float(dd.fee_fraction_pretrade_wealth.sum()),'sum_fee_dollars_initialwealth_units':float(dd.fee_dollars.sum()),'retained_target_count':sum(t['retained_previous_full_target'] for t in targets),'max_KKT_residual':max(t['KKT_scaled_residual'] for t in targets),'max_financing_residual':float(dd.financing_residual.abs().max()),'all_cash_signal_count':sum(t['executed_exposure']<1e-8 for t in targets),'solver_failures':0,'target_per_holding_period':target,'no_performance_selection':True};save(dest/'RESULT.json',result);return result
def run():
 assert read(OUT/'TEST_RESULTS.json')['passed'];assert (OUT/'amendments/conventional_candidate.json').exists();reg=OUT/'CONVENTIONAL_ATTEMPTS.json'
 if reg.exists():raise RuntimeError('Retain completed/failed paths; no automatic rerun')
 results=[];rows=[];start=time.perf_counter()
 for fold in ['D1','D2']:
  prepared=prepare_fold(fold);gate=read(OUT/f'regime/MAP05/C2004_{fold}_baseline_seed11/RESULT.json')['usable_for_conventional_development'];variants=VARIANTS if gate else VARIANTS[:3]
  for variant in variants:
   if len(rows)>=10 or time.perf_counter()-start>=1200:raise RuntimeError('Conventional budget exhausted')
   row={'fold':fold,'variant':variant,'attempt':len(rows)+1,'regime_gate':gate,'status':'started','utc':datetime.datetime.now(datetime.timezone.utc).isoformat()};rows.append(row);save(reg,rows);t0=time.perf_counter()
   try:r=run_path(fold,variant,prepared);results.append(r);row['status']='completed'
   except Exception as e:row.update(status='failed',error=str(e),traceback=traceback.format_exc());save(reg,rows);save(OUT/'CONVENTIONAL_RESULTS.json',results);raise
   row['wall_seconds']=time.perf_counter()-t0;save(reg,rows);print(json.dumps(row),flush=True)
 save(OUT/'CONVENTIONAL_RESULTS.json',results);pd.DataFrame(results).to_csv(OUT/'CONVENTIONAL_RESULTS.csv',index=False);save(OUT/'CONVENTIONAL_BUDGET.json',{'paths':len(rows),'seconds':time.perf_counter()-start,'D1_C1_Cmean_disabled':True})
