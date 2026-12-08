"""Reconstruct every saved object, including failed report serialization, without fitting."""
import json,pathlib,hashlib
import numpy as np
import pandas as pd
from scipy.special import gammaln,logsumexp
from .contracts import FEATURES

def clean(v):
 if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
 if isinstance(v,list):return [clean(x) for x in v]
 if isinstance(v,(np.generic,)):return clean(v.item())
 if isinstance(v,float) and not np.isfinite(v):return None
 return v

def verify(root,out):
 m=json.loads((out/'WO004_MANIFEST.json').read_text());d=out/'data'/'C2004';raw=pd.read_parquet(d/'weekly_X.parquet');cal=pd.read_parquet(d/'weekly_calendar.parquet');daily=pd.read_parquet(d/'daily_risky.parquet');results=[];checks=[];feature_rows=[];paths={};iterations=[]
 for job in m['jobs']:
  dest=out/'hmm'/job['job_id'];path=pd.read_parquet(dest/'filtered_path.parquet');a=dict(np.load(dest/'model.npz'));t=dict(np.load(dest/'X_transform.npz'));inp=dict(np.load(dest/'inputs.npz'));trace=json.loads((dest/'trace.json').read_text());x=raw.copy()
  if job['additional_macro_week_delay']:x.loc[:,['vix','credit','term']]=x[['vix','credit','term']].shift(1)
  dates=pd.DatetimeIndex(path.signal_date);xx=x.loc[dates,list(FEATURES)].to_numpy();X=(np.clip(xx,t['lower'],t['upper'])-t['mean'])/t['scale'];np.testing.assert_array_equal(X,inp['X']);tm=path.training.to_numpy();dm=path.development.to_numpy();tl=path.train_label.to_numpy();dl=path.dev_label.to_numpy();F=17
  def filter_ind(X,return_ll=False):
   ell=np.empty((len(X),2))
   for k in range(2):
    nu=a['nu'][k];v=a['var'][k];delta=((X-a['mu'][k])**2/v).sum(1);ell[:,k]=gammaln((nu+F)/2)-gammaln(nu/2)-F/2*np.log(nu*np.pi)-.5*np.log(v).sum()-(nu+F)/2*np.log1p(delta/nu)
   e=np.exp(ell-ell.max(1,keepdims=True));q=np.empty_like(e);q[0]=a['pi']*e[0];c=q[0].sum();ll=np.log(c)+ell[0].max();q[0]/=c
   for i in range(1,len(X)):
    q[i]=(q[i-1]@a['A'])*e[i];c=q[i].sum();ll+=np.log(c)+ell[i].max();q[i]/=c
   return (q,float(ll)) if return_ll else q
  p=filter_ind(X);err=float(abs(p-path[['p_low','p_high']].to_numpy()).max());assert err<1e-12;n=int(tm.sum());pref=float(abs(filter_ind(X[:n])-p[:n]).max());future=X.copy();future[n:]+=10;pert=float(abs(filter_ind(future)[:n]-p[:n]).max());assert pref<1e-12 and pert<1e-12
  assert tuple(t['feature_order'])==FEATURES
  for elig,cut in [(tl,job['cutoff']),(dl,job['development_end'])]:assert pd.to_datetime(path.loc[elig,'target_end']).max()<=pd.Timestamp(cut)
  assert daily.index.min()==pd.Timestamp('2004-01-02') and daily.index.max()<=pd.Timestamp('2018-12-31');assert dates.min()>=pd.Timestamp('2004-07-09')
  fit=x.loc[dates[tm],list(FEATURES)];lo=fit.quantile(.01);hi=fit.quantile(.99);cl=fit.clip(lo,hi,axis=1);np.testing.assert_array_equal(cl.mean().to_numpy(),t['mean']);np.testing.assert_array_equal(cl.std(ddof=0).replace(0,1).to_numpy(),t['scale'])
  final_ll=filter_ind(X[tm],True)[1];current=cal.loc[dates,'weekly_rv'].to_numpy();risk=[float(np.average(current[tm],weights=p[tm,k])) for k in range(2)];assert risk[0]<risk[1];mean=p[tm,1].mean();sd=p[tm,1].std();assert sd>1e-12;np.testing.assert_allclose((p[:,1]-mean)/sd,path.z,atol=1e-14)
  target=path.next_rv.to_numpy();rho=lambda v:float(pd.Series(v[dl]).rank().corr(pd.Series(target[dl]).rank()))
  stats={}
  for name,ms in [('training',tm),('development',dm)]:
   pp=p[ms];stats[name]={'rows':int(ms.sum()),'high_hard_share':float((pp[:,1]>=.5).mean()),'mean_p_high':float(pp[:,1].mean()),'p_high_sd':float(pp[:,1].std()),'entropy':float(-(pp*np.log(np.clip(pp,1e-300,1))).sum(1).mean()),'saturation':float(((pp[:,1]<.01)|(pp[:,1]>.99)).mean()),'exact_zeros':int((pp==0).sum()),'exact_ones':int((pp==1).sum())}
   for k,c in enumerate(FEATURES):feature_rows.append({'job_id':job['job_id'],'partition':name,'feature':c,'below_lower':float((xx[ms,k]<t['lower'][k]).mean()),'above_upper':float((xx[ms,k]>t['upper'][k]).mean()),'max_abs_standardized':float(abs(X[ms,k]).max())})
  threshold=float(path.loc[tl,'next_rv'].quantile(.8));ev=target>threshold;q=np.array([np.average(ev[tl],weights=p[tl,k]) for k in range(2)]);z=(p[:,1]-mean)/sd;eq=[]
  for name,v in [('S1',(p@a['A'])@q),('S2',p@q),('S3',p[:,1]),('S4',(p@a['A'])[:,1])]:
   s=float(v[tm].std());norm=(v-v[tm].mean())/s if s>1e-12 else np.full(len(v),np.nan);eq.append({'formula':name,'training_scale':s,'degenerate':s<=1e-12,'positive_orientation':bool(np.corrcoef(v,p[:,1])[0,1]>0) if s>1e-12 else None,'max_difference':float(abs(norm-z).max()) if s>1e-12 else None,'float32_equal':bool(np.array_equal(norm.astype(np.float32),z.astype(np.float32))) if s>1e-12 else False})
  conv=trace[-1]['signed_change'] is not None and abs(trace[-1]['signed_change'])<1e-5;absorbing=bool((np.diag(a['A'])>=1).any());valid=all(np.isfinite(v).all() for v in a.values()) and (a['var']>0).all() and np.max(abs(a['A'].sum(1)-1))<1e-10
  r={**job,'attempt_status':next(v['status'] for v in json.loads((out/'HMM_ATTEMPTS.json').read_text()) if v['job_id']==job['job_id']),'diagnostics_recovered_without_refit':not (dest/'result.json').exists(),'fit_valid':bool(valid),'converged':bool(conv),'iterations':len(trace),'capped':len(trace)==200 and not conv,'last_pre_update_ll':trace[-1]['pre_update_ll'],'signed_last_change':trace[-1]['signed_change'],'final_parameter_ll_independent':final_ll,'material_decrease_count':sum(t['signed_change'] is not None and t['signed_change']< -1e-5 for t in trace),'A':a['A'].tolist(),'durations':[float(1/(1-v)) if v<1 else None for v in np.diag(a['A'])],'duration_infinite':[bool(v>=1) for v in np.diag(a['A'])],'absorbing_transition_state':absorbing,'active_integration_allowed':bool(conv and valid and not absorbing),'training_rv_orientation':risk,'p_high_mean':float(mean),'p_high_sd':float(sd),'stats':stats,'spearman':rho(p[:,1]),'rv21_reference':rho(path.market_log_rv21.to_numpy()),'dev_labels':int(dl.sum()),'score_equivalence':eq,'nonfinite_probability_cells':int((~np.isfinite(p)).sum()),'training_stress_calm':[int((target[tl]>threshold).sum()),int((target[tl]<=path.loc[tl,'next_rv'].quantile(.2)).sum())]}
  r['rounded_unit_self_transition']=r['duration_infinite'];r['exact_absorbing_state']=[bool(a['A'][k,1-k]==0) for k in range(2)];r['log10_duration_from_exit_probability']=[float(-np.log10(a['A'][k,1-k])) if a['A'][k,1-k]>0 else None for k in range(2)];r=clean(r);results.append(r);paths[job['job_id']]=path
  if r['diagnostics_recovered_without_refit']:(dest/'RECOVERED_DIAGNOSTICS.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8')
  checks.append({'job_id':job['job_id'],'filter_error':err,'prefix_error':pref,'future_perturbation_error':pert,'cutoffs_passed':True,'raw_initialization_excludes1992':True,'model_sha256':hashlib.sha256((dest/'model.npz').read_bytes()).hexdigest()})
  for trr in trace:iterations.append({'job_id':job['job_id'],**trr})
 pd.DataFrame(iterations).to_csv(out/'hmm_iteration_diagnostics.csv',index=False);pd.DataFrame(feature_rows).to_csv(out/'feature_clipping_diagnostics.csv',index=False)
 flat=[]
 for r in results:flat.append({**{k:r[k] for k in ['job_id','fold','seed','additional_macro_week_delay','attempt_status','diagnostics_recovered_without_refit','fit_valid','converged','iterations','capped','absorbing_transition_state','active_integration_allowed','spearman','rv21_reference','dev_labels','signed_last_change','final_parameter_ll_independent','material_decrease_count']},**{'dev_'+k:v for k,v in r['stats']['development'].items()},'low_duration':r['durations'][0],'high_duration':r['durations'][1]})
 pd.DataFrame(flat).to_csv(out/'HMM_DIAGNOSTICS.csv',index=False);(out/'HMM_DIAGNOSTICS.json').write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf-8')
 pairs=[]
 for fold in ['D1','D2']:
  for delay in [False,True]:
   ids=[r['job_id'] for r in results if r['fold']==fold and r['additional_macro_week_delay']==delay];a,b=[paths[i] for i in ids];diff=abs(a.p_high-b.p_high);pairs.append({'kind':'seeds','fold':fold,'delay':delay,'mean_abs_difference':float(diff.mean()),'max_abs_difference':float(diff.max()),'hard_disagreement':float(((a.p_high>=.5)!=(b.p_high>=.5)).mean())})
  for seed in [11,23]:
   a=paths[f'C2004_{fold}_baseline_seed{seed}'];b=paths[f'C2004_{fold}_delay1w_seed{seed}'];assert np.array_equal(a.signal_date,b.signal_date);ms=a.development;diff=abs(a.loc[ms,'p_high'].to_numpy()-b.loc[ms,'p_high'].to_numpy());pairs.append({'kind':'macro_delay','fold':fold,'seed':seed,'mean_abs_difference':float(diff.mean()),'max_abs_difference':float(diff.max()),'hard_disagreement':float(((a.loc[ms,'p_high'].to_numpy()>=.5)!=(b.loc[ms,'p_high'].to_numpy()>=.5)).mean())})
 pd.DataFrame(pairs).to_csv(out/'paired_hmm_differences.csv',index=False);(out/'POSTFIT_CHECKS.json').write_text(json.dumps({'passed':True,'rows':checks,'no_fits':True},indent=2),encoding='utf-8');print(json.dumps(flat,indent=2,allow_nan=False))
