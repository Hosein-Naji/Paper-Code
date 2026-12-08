import inspect,sys,time,json
import numpy as np
import pandas as pd
from src.regime_engines import StudentTHMMDiagonal
from .data import NamedTransform
from .contracts import FEATURES,B_NAMES,ContractError

def fit_diagnostic(x,b,cal,mask,job,dest):
 dest.mkdir(parents=True,exist_ok=False);tr=mask.train.to_numpy(bool);dev=mask.development.to_numpy(bool);tl=mask.train_label.to_numpy(bool);dl=mask.development_label.to_numpy(bool)
 x=x.copy()
 if job['additional_macro_week_delay']:
  x.loc[:,['vix','credit','term']]=x[['vix','credit','term']].shift(1)
  # Common exact fit/diagnostic rows drop first week for baseline as well, prospectively.
 valid=x.notna().all(axis=1).to_numpy()&cal.week_complete.to_numpy(bool)&(x.index<=job['development_end']);tr&=mask.common_eligible.to_numpy(bool);valid&=mask.common_eligible.to_numpy(bool)
 dates=x.index[valid];tm=tr[valid];dm=dev[valid];tlm=tl[valid];dlm=dl[valid]
 tx=NamedTransform(FEATURES).fit(x.loc[tr,list(FEATURES)],job['cutoff']);X=tx.apply(x.loc[valid,list(FEATURES)]);tb=NamedTransform(B_NAMES).fit(b.loc[tr,list(B_NAMES)],job['cutoff']);B=tb.apply(b.loc[valid,list(B_NAMES)])
 model=StudentTHMMDiagonal(2,n_iter=200,tol=1e-5,random_state=job['seed'],nu_init=8,nu_min=2.1,nu_max=200,estimate_nu=True)
 lines,st=inspect.getsourcelines(StudentTHMMDiagonal.fit);watch=st+next(i for i,l in enumerate(lines) if 'if abs(ll - prev)' in l);trace=[]
 def observe(frame,event,arg):
  if frame.f_code is not StudentTHMMDiagonal.fit.__code__:return None
  if event=='line' and frame.f_lineno==watch:
   v=frame.f_locals;trace.append({'iteration':int(v['_'])+1,'pre_update_ll':float(v['ll']),'signed_change':float(v['ll']-v['prev']) if np.isfinite(v['prev']) else None})
  return observe
 start=time.perf_counter();sys.settrace(observe)
 try:model.fit(X[tm])
 finally:sys.settrace(None)
 p0=model.filtered(X);rv=cal.loc[dates,'weekly_rv'].to_numpy();risks=np.array([np.average(rv[tm],weights=p0[tm,k]) for k in range(2)]);order=np.argsort(risks);arrays={'pi':model.pi[order],'A':model.A[np.ix_(order,order)],'mu':model.mu[order],'var':model.var[order],'nu':model.nu[order]};aligned=StudentTHMMDiagonal(2)
 for k,v in arrays.items():setattr(aligned,k,v)
 p=aligned.filtered(X);mean=p[tm,1].mean();sd=p[tm,1].std(ddof=0)
 if not np.isfinite(sd) or sd<=1e-12:raise ContractError('Degenerate high-state representation')
 z=(p[:,1]-mean)/sd;final_ll=float(aligned.score(X[tm]));conv=trace[-1]['signed_change'] is not None and abs(trace[-1]['signed_change'])<1e-5
 validfit=all(np.isfinite(v).all() for v in arrays.values()) and (arrays['var']>0).all() and np.max(abs(p.sum(1)-1))<1e-10 and (p>=0).all() and (arrays['A']>=0).all() and np.max(abs(arrays['A'].sum(1)-1))<1e-10 and (arrays['nu']>=2.1).all() and (arrays['nu']<=200).all()
 np.savez(dest/'model.npz',**arrays);np.savez(dest/'X_transform.npz',**tx.arrays());np.savez(dest/'B_transform.npz',**tb.arrays());np.savez(dest/'inputs.npz',X=X,B=B,z=z)
 path=pd.DataFrame({'signal_date':dates,'training':tm,'development':dm,'train_label':tlm,'dev_label':dlm,'p_low':p[:,0],'p_high':p[:,1],'z':z,'next_rv':cal.loc[dates,'next_rv'].to_numpy(),'target_end':cal.loc[dates,'target_end'].to_numpy(),'market_log_rv21':x.loc[dates,'market_log_rv21'].to_numpy()});path.to_parquet(dest/'filtered_path.parquet',index=False)
 rho=lambda a,b:float(pd.Series(a).rank().corr(pd.Series(b).rank()))
 stats={}
 for name,ms in [('training',tm),('development',dm)]:
  q=p[ms];stats[name]={'n':int(ms.sum()),'high_share':float((q[:,1]>=.5).mean()),'entropy':float(-(q*np.log(np.clip(q,1e-300,1))).sum(1).mean()),'saturation':float(((q[:,1]<.01)|(q[:,1]>.99)).mean()),'exact_zeros':int((q==0).sum()),'exact_ones':int((q==1).sum()),'X_cells_beyond_clip':float(((x.loc[dates,list(FEATURES)].to_numpy()[ms]<tx.lower.to_numpy())|(x.loc[dates,list(FEATURES)].to_numpy()[ms]>tx.upper.to_numpy())).mean())}
 threshold=float(cal.loc[tl,'next_rv'].quantile(.8));target=path.next_rv.to_numpy();event=target>threshold;q=np.array([np.average(event[tlm],weights=p[tlm,k]) for k in range(2)]);eq=[]
 for name,a in [('S1',(p@arrays['A'])@q),('S2',p@q),('S3',p[:,1]),('S4',(p@arrays['A'])[:,1])]:
  scale=float(a[tm].std());norm=(a-a[tm].mean())/scale if scale>1e-12 else np.full(len(a),np.nan);eq.append({'formula':name,'scale':scale,'max_abs_difference_from_standardized_p_high':float(abs(norm-z).max()) if np.isfinite(norm).all() else None,'positive_orientation':bool(np.corrcoef(a,p[:,1])[0,1]>.999999),'float32_equal':bool(np.array_equal(norm.astype(np.float32),z.astype(np.float32)))})
 result={**job,'fit_valid':bool(validfit),'converged':bool(conv),'iterations':len(trace),'capped':len(trace)==200 and not conv,'final_parameter_ll':final_ll,'last_pre_update_ll':trace[-1]['pre_update_ll'],'signed_last_change':trace[-1]['signed_change'],'material_decreases':sum(t['signed_change'] is not None and t['signed_change']< -1e-5 for t in trace),'training_rv_orientation':risks[order].tolist(),'A':arrays['A'].tolist(),'duration':[float(1/(1-v)) if v<1 else None for v in np.diag(arrays['A'])],'duration_infinite':[bool(v>=1) for v in np.diag(arrays['A'])],'p_high_mean':float(mean),'p_high_sd':float(sd),'stats':stats,'spearman':rho(p[dlm,1],target[dlm]),'rv21_reference':rho(path.market_log_rv21.to_numpy()[dlm],target[dlm]),'dev_labels':int(dlm.sum()),'train_labels':int(tlm.sum()),'score_equivalence':eq,'seconds':time.perf_counter()-start,'scientific_ready':False,'training_generated_states':'fold-fitted, not point-in-time at earlier train rows'}
 def clean(v):
  if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
  if isinstance(v,list):return [clean(x) for x in v]
  if isinstance(v,float) and not np.isfinite(v):return None
  return v
 result=clean(result);result['integration_usable']=bool(conv and validfit and not any(result['duration_infinite']))
 result['rounded_unit_self_transition']=result['duration_infinite'];result['exact_absorbing_state']=[bool(arrays['A'][k,1-k]==0) for k in range(2)];result['log10_duration_from_exit_probability']=[float(-np.log10(arrays['A'][k,1-k])) if arrays['A'][k,1-k]>0 else None for k in range(2)]
 (dest/'trace.json').write_text(json.dumps(trace,indent=2),encoding='utf-8');(dest/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
 if not conv or not validfit:raise ContractError('Capped/invalid HMM saved but not accepted for active integration')
 return result
