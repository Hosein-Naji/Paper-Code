import sys,subprocess,time,datetime,traceback
import numpy as np,pandas as pd
from .common import *
from .hmm import *

def worker(job_id,kind):
 job=next(j for j in read(OLD/'WO004_MANIFEST.json')['jobs'] if j['job_id']==job_id);src=OLD/'hmm'/job_id;dest=OUT/'regime'/kind/job_id;dest.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
 try:
  inp=np.load(src/'inputs.npz');X=inp['X'];path=pd.read_parquet(src/'filtered_path.parquet');tr=path.training.to_numpy(bool);dev=path.development.to_numpy(bool);dl=path.dev_label.to_numpy(bool);pseudocount=.5 if kind=='MAP05' else 0.;m=LogStudentHMM(job['seed'],pseudocount).fit(X[tr]);pre=m.infer(X);rv=pd.read_parquet(OLD/'data/C2004/weekly_calendar.parquet').loc[pd.DatetimeIndex(path.signal_date),'weekly_rv'].to_numpy();risks=np.array([np.average(rv[tr],weights=pre['filtered'][tr,k]) for k in range(2)]);order=np.argsort(risks)
  for k in ['pi','mu','var','nu','log_pi']:setattr(m,k,getattr(m,k)[order])
  m.A=m.A[np.ix_(order,order)];m.log_A=m.log_A[np.ix_(order,order)];train=m.infer(X[tr]);full=m.infer(X);p=full['filtered'];sd=p[tr,1].std();mean=p[tr,1].mean();z=(p[:,1]-mean)/sd;counts=train['counts'];g=train['smoothed'];ess=g.sum(0)**2/(g*g).sum(0);exits=np.array([counts[0,1],counts[1,0]]);separation=max(risks)/min(risks);dev_changes=int(np.count_nonzero(np.diff(p[dev,1]>=.5)))
  valid=all(np.isfinite(v).all() for k,v in m.arrays().items()) and (m.var>0).all() and sd>1e-12 and np.max(abs(p.sum(1)-1))<1e-10
  decrease=[t for t in m.trace if t['objective_change'] is not None and t['objective_change']< -1e-5]
  # Training-supported inference gate fixed in the pre-run amendment: expected
  # exit support >=2 each, state ESS>=20, risk ratio>=1.25; convergence/objective.
  train_supported=bool((exits>=2).all() and (ess>=20).all() and separation>=1.25)
  usable=bool(valid and m.converged and not decrease and train_supported and p[dev,1].std()>1e-8 and dev_changes>0)
  eq=m.infer(X[:int(tr.sum())]);prefix_error=float(abs(eq['filtered']-p[tr]).max());pert=X.copy();pert[~tr]+=10;future_error=float(abs(m.infer(pert)['filtered'][tr]-p[tr]).max());assert prefix_error<1e-12 and future_error<1e-12
  newpath=path.copy();newpath['p_low']=p[:,0];newpath['p_high']=p[:,1];newpath['z']=z;newpath.to_parquet(dest/'filtered_path.parquet',index=False);np.savez(dest/'model.npz',**m.arrays());np.savez(dest/'inputs.npz',X=X,B=inp['B'],z=z);save(dest/'trace.json',m.trace)
  rho=lambda a:float(pd.Series(a).rank().corr(pd.Series(path.loc[dl,'next_rv'].to_numpy()).rank()))
  result={**job,'kind':kind,'pseudocount':pseudocount,'prior_alpha':1+pseudocount,'converged':m.converged,'iterations':len(m.trace),'capped':not m.converged and len(m.trace)==200,'valid':bool(valid),'final_objective':m.trace[-1]['objective'],'final_data_ll':m.trace[-1]['data_log_likelihood'],'final_log_prior':m.trace[-1]['transition_log_prior_without_constant'],'material_objective_decreases':decrease,'training_risk_by_state':risks[order],'training_smoothed_ESS':ess,'training_smoothed_occupancy':g.sum(0),'expected_transition_counts':counts,'A':m.A,'log_A':m.log_A,'durations_display_matrix':robust_duration(m.A),'durations_log_parameters':duration_from_log_transition(m.log_A),'nu':m.nu,'scale_range':[m.var.min(),m.var.max()],'training_p_high_sd':sd,'dev_high_share':float((p[dev,1]>=.5).mean()),'dev_sd':float(p[dev,1].std()),'dev_hard_state_changes':dev_changes,'dev_saturation':float(((p[dev,1]<.01)|(p[dev,1]>.99)).mean()),'rank_association':rho(p[dl,1]),'raw_RV21_rank':rho(path.loc[dl,'market_log_rv21'].to_numpy()),'training_support_gate':train_supported,'usable_for_conventional_development':usable,'prefix_error':prefix_error,'future_perturbation_error':future_error,'seconds':time.perf_counter()-start,'input_sha256':sha(src/'inputs.npz'),'no_post2018':True};save(dest/'RESULT.json',result);print(json.dumps(clean(result)),flush=True)
 except Exception as e:save(dest/'FAILURE.json',{'error':str(e),'traceback':traceback.format_exc(),'seconds':time.perf_counter()-start});raise

def run():
 assert read(OUT/'TEST_RESULTS.json')['passed'];assert (OUT/'amendments/regime_repair_and_MAP05.json').exists();reg=OUT/'HMM_ATTEMPTS.json'
 if reg.exists():raise RuntimeError('Preserve attempts; explicit repair amendment required before dispatch changes')
 jobs=read(OLD/'WO004_MANIFEST.json')['jobs'];rows=[];total=0
 for kind in ['LOG_REFERENCE','MAP05']:
  for job in jobs:
   if len(rows)>=16 or total>=1800:break
   row={'attempt':len(rows)+1,'job_id':job['job_id'],'kind':kind,'status':'started','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'code_hashes':code_hashes()};rows.append(row);save(reg,rows);t0=time.perf_counter()
   try:
    p=subprocess.run([sys.executable,'-B','-m',__name__,job['job_id'],kind],cwd=ROOT,capture_output=True,text=True,timeout=min(180,1800-total));stem=f'hmm_{len(rows):02d}_{kind}_{job["job_id"]}';(OUT/(stem+'_stdout.log')).write_text(p.stdout,encoding='utf-8');(OUT/(stem+'_stderr.log')).write_text(p.stderr,encoding='utf-8');row.update(status='completed' if p.returncode==0 else 'failed',exit_code=p.returncode)
   except subprocess.TimeoutExpired as e:row.update(status='timeout',error=str(e))
   row['wall_seconds']=time.perf_counter()-t0;total+=row['wall_seconds'];save(reg,rows);print(json.dumps({k:v for k,v in row.items() if k!='code_hashes'}),flush=True)
   if row['status']!='completed':save(OUT/'HMM_BUDGET.json',{'attempts':len(rows),'seconds':total});return
 results=[read(OUT/'regime'/r['kind']/r['job_id']/'RESULT.json') for r in rows if r['status']=='completed'];save(OUT/'HMM_RESULTS.json',results);save(OUT/'HMM_BUDGET.json',{'attempts':len(rows),'seconds':total});pd.DataFrame([{k:r[k] for k in ['job_id','kind','iterations','converged','final_data_ll','final_log_prior','final_objective','training_support_gate','usable_for_conventional_development','dev_high_share','dev_saturation','dev_hard_state_changes','rank_association','raw_RV21_rank']} for r in results]).to_csv(OUT/'HMM_RESULTS.csv',index=False)
if __name__=='__main__':worker(sys.argv[1],sys.argv[2])
