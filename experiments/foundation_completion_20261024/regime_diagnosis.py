"""Saved-object diagnosis only: no HMM fit, no development-driven feature choice."""
import numpy as np,pandas as pd
from scipy.special import logsumexp
from src.regime_engines import fb_stable,t_logB_and_maha
from .common import *
from .hmm import *

def state_runs(path,dates):
 starts=np.r_[0,np.flatnonzero(path[1:]!=path[:-1])+1];ends=np.r_[starts[1:]-1,len(path)-1]
 return [{'state':int(path[a]),'first':str(pd.Timestamp(dates[a]).date()),'last':str(pd.Timestamp(dates[b]).date()),'weeks':int(b-a+1)} for a,b in zip(starts,ends)]

def diagnose_object(job):
 name=job['job_id'];d=OLD/'hmm'/name;m=dict(np.load(d/'model.npz'));inp=np.load(d/'inputs.npz');X=inp['X'];path=pd.read_parquet(d/'filtered_path.parquet');tr=path.training.to_numpy();Xt=X[tr];dates=pd.DatetimeIndex(path.loc[tr,'signal_date']);lb,maha,contribution=emissions(Xt,m['mu'],m['var'],m['nu']);ind=log_forward_backward(lb,m['A'],m['pi']);oldll,gamma,xi=fb_stable(lb,np.repeat(m['A'][None],len(Xt),axis=0),m['pi']);full=log_forward_backward(emissions(X,m['mu'],m['var'],m['nu'])[0],m['A'],m['pi']);oldp=path[['p_low','p_high']].to_numpy();dev=path.development.to_numpy();counts=ind['counts'];out=d.name;where=OUT/'saved_diagnosis'/out;where.mkdir(parents=True,exist_ok=True)
 posterior=pd.DataFrame({'date':dates,'filtered_high':ind['filtered'][:,1],'smoothed_high':ind['smoothed'][:,1],'emission_log_ratio_high_minus_low':lb[:,1]-lb[:,0]});posterior.to_csv(where/'training_posteriors.csv',index=False)
 trans=[]
 for t in range(len(Xt)-1):trans.append({'from_date':str(dates[t].date()),'to_date':str(dates[t+1].date()),'xi_00':ind['xi'][t,0,0],'xi_01':ind['xi'][t,0,1],'xi_10':ind['xi'][t,1,0],'xi_11':ind['xi'][t,1,1]})
 pd.DataFrame(trans).to_csv(where/'expected_transitions.csv',index=False)
 # Student-t likelihood is coupled across coordinates; report additive scale terms
 # and per-coordinate Mahalanobis share, not fictitious independent-t likelihoods.
 features=[]
 for j,feature in enumerate(read(OLD/'WO004_MANIFEST.json')['HMM']['feature_order'] if 'HMM' in read(OLD/'WO004_MANIFEST.json') and 'feature_order' in read(OLD/'WO004_MANIFEST.json')['HMM'] else __import__('experiments.foundation_revision_20261024.contracts',fromlist=['FEATURES']).FEATURES):
  features.append({'feature':feature,'mu_low':m['mu'][0,j],'mu_high':m['mu'][1,j],'scale_low':m['var'][0,j],'scale_high':m['var'][1,j],'mean_low_weighted_maha_contribution':np.average(contribution[:,0,j],weights=ind['smoothed'][:,0]),'mean_high_weighted_maha_contribution':np.average(contribution[:,1,j],weights=ind['smoothed'][:,1]),'abs_location_separation_in_pooled_scale':abs(m['mu'][1,j]-m['mu'][0,j])/np.sqrt(m['var'][:,j].mean())})
 pd.DataFrame(features).to_csv(where/'per_feature_diagnosis.csv',index=False)
 hard=ind['smoothed'].argmax(1);runs=state_runs(hard,dates);weight=ind['smoothed'];occupancy=weight.sum(0);ess=occupancy**2/(weight**2).sum(0);rank=lambda a:float(pd.Series(a).rank().corr(pd.Series(path.loc[path.dev_label,'next_rv'].to_numpy()).rank()))
 result={'job_id':name,'training_weeks':int(tr.sum()),'smoothed_occupancy':occupancy,'smoothed_weight_ESS':ess,'expected_transition_counts_log_domain':counts,'log_expected_transition_counts':ind['log_counts'],'transition_ML_from_saved_posteriors':counts/counts.sum(1,keepdims=True),'saved_A':m['A'],'durations':robust_duration(m['A']),'pi':m['pi'],'nu':m['nu'],'scale_min_max':[m['var'].min(),m['var'].max()],'LL_independent_log':ind['ll'],'LL_scaled':oldll,'scaled_log_smoothed_max_difference':float(abs(gamma-ind['smoothed']).max()),'scaled_log_expected_counts_max_difference':float(abs(xi.sum(0)-counts).max()),'full_filtered_saved_vs_log_max_difference':float(abs(oldp-full['filtered']).max()),'development_high_mean_log_filter':float(full['filtered'][dev,1].mean()),'development_saturation_log_filter':float(((full['filtered'][dev,1]<.01)|(full['filtered'][dev,1]>.99)).mean()),'emission_log_ratio_train_quantiles':np.quantile(lb[:,1]-lb[:,0],[0,.25,.5,.75,1]),'training_state_runs_smoothed':runs,'last_training_state':int(hard[-1]),'last52_expected_exits':[float(ind['xi'][-52:,k,1-k].sum()) for k in range(2)],'no_transition_floor':True,'initialization_dependency':'WO004 C2004 EWM/drawdown/raw start; no pre-2004 carry; not isolated causal comparison of history','upstream_files_unchanged':sha(d/'model.npz')==next(c['model_sha256'] for c in read(OLD/'POSTFIT_CHECKS.json')['rows'] if c['job_id']==name)}
 save(where/'DIAGNOSIS.json',result);return clean(result)

def run():
 rows=[diagnose_object(j) for j in read(OLD/'WO004_MANIFEST.json')['jobs']];save(OUT/'SAVED_HMM_DIAGNOSIS.json',rows)
 summary=[{'job_id':r['job_id'],'high_training_occupancy':r['smoothed_occupancy'][1],'high_ESS':r['smoothed_weight_ESS'][1],'exit_01':r['expected_transition_counts_log_domain'][0][1],'exit_10':r['expected_transition_counts_log_domain'][1][0],'log_filter_difference':r['full_filtered_saved_vs_log_max_difference'],'LL_difference':r['LL_independent_log']-r['LL_scaled'],'high_scale_minmax':r['scale_min_max'],'nu':r['nu'],'last_runs':r['training_state_runs_smoothed'][-3:]} for r in rows];save(OUT/'SAVED_DIAGNOSIS_SUMMARY.json',summary);print(json.dumps(summary,indent=2))
