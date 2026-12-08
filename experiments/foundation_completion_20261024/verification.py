"""Evidence-only readback, independent arithmetic and extended-precision filtering."""
import numpy as np,pandas as pd
import decimal
from scipy.special import gammaln
from src.regime_engines import t_logB_and_maha,fb_stable
from .common import *
from .hmm import log_forward_backward,emissions
from experiments.foundation_revision_20261024.conventional import covariance_mixture
from sklearn.covariance import LedoitWolf

def independent_longdouble_filter(logB,log_A,log_pi):
 LD=np.longdouble;B=np.exp(logB.astype(LD)-logB.max(1).astype(LD)[:,None]);A=np.exp(log_A.astype(LD));pi=np.exp(log_pi.astype(LD));a=np.empty_like(B);a[0]=pi*B[0];a[0]/=a[0].sum()
 for t in range(1,len(B)):
  a[t]=np.sum(a[t-1,:,None]*A,axis=0)*B[t];den=a[t].sum()
  if den<=0:raise ArithmeticError('Independent longdouble underflow; verification unavailable')
  a[t]/=den
 return np.asarray(a,float)
def independent_decimal_filter(logB,log_A,log_pi):
 # Windows longdouble aliases float64. Decimal has a wide exponent range and
 # independent probability arithmetic, rather than another logsumexp recursion.
 with decimal.localcontext() as ctx:
  ctx.prec=80;D=decimal.Decimal;T,K=logB.shape;A=[[D(float(log_A[i,j])).exp() for j in range(K)] for i in range(K)];previous=[D(float(x)).exp() for x in log_pi];out=[]
  for t in range(T):
   shifted=[D(float(logB[t,k]-logB[t].max())).exp() for k in range(K)];pred=previous if t==0 else [sum(previous[i]*A[i][j] for i in range(K)) for j in range(K)];row=[pred[k]*shifted[k] for k in range(K)];total=sum(row);previous=[x/total for x in row];out.append([float(x) for x in previous])
 return np.asarray(out)

def run():
 model_checks=[];paired=[];paths={}
 for r in read(OUT/'HMM_RESULTS.json'):
  d=OUT/'regime'/r['kind']/r['job_id'];m=dict(np.load(d/'model.npz'));inp=np.load(d/'inputs.npz');X=inp['X'];path=pd.read_parquet(d/'filtered_path.parquet');tr=path.training.to_numpy();lb,_=t_logB_and_maha(X,m['mu'],m['var'],m['nu']);own=emissions(X,m['mu'],m['var'],m['nu'])[0];emission_error=float(abs(lb-own).max());ind=independent_decimal_filter(lb,m['log_A'],m['log_pi']);error=float(abs(ind-path[['p_low','p_high']].to_numpy()).max());assert error<1e-11 and emission_error<1e-11
  final=log_forward_backward(lb[tr],m['A'],m['pi'],log_A=m['log_A'],log_pi=m['log_pi']);num=final['counts']+r['pseudocount'];fixed_error=float(abs(num/num.sum(1,keepdims=True)-m['A']).max());model_checks.append({'job_id':r['job_id'],'kind':r['kind'],'emission_error_vs_retained_engine':emission_error,'independent_decimal80_filter_error':error,'returned_LL_error':abs(final['ll']-r['final_data_ll']),'transition_fixedpoint_residual':fixed_error,'all_before2019':str(path.signal_date.max().date())<='2018-12-31'});paths[(r['kind'],r['fold'],r['additional_macro_week_delay'],r['seed'])]=path
 for kind in ['LOG_REFERENCE','MAP05']:
  for fold in ['D1','D2']:
   for seed in [11,23]:
    a=paths[(kind,fold,False,seed)];b=paths[(kind,fold,True,seed)];ms=a.development;delta=abs(a.loc[ms,'p_high'].to_numpy()-b.loc[ms,'p_high'].to_numpy());paired.append({'kind':kind,'fold':fold,'comparison':'macro_delay','seed':seed,'mean_absolute':float(delta.mean()),'maximum':float(delta.max()),'hard_disagreement':float(((a.loc[ms,'p_high']>=.5).to_numpy()!=(b.loc[ms,'p_high']>=.5).to_numpy()).mean())})
   for delay in [False,True]:
    a=paths[(kind,fold,delay,11)];b=paths[(kind,fold,delay,23)];paired.append({'kind':kind,'fold':fold,'comparison':'seed','delay':delay,'maximum':float(abs(a.p_high-b.p_high).max())})
 save(OUT/'INDEPENDENT_HMM_CHECKS.json',{'passed':True,'rows':model_checks,'verification_arithmetic':'stdlib Decimal80 probability recursion; NumPy longdouble aliases double on this Windows build','no_fits':True});pd.DataFrame(paired).to_csv(OUT/'PAIRED_REGIME_DIAGNOSTICS.csv',index=False)
 u=pd.read_parquet(OLD/'data/C2004/daily_risky.parquet');rf=pd.read_parquet(OLD/'data/C2004/daily_factors.parquet').risk_free_return;checks=[]
 for r in read(OUT/'CONVENTIONAL_RESULTS.json'):
  d=OUT/'conventional'/r['fold']/r['variant'];path=pd.read_parquet(d/'daily_path.parquet');h=np.r_[np.zeros(13),1.];V=1.;err=feeerr=0.;date_index=pd.DatetimeIndex(path.date);assert date_index.is_unique and date_index.is_monotonic_increasing
  for row in path.itertuples(index=False):
   gross=float(h@np.r_[u.loc[row.date].to_numpy(),rf.loc[row.date]]);pre=h*np.r_[1+u.loc[row.date].to_numpy(),1+rf.loc[row.date]]/(1+gross);post=np.asarray(row.posttrade);c=.001*float(abs(post[:13]-pre[:13]).sum());feeerr=max(feeerr,abs(c-row.fee_fraction_pretrade_wealth));V=V*(1+gross)*(1-c);err=max(err,abs(V-row.wealth));h=post
  assert err<1e-10 and feeerr<1e-12
  train=read(OUT/'conventional'/r['fold']/'TRAINING_CONSTRUCTION.json');forecasts=pd.read_csv(OUT/'conventional'/r['fold']/'trailing_risk_forecasts.csv',parse_dates=['signal','last_observed_interval_end']);assert bool((forecasts.last_observed_interval_end<=forecasts.signal).all());cal=forecasts[forecasts.signal<=pd.Timestamp(train['cutoff'])];assert abs(np.median(cal.matched_C0_forecast_vol)-train['target_per_holding_period'])<1e-15
  target=pd.read_csv(d/'signal_targets.csv');caperr=0
  if r['variant']=='original_restricted_C0':
   # Signal targets are recorded as post-trade normalized weights in the daily ledger.
   selected=path[path.date.isin(pd.to_datetime(target.execution_close))]
   caperr=max(max(np.max(np.asarray(w)[:12]-.2),0) for w in selected.posttrade);assert caperr<1e-8
  checks.append({'fold':r['fold'],'variant':r['variant'],'independent_wealth_max_error':err,'independent_E1_max_error':feeerr,'restricted_target_cap_error':caperr,'trailing_intervals_fully_observed':True,'training_target_median_reconstructed':True,'first_market_date':str(date_index.min().date()),'last_market_date':str(date_index.max().date()),'no_final_period':bool(date_index.max()<=pd.Timestamp('2018-12-31'))})
 save(OUT/'INDEPENDENT_CONVENTIONAL_CHECKS.json',{'passed':True,'paths':checks,'new_allocation_paths':0})
 learning=[]
 for rec in read(OUT/'LEARNING_ATTEMPTS.json'):
  d=OUT/'learning'/f'{rec["attempt"]:02d}_{rec["arm"]}';res=read(d/'RESULT.json');guards=pd.read_csv(d/'gradient_guards.csv');assert len(guards)==res['physical_update_cycles']*3;assert guards.select_dtypes('number').notna().all().all();learning.append({'arm':rec['arm'],'main_updates':res['main_updates'],'physical_updates':res['physical_update_cycles'],'guard_rows':len(guards),'sampled_RSS_bytes':res['sampled_peak_RSS_bytes'],'process_peak_bytes':res['process_peak_working_set_bytes'],'setup_seconds_excludes_import':res['setup_seconds'],'update_seconds':res['update_seconds'],'worker_wall_seconds_includes_import':rec['wall_seconds'],'body_total_seconds':res['total_seconds'],'initial_networks':res['initial_network_hashes'],'initial_holdings':res['initial_holdings'],'initial_signals':res['initial_signals'],'streams':res['random_stream_seeds']})
 for r in learning[1:]:
  for k in ['initial_networks','initial_holdings','initial_signals','streams']:assert r[k]==learning[0][k]
 save(OUT/'LEARNING_READBACK_CHECKS.json',{'passed':True,'cross_arm_initial_conditions_identical':True,'actual_physical_updates':sum(r['physical_updates'] for r in learning),'rows':learning,'new_learning_updates':0})
 print('Independent HMM, all eight conventional ledgers and learning guard/readback checks passed; no fits or learning.')
