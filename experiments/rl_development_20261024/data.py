import numpy as np,pandas as pd
from .common import *
from experiments.foundation_revision_20261024.contracts import FEATURES,B_NAMES,OBS_NAMES,SLEEVES,LearningConfig
from experiments.foundation_revision_20261024.environment import SignalEnvironment
from experiments.foundation_completion_20261024.hmm import emissions,log_forward_backward
SOURCES=[MODEL/'model.npz',MODEL/'inputs.npz',MODEL/'filtered_path.parquet',MODEL/'RESULT.json',F4/'hmm/C2004_D2_baseline_seed11/X_transform.npz',F4/'hmm/C2004_D2_baseline_seed11/B_transform.npz']+list((F4/'data/C2004').glob('*'))+[F5/'conventional/D2/TRAINING_CONSTRUCTION.json',F5/'conventional/D2/holding_return_calendar.csv',F5/'conventional/D2/holding_excess_returns.parquet']
def source_hashes():
 files=SOURCES[:]
 for name in ['original_restricted_C0','matched_fully_invested_C0','cash_C0','cash_C1','cash_Cmean']:files.extend((F5/'conventional/D2'/name).glob('*'))
 return {str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in files if p.is_file()}
class Panel:
 def __init__(self):
  self.path=pd.read_parquet(MODEL/'filtered_path.parquet');self.dates=pd.DatetimeIndex(self.path.signal_date);self.train=self.path.training.to_numpy(bool);self.valid=self.path.development.to_numpy(bool);self.inp=dict(np.load(MODEL/'inputs.npz'));self.B=self.inp['B'];self.X=self.inp['X'];p=self.path.p_high.to_numpy();self.z=(p-p[self.train].mean())/p[self.train].std(ddof=0)
  np.testing.assert_allclose(self.z,self.inp['z'],atol=1e-13);self.u=pd.read_parquet(F4/'data/C2004/daily_risky.parquet');self.f=pd.read_parquet(F4/'data/C2004/daily_factors.parquet');self.signature=object_hash(source_hashes());self.config=LearningConfig()
  if self.dates[self.train].max()>pd.Timestamp('2013-12-31') or self.u.index.max()>pd.Timestamp('2018-12-31') or not self.valid.sum()==261:raise ValueError('Only C2004/D2 training≤2013 and validation2014–2018 allowed')
 def environment(self,arm,seed,chunk=52):
  tr=self.train;u=self.u.loc[:'2013-12-31'];f=self.f.loc[u.index]
  return SignalEnvironment(u.index,u.to_numpy(),f.risk_free_return.to_numpy(),self.dates[tr],self.B[tr],self.X[tr],self.z[tr],cutoff='2013-12-31',arm=arm,seed=seed,training=True,chunk=chunk,config=self.config)
 def verify(self):
  r=read(MODEL/'RESULT.json')
  if not r['usable_for_conventional_development'] or r['kind']!='MAP05' or r['pseudocount']!=.5:raise ValueError('Accepted MAP05 supported model required')
  m=dict(np.load(MODEL/'model.npz'));q=log_forward_backward(emissions(self.X,m['mu'],m['var'],m['nu'])[0],m['A'],m['pi'],log_A=m['log_A'],log_pi=m['log_pi'])['filtered'];error=float(abs(q[:,1]-self.path.p_high).max());assert error<1e-12
  xraw=pd.read_parquet(F4/'data/C2004/weekly_X.parquet').loc[self.dates,list(FEATURES)];braw=pd.read_parquet(F4/'data/C2004/weekly_B.parquet').loc[self.dates,list(B_NAMES)]
  for label,raw,expected,names in [('X',xraw,self.X,FEATURES),('B',braw,self.B,B_NAMES)]:
   t=np.load(F4/f'hmm/C2004_D2_baseline_seed11/{label}_transform.npz');assert tuple(t['feature_order'])==names;actual=(np.clip(raw.to_numpy(),t['lower'],t['upper'])-t['mean'])/t['scale'];np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-13)
  assert self.dates[self.valid].min()>=pd.Timestamp('2014-01-01') and self.dates[self.valid].max()<=pd.Timestamp('2018-12-31');assert self.B.shape==self.X.shape==(756,17)
  return {'passed':True,'accepted_model':str(MODEL.relative_to(ROOT)),'model_sha256':sha(MODEL/'model.npz'),'old_unregularized_beliefs_used':False,'filter_max_error':error,'training_weeks':int(self.train.sum()),'training_transitions':int(self.train.sum()-1),'complete52_starts':len(self.environment('B',11).starts),'validation_signals':int(self.valid.sum()),'z_training_mean':float(self.z[self.train].mean()),'z_training_std':float(self.z[self.train].std()),'X_and_B_exact_transform_checks':True,'observation_names':OBS_NAMES,'source_signature':self.signature,'no2019_or_test':True}
