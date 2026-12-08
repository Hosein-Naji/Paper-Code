"""Rebuild a source-boundary feature state without the excluded early prefix."""
import pathlib,hashlib,json
import numpy as np
import pandas as pd
from experiments.final_methodology_run.data_stage1 import raw_features,weekly_last,weekly_sum
from .contracts import FEATURES,B_NAMES,SLEEVES,ContractError,InvalidData

class NamedTransform:
 def __init__(self,names):self.names=tuple(names)
 def check(self,frame):
  if tuple(frame.columns)!=self.names:raise ContractError('Named-coordinate order mismatch; never convert a permuted HMM array')
 def fit(self,frame,cutoff):
  self.check(frame)
  if frame.empty or frame.index.max()>pd.Timestamp(cutoff):raise ContractError('Transformation fit cutoff violation')
  self.lower=frame.quantile(.01);self.upper=frame.quantile(.99);c=frame.clip(self.lower,self.upper,axis=1);self.mean=c.mean();self.scale=c.std(ddof=0).replace(0,1);self.fit_end=str(frame.index.max().date());return self
 def apply(self,frame):
  self.check(frame);z=(frame.clip(self.lower,self.upper,axis=1)-self.mean)/self.scale
  self.check(z)
  if not np.isfinite(z.to_numpy()).all():raise InvalidData('Nonfinite transformed input')
  return z.to_numpy(float)
 def arrays(self):return {'lower':self.lower.to_numpy(),'upper':self.upper.to_numpy(),'mean':self.mean.to_numpy(),'scale':self.scale.to_numpy(),'feature_order':np.array(self.names)}

def build(root,out,raw_start='2004-01-02'):
 root=pathlib.Path(root);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False);old=root/'outputs/data_history_foundation_20261015'
 u=pd.read_parquet(old/'development_risky.parquet').loc[raw_start:'2018-12-31',list(SLEEVES)].copy();f=pd.read_parquet(old/'development_factors.parquet').loc[u.index].copy()
 if u.isna().any().any() or f.isna().any().any():raise InvalidData('Do not fill investable returns')
 macro=pd.DataFrame(index=u.index);ages=[]
 for sid in ['VIXCLS','BAA10Y','T10Y2Y']:
  q=pd.read_csv(root/f'outputs/final_paper_evaluation/raw/{sid}_FRED.csv');dc='observation_date' if 'observation_date' in q else 'DATE';dates=pd.to_datetime(q[dc]);v=pd.Series(pd.to_numeric(q[sid],errors='coerce').to_numpy(),index=dates).loc[raw_start:'2018-12-31'].reindex(u.index)
  observed=pd.Series(u.index,index=u.index).where(v.notna()).ffill().shift(1);macro[sid]=v.ffill().shift(1)
  age=pd.Series(u.index,index=u.index)-observed
  for d in u.index:ages.append({'date':str(d.date()),'series':sid,'retained_observation_date':str(observed.loc[d].date()) if pd.notna(observed.loc[d]) else None,'age_calendar_days':age.loc[d].days if pd.notna(age.loc[d]) else None,'first_publication_verified':False})
 x,b,v=raw_features({'u1':u,'factors':f,'macro':macro});x=x.loc[:,list(FEATURES)];b=b.loc[:,list(B_NAMES)]
 xw=weekly_last(x);bw=weekly_last(b).reindex(xw.index);rv=weekly_sum(v).reindex(xw.index);cal=pd.DataFrame(index=xw.index);cal['weekly_rv']=rv;cal['next_rv']=rv.shift(-1);cal['target_start']=pd.Series(xw.index,index=xw.index).shift(-1).map(lambda z:u.index[(u.index.isocalendar().year==z.isocalendar().year)&(u.index.isocalendar().week==z.isocalendar().week)].min() if pd.notna(z) else pd.NaT);cal['target_end']=pd.Series(xw.index,index=xw.index).shift(-1)
 # Exclude terminal partial observed ISO week; do not invent observations after 2018.
 complete=np.ones(len(cal),bool);complete[-1]=False;cal['week_complete']=complete;cal.loc[cal.target_end==cal.index[-1],['next_rv','target_start','target_end']]=[np.nan,pd.NaT,pd.NaT]
 for name,frame in [('daily_risky',u),('daily_factors',f),('daily_macro',macro),('weekly_X',xw),('weekly_B',bw),('weekly_calendar',cal)]:frame.to_parquet(out/(name+'.parquet'))
 pd.DataFrame(ages).to_csv(out/'macro_observation_ages.csv',index=False)
 masks={};counts=[]
 for fold,cut,ds,de in [('D1','2008-12-31','2009-01-01','2013-12-31'),('D2','2013-12-31','2014-01-01','2018-12-31')]:
  tr=(xw.index<=cut)&complete;dev=(xw.index>=ds)&(xw.index<=de)&complete;tl=tr&cal.next_rv.notna().to_numpy()&(cal.target_end<=pd.Timestamp(cut)).to_numpy();dl=dev&cal.next_rv.notna().to_numpy()&(cal.target_end<=pd.Timestamp(de)).to_numpy();n=int(tr.sum());nt=max(0,n-1);m=pd.DataFrame({'signal_date':xw.index,'train':tr,'development':dev,'train_label':tl,'development_label':dl});m.to_csv(out/f'masks_{fold}.csv',index=False)
  masks[fold]={'path':f'masks_{fold}.csv','sha256':hashlib.sha256((out/f'masks_{fold}.csv').read_bytes()).hexdigest()}
  counts.append({'fold':fold,'raw_start':str(u.index.min().date()),'raw_end':str(u.index.max().date()),'daily_rows':len(u),'first_daily_X':str(x.index.min().date()),'first_weekly_X':str(xw.index.min().date()),'last_train_signal':str(xw.index[tr][-1].date()),'fit_weeks':n,'event_labels':int(tl.sum()),'complete_RL_transitions':nt,'full52_starts':max(0,nt-52+1),'nonoverlapping52_blocks':nt//52,'development_signals':int(dev.sum()),'development_labels':int(dl.sum()),'feature_warmup_market_rows':int(u.index.get_loc(x.index.min())),'minimum200_fit_rows_gate':n>=200})
 pd.DataFrame(counts).to_csv(out/'counts.csv',index=False)
 return {'counts':counts,'masks':masks,'feature_initialization':'EWM and cumulative drawdown start at raw_start; no pre-boundary macro carry/feature/filter state','macro_age_max_calendar_days':max(r['age_calendar_days'] or 0 for r in ages),'price_anchor_note':'First supplied daily return is an already constructed adjacent-close return; its previous price anchor is late 2003, not the excluded 1992 segment.'}
