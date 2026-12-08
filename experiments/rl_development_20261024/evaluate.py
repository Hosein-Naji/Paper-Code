"""Dedicated validation-only continuous ledger; no learner/replay mutations."""
import copy,time
import torch
import numpy as np,pandas as pd
from .common import *
from .agent import Actor
from experiments.foundation_revision_20261024.contracts import observation
from experiments.foundation_revision_20261024.accounting import action_to_holdings,daily_close

def weekly_frame(daily,exchange_dates):
 daily=daily.copy();daily['date']=pd.to_datetime(daily.date);calendar=pd.DatetimeIndex(exchange_dates);iso=calendar.isocalendar();groups={tuple(k):pd.DatetimeIndex(v) for k,v in pd.Series(calendar,index=calendar).groupby([iso.year.to_numpy(),iso.week.to_numpy()]).groups.items()};d_iso=pd.DatetimeIndex(daily.date).isocalendar();rows=[]
 for key,ids in daily.groupby([d_iso.year.to_numpy(),d_iso.week.to_numpy()]).groups.items():
  block=daily.loc[ids];dates=pd.DatetimeIndex(block.date);expected=groups[tuple(key)];complete=dates.equals(expected) and expected.max()<calendar.max() # final observed ISO week incomplete at Dec31,2018
  rp=float(np.prod(1+block.net_return)-1);rf=float(np.prod(1+block.RF)-1);rows.append({'ISO_year':int(key[0]),'ISO_week':int(key[1]),'first':dates.min(),'last':dates.max(),'market_dates':len(dates),'complete_primary_week':bool(complete),'portfolio_compounded_return':rp,'RF_compounded_return':rf,'excess_return':rp-rf})
 return pd.DataFrame(rows)
def metrics(daily,weekly):
 w=weekly.loc[weekly.complete_primary_week,'excess_return'].to_numpy();sd=float(np.std(w,ddof=1)) if len(w)>1 else float('nan');sharpe=float(np.mean(w)/sd*np.sqrt(52)) if np.isfinite(sd) and sd>1e-14 else None;wealth=daily.wealth.to_numpy();running=np.maximum.accumulate(np.r_[1.,wealth])[1:];elapsed=(pd.Timestamp(daily.date.iloc[-1])-pd.Timestamp(daily.date.iloc[0])).days+1;total=float(wealth[-1]-1);result={'net_total_return':total,'CAGR_365_25_inclusive_calendar_days':float(wealth[-1]**(365.25/elapsed)-1),'elapsed_calendar_days_inclusive':elapsed,'weekly_excess_Sharpe_sqrt52':sharpe,'weekly_excess_vol_sqrt52':sd*np.sqrt(52),'complete_primary_weeks':len(w),'boundary_weeks_excluded_from_Sharpe':clean(weekly.loc[~weekly.complete_primary_week,['first','last']].astype(str).to_dict('records')),'max_daily_drawdown':float((wealth/running-1).min()),'gross_compounded_return':float(np.prod(1+daily.gross_return)-1),'sum_risky_weight_L1':float(daily.turnover_weight_distance.sum()),'sum_fee_fractions':float(daily.fee_fraction_pretrade_wealth.sum()),'sum_fee_dollars_initial_wealth_units':float(daily.fee_dollars.sum()),'mean_risky_exposure':float(daily.risky_exposure.mean()),'mean_cash':float(daily.cash_weight.mean())}
 if 'holdings' in daily:
  h=np.stack(daily.holdings);e=h[:,:13].sum(1);shape=np.divide(h[:,:13],e[:,None],out=np.zeros_like(h[:,:13]),where=e[:,None]>0);result['mean_within_risky_HHI_nonzero_exposure']=float(np.mean((shape[e>1e-12]**2).sum(1))) if (e>1e-12).any() else None;result['mean_full_portfolio_HHI']=float((h*h).sum(1).mean())
 return clean(result)
def evaluate(panel,actor_state,arm,*,start='2014-01-01',end='2018-12-31',dest=None,full=True,budget=None):
 if (start,end)!=('2014-01-01','2018-12-31'):raise ValueError('Only validation2014–2018; no final fit/test evaluator')
 with torch.random.fork_rng(devices=[]):actor=Actor(60,13,(128,128))
 actor.load_state_dict(copy.deepcopy(actor_state));actor.eval();generator=torch.Generator().manual_seed(606606);ids=np.flatnonzero(panel.valid);signalmap={panel.dates[i]:i for i in ids};dates=panel.u.loc[start:end].index
 if not full:dates=dates[:20] # explicitly engineering boundary/integration path
 h=np.r_[np.zeros(13),1.];wealth=1.;pending=None;decisions=[];rows=[]
 for d in dates:
  if budget:budget.wall()
  h,wealth,r=daily_close(h,wealth,panel.u.loc[d].to_numpy(),float(panel.f.loc[d,'risk_free_return']),target=pending);executed=pending is not None;pending=None;rows.append({'date':d,'RF':float(panel.f.loc[d,'risk_free_return']),'wealth':wealth,'risky_exposure':float(h[:13].sum()),'cash_weight':float(h[-1]),'holdings':h.tolist(),'executed_order':executed,**r})
  if d in signalmap:
   i=signalmap[d];o=observation(panel.B[i],panel.X[i],panel.z[i],h,arm)
   with torch.no_grad():a,_,_=actor.sample(torch.as_tensor(o).unsqueeze(0),generator,True)
   action=a[0].numpy();pending=action_to_holdings(action);pos=panel.u.index.get_loc(d)+1;nextdate=panel.u.index[pos] if pos<len(panel.u) else None
   decisions.append({'signal':d,'execution_close':nextdate,'current_holdings':h.tolist(),'composition_exposure_action':action.tolist(),'target':pending.tolist(),'target_L1_change':float(abs(pending-np.asarray(decisions[-1]['target'])).sum()) if decisions else None,'target_retention_rule':False})
 daily=pd.DataFrame(rows);weekly=weekly_frame(daily,panel.u.index);m=metrics(daily,weekly);m['action_variation_mean_L1']=float(np.mean([r['target_L1_change'] for r in decisions[1:]])) if len(decisions)>1 else None;m['signals']=len(decisions);m['evaluation_mode']='full_validation' if full else 'engineering_first20_dates';m['continuous_own_holdings_no_annual_reset']=True
 if dest:
  dest=pathlib.Path(dest);dest.mkdir(parents=True,exist_ok=True);daily.to_parquet(dest/'daily_path.parquet',index=False);pd.DataFrame(decisions).to_parquet(dest/'weekly_decisions.parquet',index=False);weekly.to_csv(dest/'weekly_performance.csv',index=False);save(dest/'METRICS.json',m);save(dest/'BOUNDARY_OWNERSHIP.json',{'opening':clean(daily[['date','executed_order','gross_return','fee_fraction_pretrade_wealth']].head(8).assign(date=lambda x:x.date.astype(str)).to_dict('records')),'closing':clean(daily[['date','executed_order','gross_return','fee_fraction_pretrade_wealth']].tail(8).assign(date=lambda x:x.date.astype(str)).to_dict('records')),'last_signal':str(decisions[-1]['signal']) if decisions else None,'unexecuted_pending_order_at_end':pending is not None,'no2019_return':True})
 return daily,weekly,m
def save_reference(panel,name,daily,dest,definition):
 dest.mkdir(parents=True,exist_ok=True);daily=daily.copy();daily['RF']=panel.f.loc[pd.DatetimeIndex(daily.date),'risk_free_return'].to_numpy();daily.to_parquet(dest/'daily_path.parquet',index=False);weekly=weekly_frame(daily,panel.u.index);weekly.to_csv(dest/'weekly_performance.csv',index=False);m=metrics(daily,weekly);save(dest/'METRICS.json',m);save(dest/'DEFINITION.json',definition)
def benchmarks(panel,dest,budget=None):
 dest=pathlib.Path(dest);dest.mkdir(parents=True,exist_ok=True)
 for name in ['original_restricted_C0','matched_fully_invested_C0','cash_C0','cash_C1','cash_Cmean']:
  if budget:budget.wall()
  source=F5/'conventional/D2'/name/'daily_path.parquet';d=pd.read_parquet(source);assert d.date.min()>=pd.Timestamp('2014-01-01') and d.date.max()==pd.Timestamp('2018-12-31')
  save_reference(panel,name,d,dest/name,{'reused_path':str(source.relative_to(ROOT)),'sha256':sha(source),'model':sha(MODEL/'model.npz'),'identity_verified_in_prepare':True,'no_reoptimization':True,'same_cash_start_close_clock_own_holdings_E1':True})
 dates=panel.u.loc['2014-01-01':'2018-12-31'].index;signals=set(panel.dates[panel.valid])
 for name in ['fixed_1N_13','cash','published_market_total_return']:
  h=np.r_[np.zeros(13),1.];V=1.;pending=None;rows=[]
  for d in dates:
   if name=='published_market_total_return':
    gross=float(panel.f.loc[d,'market_total_return']);V*=1+gross;row={'gross_return':gross,'net_return':gross,'turnover_weight_distance':0.,'fee_fraction_pretrade_wealth':0.,'fee_dollars':0.};exposure=1.;cash=0.
   else:
    h,V,row=daily_close(h,V,panel.u.loc[d].to_numpy(),float(panel.f.loc[d,'risk_free_return']),target=pending);pending=None;exposure=float(h[:13].sum());cash=float(h[-1])
    if name=='fixed_1N_13' and d in signals:pending=np.r_[np.full(13,1/13),0.]
   rows.append({'date':d,'wealth':V,'risky_exposure':exposure,'cash_weight':cash,**({'holdings':h.tolist()} if name!='published_market_total_return' else {}),**row})
  save_reference(panel,name,pd.DataFrame(rows),dest/name,{'universe':'12 French industry sleeves+VUSTX' if name=='fixed_1N_13' else name,'costs':'E1 weekly next-close fixed target' if name=='fixed_1N_13' else 'no trading charge for RF/published index series','published_index_not_identically_tradable':name=='published_market_total_return','market_definition':'market_total_return=Mkt-RF+RF, no investable-sleeve replication assumed'})
 save(dest/'COMPLETE.json',{'files':{str(p.relative_to(dest)).replace('\\','/'):sha(p) for p in dest.rglob('*') if p.is_file() and p.name!='COMPLETE.json'}})
