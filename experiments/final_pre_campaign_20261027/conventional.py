"""Retained prospective-horizon conventional method, explicit outer mixture."""
import torch
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from .common import *
from .calendar_metrics import weekly,metrics
from experiments.foundation_completion_20261024.conventional import (
    holding_returns,weighted_moments,solve_gmv,retain_full,exposure_from_risk)
from experiments.foundation_revision_20261024.conventional import covariance_mixture
from experiments.foundation_revision_20261024.accounting import daily_close

def prepare_conventional(panel):
    calendar,Y,raw=holding_returns(panel.u,panel.f.risk_free_return,panel.dates)
    tr=(calendar.return_end<=pd.Timestamp('2019-12-31')).to_numpy()
    p=pd.Series(panel.p_high,index=panel.dates)
    means,covs,pooled,support=weighted_moments(Y[tr],p.loc[pd.DatetimeIndex(calendar.loc[tr,'signal'])].to_numpy())
    pbar=float(p.loc[pd.DatetimeIndex(calendar.loc[tr,'signal'])].mean());rolling={};calibration=[]
    for s in panel.dates:
        eligible=np.flatnonzero((calendar.return_end<=s).to_numpy())[-52:]
        if len(eligible)<52:continue
        C=LedoitWolf().fit(Y[eligible]).covariance_;shape,_=solve_gmv(C,np.ones(13));vol=float(np.sqrt(shape@C@shape));rolling[s]=C
        if s<=pd.Timestamp('2019-12-31'):calibration.append(vol)
    return dict(means=means,covs=covs,pooled=pooled,support=support,pbar=pbar,target=float(np.median(calibration)),rolling=rolling,
        definition='outer C(lambda)=(1-lambda) rolling52 + lambda state-mixture; inner state .75 centered + .25 pooled unchanged',training_intervals=int(tr.sum()))

def run_path(panel,prepared,variant,dest,*,mixture=.25,fee=.001,resources=None,work=None,start='2020-01-01',end='2026-06-30'):
    ident=dict(variant=variant,mixture=mixture,fee=fee,panel=panel.signature)
    if (dest/'COMPLETE.json').exists():
        from .storage import verify_complete
        if verify_complete(dest)['identity']!=ident:raise ValueError('Benchmark identity changed')
        return read(dest/'METRICS.json')
    dates=panel.u.loc[start:end].index;h=np.r_[np.zeros(13),1.];wealth=1.;pending=None;previous=None;rows=[];decisions=[]
    p=pd.Series(panel.p_high,index=panel.dates);signals=set(panel.dates[panel.valid])
    dest.mkdir(parents=True,exist_ok=True);cursor=0;progress=dest/'PROGRESS.json'
    if progress.exists():
        from .storage import load_progress
        s=load_progress(dest,ident)
        if s['identity']!=ident:raise ValueError('Conventional partial identity mismatch')
        h=s['h'];wealth=s['wealth'];pending=s['pending'];previous=s['previous'];rows=s['rows'];decisions=s['decisions'];cursor=s['cursor']
    def persist():
        from .storage import save_progress
        save_progress(dest,dict(identity=ident,h=h,wealth=wealth,pending=pending,previous=previous,rows=rows,decisions=decisions,cursor=cursor))
    while cursor<len(dates):
        try:
            check_stop()
            if resources:resources.tick(persist)
        except BaseException:persist();raise
        d=dates[cursor]
        if work:work.wall()
        h,wealth,row=daily_close(h,wealth,panel.u.loc[d].to_numpy(),float(panel.f.loc[d,'risk_free_return']),target=pending,fee_rate=fee)
        pending=None;rows.append(dict(date=d,wealth=wealth,RF=float(panel.f.loc[d,'risk_free_return']),holdings=h.tolist(),**row))
        cursor+=1
        if cursor%100==0:persist()
        if d not in signals:continue
        if variant=='equal_weight':target=np.r_[np.full(13,1/13),0.];res={}
        else:
            C=prepared['rolling'][d]
            if variant in ('C1','Cmean'):
                high=float(p.loc[d]) if variant=='C1' else prepared['pbar']
                C=(1-mixture)*C+mixture*covariance_mixture([1-high,high],prepared['means'],prepared['covs'])[1]
            caps=np.r_[np.full(12,.2),1.] if variant=='restricted_C0' else np.ones(13)
            shape,res=solve_gmv(C,caps);vol=float(np.sqrt(shape@C@shape))
            e=1. if variant in ('restricted_C0','fully_invested_C0') else exposure_from_risk(prepared['target'],vol)
            proposed=np.r_[e*shape,1-e];target=retain_full(proposed,previous,width=.02)
        previous=target.copy();pos=panel.u.index.searchsorted(d,side='right');execution=panel.u.index[pos] if pos<len(panel.u) else None
        if execution is not None and execution<=pd.Timestamp(end):pending=target.copy()
        decisions.append(dict(signal=d,target=target.tolist(),execution=execution,**res))
    dest.mkdir(parents=True,exist_ok=True);daily=pd.DataFrame(rows);w=weekly(daily);m=metrics(daily,w)
    daily.to_parquet(dest/'daily_path.parquet',index=False);w.to_csv(dest/'weekly.csv',index=False);pd.DataFrame(decisions).to_parquet(dest/'decisions.parquet',index=False)
    save(dest/'METRICS.json',m);save(dest/'COMPLETE.json',dict(identity=ident,files={p.name:sha(p) for p in dest.iterdir() if p.is_file() and p.name not in ('COMPLETE.json','PROGRESS.json')}));return m
