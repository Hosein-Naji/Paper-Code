"""Frozen actor CPU rollouts; unmodified daily_close ledger and calendar."""
import time
import torch
import numpy as np
import pandas as pd
from .common import *
from experiments.diagnostic_rescue_20261029.data import obs
from experiments.final_pre_campaign_20261027.algorithms import Actor
from experiments.foundation_revision_20261024.accounting import daily_close,action_to_holdings
from experiments.final_study_20261028.calendar_metrics import weekly,metrics

def actors_from(states,design='legacy'):
    from experiments.diagnostic_rescue_20261029.learner import SkipActor
    cls=SkipActor if design in ('D3','D4') else Actor
    actors=[]
    with torch.random.fork_rng(devices=[]):
        for s in states:
            a=cls(60,13,(128,128));a.load_state_dict(s);a.eval();actors.append(a)
    return actors

def evaluate(panel,states,arm,dest,identity,*,fee=.001,mutate=None,deadline=None,design=None,fault_cursor=None):
    if fault_cursor is not None and not getattr(panel,'synthetic',False):raise ValueError('Fault injection is synthetic only')
    dest=Path(dest).resolve()
    if not dest.is_relative_to(OUT.resolve()): raise ValueError('Evaluation write outside WO010')
    marker=dest/'COMPLETE.json'
    if marker.exists():
        r=read(marker)
        if r['identity']!=clean(identity): raise ValueError('Evaluation identity changed')
        for name,h in r['files'].items():
            if sha(dest/name)!=h: raise ValueError('Saved path changed')
        return read(dest/'METRICS.json')
    dest.mkdir(parents=True,exist_ok=True)
    actors=actors_from(states,design or panel.design)
    dts=pd.DatetimeIndex(panel.u.loc['2020-01-01':'2026-06-30'].index)
    returns=panel.u.loc[dts].to_numpy();rf=panel.f.loc[dts,'risk_free_return'].to_numpy()
    smap={d:i for i,d in enumerate(panel.dates) if pd.Timestamp('2020-01-01')<=d<=pd.Timestamp('2026-06-30')}
    h=np.r_[np.zeros(13),1.];wealth=1.;pending=None;cursor=0;rows=[];dec=[]
    from experiments.diagnostic_rescue_20261029.storage import atomic_torch,load_pointer,commit_pointer
    pointer=dest/'PROGRESS.json'
    if pointer.exists():
        s=load_pointer(dest,'PROGRESS.json',identity)
        h=s['h'];wealth=s['wealth'];pending=s['pending'];cursor=s['cursor'];rows=s['rows'];dec=s['dec']
    def persist():
        commit_pointer(dest,'PROGRESS.json',identity,dict(h=h,wealth=wealth,pending=pending,cursor=cursor,rows=rows,dec=dec))
    try:
        with torch.inference_mode():
            while cursor<len(dts):
                if cursor%50==0: check(deadline)
                date=dts[cursor];executed=pending is not None
                h,wealth,row=daily_close(h,wealth,returns[cursor],rf[cursor],target=pending,fee_rate=fee);pending=None
                rows.append(dict(date=date,RF=float(rf[cursor]),wealth=wealth,holdings=h.tolist(),executed_order=executed,**row))
                if date in smap:
                    i=smap[date];o=obs(panel.B[i],panel.X[i],panel.z[i],h,arm,design or panel.design)
                    if mutate is not None: o=mutate(o,i)
                    actions=[a.sample(torch.from_numpy(o).unsqueeze(0),None,True)[0][0].numpy() for a in actors]
                    proposed=np.mean([action_to_holdings(a) for a in actions],axis=0)
                    eligible=cursor+1<len(dts)
                    if eligible: pending=proposed.copy()
                    dec.append(dict(signal=date,execution_close=dts[cursor+1] if eligible else None,current_holdings=h.tolist(),z=float(o[45]),
                        proposed_effective_target=proposed.tolist(),member_actions=[a.tolist() for a in actions],expired=not eligible,skipped_no_order=False))
                cursor+=1
                if cursor==fault_cursor:raise Stop('Injected synthetic pending-order recovery stop')
    except BaseException:
        persist();raise
    daily=pd.DataFrame(rows);w=weekly(daily);m=metrics(daily,w)
    daily.to_parquet(dest/'daily_path.parquet',index=False);pd.DataFrame(dec).to_parquet(dest/'decisions.parquet',index=False)
    csv(dest/'weekly.csv',w);save(dest/'METRICS.json',m)
    save(marker,dict(identity=identity,files={n:sha(dest/n) for n in ('daily_path.parquet','decisions.parquet','weekly.csv','METRICS.json')}))
    return m
