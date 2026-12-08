"""Own-account executed weight ensembles and true signal-time no-order rule."""
import copy
import time
import uuid
import torch
import numpy as np
import pandas as pd
from .algorithms import Actor,cpu_tree
from .common import *
from .calendar_metrics import weekly,metrics
from experiments.foundation_revision_20261024.contracts import observation
from experiments.foundation_revision_20261024.accounting import daily_close,action_to_holdings

def masked_observation(b,x,z,h,arm):
    return observation(b,x,z,h,{'Bp':'Bz','BXp':'BXz'}.get(arm,arm))

def target_from_actions(actions):
    return np.mean([action_to_holdings(a) for a in actions],axis=0)

def no_order(proposed,current,width):
    return bool(width is not None and np.abs(proposed[:13]-current[:13]).sum()<=width)

def evaluate(panel,states,arm,dest,identity,*,start='2014-01-01',end='2018-12-31',fee=.001,band=None,engineering=False,work=None,resources=None):
    if engineering and not getattr(panel,'synthetic',False):raise ValueError('Engineering financial evaluator requires synthetic panel')
    dest.mkdir(parents=True,exist_ok=True)
    done=dest/'COMPLETE.json'
    if done.exists():
        meta=read(done)
        if meta['identity']!=identity:raise ValueError('Evaluation identity mismatch')
        for n,d in meta['files'].items():
            if sha(dest/n)!=d:raise ValueError('Evaluation artifact hash mismatch')
        return read(dest/'METRICS.json')
    actors=[]
    # CPU deterministic evaluation declared common to every new algorithm/arm.
    with torch.random.fork_rng(devices=[]):
        for state in states:
            actor=Actor(60,13,(128,128));actor.load_state_dict(cpu_tree(state));actor.eval();actors.append(actor)
    dates=pd.DatetimeIndex(panel.u.loc[start:end].index)
    if not len(dates) or dates.max()>pd.Timestamp(end):raise ValueError('Evaluation date contract')
    smap={d:i for i,d in enumerate(panel.dates) if pd.Timestamp(start)<=d<=pd.Timestamp(end)}
    returns=panel.u.loc[dates].to_numpy(float);rf=panel.f.loc[dates,'risk_free_return'].to_numpy(float)
    h=np.r_[np.zeros(13),1.];wealth=1.;pending=None;rows=[];decisions=[];cursor=0
    pending_path=dest/'PROGRESS.json'
    if pending_path.exists():
        from .storage import load_progress
        s=load_progress(dest,identity)
        if s['identity']!=identity:raise ValueError('Partial evaluation identity mismatch')
        h=s['h'].copy();wealth=s['wealth'];pending=s['pending'];rows=s['rows'];decisions=s['decisions'];cursor=s['cursor']
    def persist():
        from .storage import save_progress
        save_progress(dest,dict(identity=identity,h=h.copy(),wealth=wealth,pending=pending,rows=rows,decisions=decisions,cursor=cursor))
    try:
        while cursor<len(dates):
            check_stop()
            if work:work.wall()
            if resources:resources.tick(persist)
            date=dates[cursor];executed=pending is not None
            h,wealth,row=daily_close(h,wealth,returns[cursor],float(rf[cursor]),target=pending,fee_rate=fee);pending=None
            rows.append(dict(date=date,RF=float(rf[cursor]),wealth=wealth,holdings=h.tolist(),executed_order=executed,**row))
            if date in smap:
                i=smap[date];o=masked_observation(panel.B[i],panel.X[i],panel.z[i],h,arm)
                with torch.inference_mode():
                    actions=[a.sample(torch.from_numpy(o).unsqueeze(0),None,True)[0][0].numpy() for a in actors]
                proposed=target_from_actions(actions);skip=no_order(proposed,h,band)
                # Only calendar is read for next-close scheduling.
                position=panel.u.index.searchsorted(date,side='right')
                execution=panel.u.index[position] if position<len(panel.u) else None
                eligible=execution is not None and execution<=pd.Timestamp(end)
                if not skip and eligible:pending=proposed.copy()
                decisions.append(dict(signal=date,execution_close=execution if eligible else None,current_holdings=h.tolist(),z=float(o[45]),
                    member_actions=[a.tolist() for a in actions],proposed_effective_target=proposed.tolist(),
                    skipped_no_order=skip,expired=not eligible,risky_signal_distance=float(abs(proposed[:13]-h[:13]).sum())))
            cursor+=1
            if cursor%100==0:persist()
    except BaseException:
        persist();raise
    daily=pd.DataFrame(rows);w=weekly(daily);result=metrics(daily,w)
    daily.to_parquet(dest/'daily_path.parquet',index=False)
    pd.DataFrame(decisions).to_parquet(dest/'decisions.parquet',index=False)
    w.to_csv(dest/'weekly.csv',index=False);save(dest/'METRICS.json',result)
    save(done,dict(identity=identity,files={p.name:sha(p) for p in dest.iterdir() if p.is_file() and p.name not in ('COMPLETE.json','PROGRESS.json')}))
    if pending_path.exists():pending_path.unlink()
    return result

def old_diagnostics():
    jobs=[]
    for recipe in ('R0','T25'):
        for seed in (11,23):
            for arm in ARMS:
                for points in ((10000,25000,50000),(25000,50000)):
                    jobs.append(dict(recipe=recipe,seed=seed,arm=arm,points=points,band=None))
    for seed in (11,23):
        for arm in ARMS:
            for point in (25000,50000):jobs.append(dict(recipe='R0',seed=seed,arm=arm,points=(point,),band=.02))
    for i,j in enumerate(jobs):j.update(diagnostic_id=f'saved_{i+1:02d}',status='NOT_RUN')
    return jobs
