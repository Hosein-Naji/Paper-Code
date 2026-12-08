"""Prospective synchronized stationary time/paired-seed uncertainty and placebos."""
import numpy as np
import pandas as pd
from .calendar_metrics import sharpe
from .common import *

PLACEBO_LENGTHS={11:13,47:13,71:13,97:13,127:13,23:26,59:26,83:26,109:26,139:26}

def stationary_indices(n,size,rng,length):
    if n<1 or length<1:raise ValueError('Empty training library or invalid block length')
    ids=np.empty(size,dtype=np.int64)
    if not size:return ids
    ids[0]=rng.integers(n)
    for i in range(1,size):ids[i]=rng.integers(n) if rng.random()<1/length else (ids[i-1]+1)%n
    return ids

def surrogate(library,size,seed):
    library=np.asarray(library,np.float64)
    if library.ndim!=1 or not len(library) or not np.isfinite(library).all():raise ValueError('Invalid training-only library')
    # No evaluation score argument exists. One stream spans train and deployment.
    rng=np.random.default_rng(np.random.SeedSequence([20261027,seed,91871]))
    ids=stationary_indices(len(library),size,rng,PLACEBO_LENGTHS[seed])
    return library[ids].copy(),ids

def sequence_description(x):
    x=np.asarray(x,float);duration=[];run=0;previous=None
    for v in x>=0:
        if previous is not None and v!=previous:duration.append(run);run=0
        run+=1;previous=v
    if run:duration.append(run)
    acf={str(k):float(np.corrcoef(x[:-k],x[k:])[0,1]) if len(x)>k+1 and x.std()>1e-12 else None for k in (1,4,13,26)}
    return dict(n=len(x),mean=float(x.mean()),variance=float(x.var()),quantiles=np.quantile(x,[0,.05,.25,.5,.75,.95,1]),ACF=acf,
                threshold=0.,threshold_duration_mean=float(np.mean(duration)),threshold_duration_quantiles=np.quantile(duration,[.25,.5,.75,1]))

def contrasts(levels):
    """levels maps arm -> paired seed Sharpe array; deterministic refs are scalars."""
    out={}
    for a,b in [('Bz','B'),('BX','B'),('Bz','BX'),('BXz','BX'),('Bz','Bp'),('BXz','BXp'),('C1','C0'),('C1','Cmean')]:
        if a in levels and b in levels:out[a+'-'+b]=float(np.mean(np.asarray(levels[a])-np.asarray(levels[b])))
    if all(k in levels for k in ('Bz','B','C1','Cmean')):out['(Bz-B)-(C1-Cmean)']=out['Bz-B']-out['C1-Cmean']
    if all(k in levels for k in ('Bz','B','C1','C0')):out['(Bz-B)-(C1-C0)']=out['Bz-B']-out['C1-C0']
    return out

def levels_from_returns(returns,rf,ids,seed_ids):
    levels={}
    for arm,v in returns.items():
        v=np.asarray(v,float)
        selected=v[ids] if v.ndim==1 else v[seed_ids][:,ids]
        ex=selected-rf[ids]
        if ex.ndim==1:levels[arm]=sharpe(ex)
        else:levels[arm]=[sharpe(row) for row in ex]
    if any(v is None or isinstance(v,list) and any(x is None for x in v) for v in levels.values()):return None
    return levels

def bootstrap(returns,rf,*,reps=10000,length=13,seed=8118):
    rf=np.asarray(rf,float);n=len(rf);pairs=next(np.asarray(v).shape[0] for v in returns.values() if np.asarray(v).ndim==2)
    if any(np.asarray(v).shape[-1]!=n for v in returns.values()):raise ValueError('Common complete-week alignment required')
    base=levels_from_returns(returns,rf,np.arange(n),np.arange(pairs))
    if base is None:base_contrasts={}
    else:base_contrasts=contrasts(base)
    output=dict(point=base_contrasts,intervals={},reps=reps,length=length,confidence=.95,construction='percentile; descriptive approximate, no p-values',
                quantile_probability_MC_SE=float(np.sqrt(.025*.975/reps)))
    for mode in ('joint','time_only','seed_only'):
        rng=np.random.default_rng([seed,length,{'joint':0,'time_only':1,'seed_only':2}[mode]])
        samples={name:np.full(reps,np.nan) for name in base_contrasts}
        invalid=0
        for i in range(reps):
            if i%200==0:check_stop()
            ti=np.arange(n) if mode=='seed_only' else stationary_indices(n,n,rng,length)
            si=np.arange(pairs) if mode=='time_only' else rng.integers(pairs,size=pairs)
            levels=levels_from_returns(returns,rf,ti,si)
            if levels is None:invalid+=1;continue
            for name,v in contrasts(levels).items():samples[name][i]=v
        output['intervals'][mode]={name:dict(low=float(np.nanquantile(v,.025)) if np.isfinite(v).any() else None,
            high=float(np.nanquantile(v,.975)) if np.isfinite(v).any() else None,valid=int(np.isfinite(v).sum()),invalid=int((~np.isfinite(v)).sum()),
            batch_quantile_MC_sd=np.nanstd([np.nanquantile(q,[.025,.975]) if np.isfinite(q).any() else [np.nan,np.nan] for q in np.array_split(v,10)],axis=0,ddof=1)) for name,v in samples.items()}
        output.setdefault('invalid_draws',{})[mode]=invalid
    return output

def stability(weekly_paths):
    """Weekly statistics only for LOYO; never construct disjoint wealth paths."""
    w=weekly_paths.loc[weekly_paths.complete].copy();rows=[]
    years=pd.DatetimeIndex(w.date).year
    for y in sorted(set(years)):
        for mode,mask in [('annual',years==y),('leave_one_year_out',years!=y)]:
            q=w.loc[mask];rows.append(dict(year=int(y),mode=mode,n=len(q),Sharpe=sharpe(q.excess_return),
                label='half-year 2026' if y==2026 and mode=='annual' else mode,wealth_path_created=False))
    return rows

def stage1_metrics(prob,labels,training_rate,*,seed=881,reps=10000):
    from sklearn.metrics import roc_auc_score
    p=np.asarray(prob,float);y=np.asarray(labels,int)
    if p.shape!=y.shape or not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('Invalid forecast/event alignment')
    bins=[]
    for i in range(10):
        mask=(p>=i/10)&(p<(i+1)/10 if i<9 else p<=1)
        bins.append(dict(lo=i/10,hi=(i+1)/10,count=int(mask.sum()),mean_forecast=float(p[mask].mean()) if mask.any() else None,event_rate=float(y[mask].mean()) if mask.any() else None))
    auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None
    rng=np.random.default_rng(seed);draws=[];invalid=0
    for i in range(reps):
        if i%200==0:check_stop()
        idx=stationary_indices(len(y),len(y),rng,13)
        if len(np.unique(y[idx]))<2:draws.append(np.nan);invalid+=1
        else:draws.append(roc_auc_score(y[idx],p[idx]))
    return dict(n=len(y),events=int(y.sum()),AUC=auc,AUC_interval=np.nanquantile(draws,[.025,.975]) if invalid<reps else None,
        invalid_draws=invalid,Brier=float(((p-y)**2).mean()),constant_Brier=float(((training_rate-y)**2).mean()),reliability=bins)
