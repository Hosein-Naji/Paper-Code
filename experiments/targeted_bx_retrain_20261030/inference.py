"""Same paired float64/statistical contract; responsive new stop/deadline checks."""
import time
import numpy as np
from .common import *
from experiments.final_study_20261028.inference import (
    indices,effects,vector_levels,level_vectors,summarize_draws)

def bootstrap(returns,rf,mode,length=13,reps=10000):
    pairs=next(v.shape[0] for v in returns.values() if v.ndim==2)
    point=effects(level_vectors(returns,rf,np.arange(len(rf)),np.arange(pairs)))
    samples={k:np.full(reps,np.nan) for k in point};batch=[];start=0
    for i,(ti,si) in enumerate(indices(len(rf),pairs,reps,length,mode,seed=8118)):
        batch.append((ti,si))
        if len(batch)<64 and i+1<reps:continue
        check();t=np.stack([v[0] for v in batch]);s=np.stack([v[1] for v in batch])
        out=effects(vector_levels(returns,rf,t,s))
        for k in samples:samples[k][start:start+len(batch)]=out[k]
        start+=len(batch);batch=[]
    return dict(mode=mode,length=None if mode=='seed_only' else length,reps=reps,point=point,
                intervals={k:summarize_draws(v) for k,v in samples.items()},
                estimand='mean paired individual Sharpe difference',stream_seed=8118,
                undefined_policy='retain invalid draw per contrast; never replace',
                selection_adjusted=False)

def uncertainty(returns,rf,dest,lengths=(13,)):
    dest.mkdir(parents=True,exist_ok=True)
    base=object_hash(dict(returns=returns,rf=rf,reps=10000,code=sha(__file__)))
    for mode in ('time_only','joint','seed_only'):
        for length in ((13,) if mode=='seed_only' else lengths):
            check();path=dest/f'{mode}_L{length}.json'
            ident=object_hash(dict(base=base,mode=mode,length=length))
            if path.exists():
                if read(path)['_input_identity']!=ident:raise ValueError('Inference input changed')
                continue
            start=time.time();r=bootstrap(returns,rf,mode,length)
            r.update(_input_identity=ident,seconds=time.time()-start);immutable(path,r)

def interval_rows(dest,label):
    rows=[]
    for p in sorted(dest.rglob('*.json')):
        r=read(p)
        if 'intervals' not in r:continue
        for c,v in r['intervals'].items():
            rows.append(dict(panel=label,source=str(p.relative_to(ROOT)),mode=r['mode'],length=r.get('length'),
                             contrast=c,estimate=r['point'][c],reps=r['reps'],**v))
    return rows
