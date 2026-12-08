"""Float64 mean-individual-Sharpe inference; synchronized paired indices."""
import numpy as np
from .common import *
from experiments.final_pre_campaign_20261027.inference import stationary_indices,PLACEBO_LENGTHS,stage1_metrics,stability

def indices(n,pairs,reps,length,mode,strata=None,seed=8118):
    # Retain original streams for genuine L13/time/joint. Seed-only is cached
    # once, using original L13 stream regardless of requested time block.
    stream=[seed,13 if mode=='seed_only' else length,{'joint':0,'time_only':1,'seed_only':2}[mode]]
    if strata is not None:stream += [918 if len(set(strata))>1 else 919,int(strata[0]) if len(set(strata))==1 else 0]
    rng=np.random.default_rng(stream)
    for _ in range(reps):
        ti=np.arange(n) if mode=='seed_only' else stationary_indices(n,n,rng,length)
        if mode=='time_only':si=np.arange(pairs)
        elif strata is None:si=rng.integers(pairs,size=pairs)
        else:
            st=np.asarray(strata);si=np.concatenate([rng.choice(np.flatnonzero(st==v),size=int((st==v).sum()),replace=True) for v in sorted(set(st))])
        yield ti,si

def sharpe_axis(x):
    x=np.asarray(x,np.float64);sd=x.std(axis=-1,ddof=1);mean=x.mean(axis=-1)
    return np.divide(np.sqrt(52)*mean,sd,out=np.full_like(sd,np.nan),where=(sd>1e-12)&np.isfinite(sd)&np.isfinite(mean))

def level_vectors(returns,rf,ti,si):
    """Scalar reference, also used in independent same-index fixtures."""
    result={}
    for arm,v in returns.items():
        v=np.asarray(v,np.float64)
        result[arm]=sharpe_axis(v[ti]-rf[ti]) if v.ndim==1 else sharpe_axis(v[si][:,ti]-rf[ti])
    return result

def effects(levels):
    out={}
    pairs=[('Bz','B'),('BX','B'),('Bz','BX'),('BXz','BX'),('Bz','Bp'),('BXz','BXp'),('C1','Cmean'),('C1','C0')]
    refs=[k for k in levels if k not in ARMS+('Bp','BXp')]
    pairs += [(a,b) for a in ARMS for b in refs]
    for a,b in dict.fromkeys(pairs):
        if a in levels and b in levels:
            difference=np.asarray(levels[a])-levels[b]
            out[a+'-'+b]=difference if difference.ndim==0 else np.mean(difference,axis=-1)
    for ref in ('Cmean','C0'):
        if 'Bz-B' in out and 'C1-'+ref in out:out['(Bz-B)-(C1-'+ref+')']=out['Bz-B']-out['C1-'+ref]
    return out

def vector_levels(returns,rf,ti,si):
    result={};ar=np.arange(len(ti))[:,None]
    for arm,v in returns.items():
        v=np.asarray(v,np.float64)
        if v.ndim==1:result[arm]=sharpe_axis(v[ti]-rf[ti])[:,None]
        else:
            # B x S x T; compute individual Sharpes before resampling pairs.
            all_levels=sharpe_axis(v[:,ti].transpose(1,0,2)-rf[ti][:,None,:])
            result[arm]=all_levels[ar,si]
    return result

def describe(values):
    x=np.asarray(values,float);finite=np.isfinite(x);q=x[finite]
    return dict(values=clean(x),n=len(x),defined=int(finite.sum()),undefined=int((~finite).sum()),
        mean=float(q.mean()) if len(q) else None,SD=float(q.std(ddof=1)) if len(q)>1 else None,
        median=float(np.median(q)) if len(q) else None,minimum=float(q.min()) if len(q) else None,maximum=float(q.max()) if len(q) else None,
        positive=int((q>0).sum()),zero=int((q==0).sum()),negative=int((q<0).sum()))

def summarize_draws(values):
    x=np.asarray(values,float);ok=np.isfinite(x)
    batches=[]
    for b in np.array_split(x,10):
        f=b[np.isfinite(b)];batches.append(np.quantile(f,[.025,.975]) if len(f) else [np.nan,np.nan])
    f=x[ok];mc=np.asarray(batches)
    return dict(low=float(np.quantile(f,.025)) if len(f) else None,high=float(np.quantile(f,.975)) if len(f) else None,
        valid=int(ok.sum()),invalid=int((~ok).sum()),batch_quantile_MC_sd=np.nanstd(mc,axis=0,ddof=1) if np.isfinite(mc).any() else [None,None])

def bootstrap_mode(returns,rf,*,mode,length=13,strata=None,reps=10000):
    rf=np.asarray(rf,np.float64);pairs=next(np.asarray(v).shape[0] for v in returns.values() if np.asarray(v).ndim==2)
    if any(np.asarray(v).shape[-1]!=len(rf) for v in returns.values()):raise ValueError('Unsynchronized complete-week inputs')
    if strata is not None and len(strata)!=pairs:raise ValueError('Strata do not match paired seed order')
    base=effects(level_vectors(returns,rf,np.arange(len(rf)),np.arange(pairs)))
    samples={k:np.full(reps,np.nan) for k in base};batch=[];start=0
    for i,(ti,si) in enumerate(indices(len(rf),pairs,reps,length,mode,strata)):
        batch.append((ti,si))
        if len(batch)<64 and i+1<reps:continue
        check_stop();t=np.stack([x[0] for x in batch]);s=np.stack([x[1] for x in batch])
        vals=effects(vector_levels(returns,rf,t,s))
        for k in samples:samples[k][start:start+len(batch)]=vals[k]
        start+=len(batch);batch=[]
    return dict(mode=mode,length=None if mode=='seed_only' else length,reps=reps,point=base,
        intervals={k:summarize_draws(v) for k,v in samples.items()},
        quantile_probability_MC_SE=float(np.sqrt(.025*.975/reps)),estimand='mean paired individual Sharpe differences',
        seed_design='fixed pairs' if mode=='time_only' else 'within fixed version strata' if strata is not None else 'whole pairs',
        strata=strata,invalid_policy='retained per contrast; no replacement; undefined RF Sharpe does not invalidate other contrasts')

def uncertainty(returns,rf,dest,*,strata=None,reps=10000):
    dest.mkdir(parents=True,exist_ok=True)
    base=object_hash(dict(returns=returns,rf=rf,strata=strata,reps=reps,implementation=sha(__file__)))
    for mode in ('seed_only','time_only','joint'):
        for length in ((13,) if mode=='seed_only' else (13,2,4,8,26)):
            check_stop();name='SEED_ONLY' if mode=='seed_only' else f'{mode.upper()}_L{length}'
            file=dest/(name+'.json');identity=object_hash(dict(input=base,mode=mode,length=length))
            if file.exists():
                if read(file)['_input_identity']!=identity:raise ValueError('Inference input changed; versioned correction required')
                continue
            t=time.perf_counter();r=bootstrap_mode(returns,rf,mode=mode,length=length,strata=strata,reps=reps)
            r.update(_input_identity=identity,elapsed_seconds=time.perf_counter()-t)
            immutable_json(file,r)
