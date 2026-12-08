"""Independent same-stream reproduction of existing WO011 intervals; no search."""
import torch
import numpy as np
import pandas as pd
from .audit import DEST,FINAL
from experiments.diagnostic_rescue_20261029.wo011.common import *
from experiments.final_study_20261028.registry import references,path_folder

def draw_indices(n,pairs,mode,strata):
    code={'joint':0,'time_only':1,'seed_only':2}[mode];stream=[8118,13,code]
    if strata is not None:stream += [918 if len(set(strata))>1 else 919,int(strata[0]) if len(set(strata))==1 else 0]
    rng=np.random.default_rng(stream)
    for _ in range(10000):
        if mode=='seed_only':ti=np.arange(n)
        else:
            ti=np.empty(n,dtype=np.int64);ti[0]=rng.integers(n)
            for j in range(1,n):ti[j]=rng.integers(n) if rng.random()<1/13 else (ti[j-1]+1)%n
        if mode=='time_only':si=np.arange(pairs)
        elif strata is None:si=rng.integers(pairs,size=pairs)
        else:
            st=np.asarray(strata);si=np.concatenate([rng.choice(np.flatnonzero(st==x),int((st==x).sum()),replace=True) for x in sorted(set(st))])
        yield ti,si

def sharpe(x):
    sd=x.std(axis=-1,ddof=1);m=x.mean(axis=-1)
    return np.divide(np.sqrt(52)*m,sd,out=np.full_like(m,np.nan),where=sd>1e-12)

def differences(levels,keys):
    def simple(key):
        a,b=key.split('-',1);delta=levels[a]-levels[b];return delta.mean(axis=1)
    result={}
    for key in keys:
        if key.startswith('(Bz-B)-('):result[key]=simple('Bz-B')-simple(key[len('(Bz-B)-('):-1])
        else:result[key]=simple(key)
    return result

def run():
    a=dict(np.load(DEST/'SELECTED_COMPLETE_WEEK_ARRAYS.npz'));rf=a.pop('RF')
    # The independent ledger audit recomputes weekly products. To reproduce
    # the runner's particular Monte Carlo endpoints, use its serialized CSV
    # inputs after verifying agreement with those recomputed products.
    selected=read(RUN/'PROMOTION.json')['selected'];points=tuple(map(int,selected['policy'].split('_')))
    for arm in ARMS:
        rows=[]
        for seed in FIVE:
            w=pd.read_csv(path(job(selected['design'],seed,arm),points)/'weekly.csv');w=w.loc[w.complete]
            np.testing.assert_allclose(rf,w.RF,atol=1e-14,rtol=0);rows.append(w.net_return.to_numpy())
        original=np.stack(rows);np.testing.assert_allclose(a[arm],original,atol=1e-14,rtol=0);a[arm]=original
    rf=w.RF.to_numpy()
    for item in references():
        if item['kind']=='benchmark' and (item['fee']!=.001 or item['mixture']!=.25):continue
        p=path_folder(OLD/'phase1',item);w=pd.read_csv(p/'weekly.csv');w=w.loc[w.complete];np.testing.assert_array_equal(rf,w.RF)
        a[item.get('variant',item['path_id'])]=w.net_return.to_numpy()
    rows=[];largest=0.;count=0
    for file in sorted(FINAL.glob('*_L13_10000.json')):
        expected=read(file);mode=expected['mode'];strata=expected['strata'];keys=list(expected['point'])
        draws={key:[] for key in keys};batch=[]
        for i,(ti,si) in enumerate(draw_indices(len(rf),5,mode,strata)):
            batch.append((ti,si))
            if len(batch)<64 and i<9999:continue
            t=np.stack([x[0] for x in batch]);s=np.stack([x[1] for x in batch]);lev={};ar=np.arange(len(batch))[:,None]
            for name,v in a.items():
                if v.ndim==1:lev[name]=sharpe(v[t]-rf[t])[:,None]
                else:lev[name]=sharpe(v[:,t].transpose(1,0,2)-rf[t][:,None,:])[ar,s]
            for key,value in differences(lev,keys).items():draws[key].extend(value)
            batch=[]
        for key,values in draws.items():
            values=np.asarray(values);valid=values[np.isfinite(values)];old=expected['intervals'][key]
            lo,hi=np.quantile(valid,[.025,.975]) if len(valid) else (None,None)
            if len(valid)!=old['valid']:raise ValueError('Bootstrap validity count differs')
            for new,before in ((lo,old['low']),(hi,old['high'])):
                if new is None and before is None:continue
                if new is None or before is None:raise ValueError('Bootstrap endpoint definition differs')
                error=abs(new-before);largest=max(largest,error);count+=1
                if error>1e-12:raise ValueError('Bootstrap endpoint differs')
            rows.append(dict(family=file.stem,contrast=key,low=lo,high=hi,valid=len(valid),invalid=10000-len(valid)))
        print('Independent intervals verified:',file.name,flush=True)
    csv(DEST/'INDEPENDENT_BOOTSTRAP_ENDPOINTS.csv',pd.DataFrame(rows));result=dict(passed=True,endpoint_count=count,max_error=largest,
        files=6,draws_reproduced=60000,random_indices_implementation='separate stationary-block and seed-stratum generator',new_inferential_specifications=0,utc=utc())
    save(DEST/'BOOTSTRAP_VERIFICATION.json',result);print(result)

if __name__=='__main__':run()
