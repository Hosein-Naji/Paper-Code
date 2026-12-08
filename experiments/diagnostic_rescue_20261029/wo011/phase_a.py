"""Bounded frozen-policy combined-clean-X sensitivity, no training."""
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
import torch
import numpy as np
import pandas as pd
from .common import *
from .evaluation import evaluate
from experiments.diagnostic_rescue_20261029.data import Panel
from experiments.diagnostic_rescue_20261029.stage1 import state_files
from experiments.final_study_20261028.inference import indices,sharpe_axis
MASKS=dict(macro=(14,15,16),macro_mean21=(14,15,16,1),macro_mean21_duplicates=(14,15,16,1,11,12))
HORIZONS=((33000,41000,50000),(25000,),(50000,))

def group(task):
    seed,arm,deadline=task;torch.set_num_threads(1);p=Panel('legacy').for_arm(arm,seed)
    if arm=='BXp':p.z=np.load(PRE/'placebos'/f'seed{seed}.npz')['z'][:len(p.dates)]
    source=OLD/'phase1/jobs'/f'SAC__s{seed}__{arm}';rows=[]
    for points in HORIZONS:
        files=state_files(source,points);states=[torch.load(f,map_location='cpu',weights_only=False)['actor'] for f in files];policy='_'.join(map(str,points))
        for label,cols in MASKS.items():
            check(deadline)
            reused=OUT/'stage1c'/f's{seed}_{arm}'/'X_macro__zero'
            if label=='macro' and len(points)==3 and (reused/'COMPLETE.json').exists():
                complete(reused);dest=reused;m=read(dest/'METRICS.json');reuse=True
            else:
                dest=RUN/'phase_a/paths'/f'{label}__{policy}__s{seed}__{arm}'
                def change(o,i,cols=cols):o=o.copy();o[np.array(cols)+17]=0.;return o
                identity=dict(work_order='WO011',seed=seed,arm=arm,mask=label,columns=cols,policy=points,actors={f.relative_to(ROOT).as_posix():sha(f) for f in files})
                m=evaluate(p,states,arm,dest,identity,mutate=change,deadline=deadline);reuse=False
            rows.append(dict(seed=seed,arm=arm,mask=label,policy=policy,reused_WO010=reuse,path=dest.relative_to(ROOT).as_posix(),**m))
    return rows

def inference(frame,deadline):
    means=[];contrasts=[];rngs={mode:list(indices(338,10,10000,13,mode)) for mode in ('time_only','joint','seed_only')}
    for (mask,policy),g in frame.groupby(['mask','policy']):
        check(deadline);returns={};rf=None
        for arm in ('BX','BXz','BXp'):
            array=[]
            for seed in SEEDS:
                row=g.loc[(g.arm==arm)&(g.seed==seed)].iloc[0];w=pd.read_csv(ROOT/row.path/'weekly.csv');w=w.loc[w.complete]
                if rf is None:rf=w.RF.to_numpy()
                else:np.testing.assert_array_equal(rf,w.RF.to_numpy())
                array.append(w.net_return.to_numpy())
            returns[arm]=np.stack(array)
        bb=[]
        for seed in SEEDS:
            root=OLD/'phase1/jobs'/f'SAC__s{seed}__B'/'evaluation/fee0.001_bandNone' if '_' in policy else OUT/'stage1a'/f's{seed}_B'/policy
            complete(root);w=pd.read_csv(root/'weekly.csv');w=w.loc[w.complete];np.testing.assert_array_equal(rf,w.RF.to_numpy());bb.append(w.net_return.to_numpy())
        returns['B']=np.stack(bb);point={a:sharpe_axis(v-rf) for a,v in returns.items()}
        for a,v in point.items():means.append(dict(mask=mask,policy=policy,arm=a,n=10,mean_Sharpe=float(v.mean())))
        for mode,draw_indices in rngs.items():
            samples={name:[] for name in ('BXz-BX','BXz-BXp','BXz-B')}
            for start in range(0,10000,64):
                check(deadline);batch=draw_indices[start:start+64];ti=np.stack([t for t,s in batch]);si=np.stack([s for t,s in batch]);ar=np.arange(len(batch))[:,None];level={}
                for a,v in returns.items():
                    values=sharpe_axis(v[:,ti].transpose(1,0,2)-rf[ti][:,None,:]);level[a]=values[ar,si]
                for b in ('BX','BXp','B'):samples['BXz-'+b].extend((level['BXz']-level[b]).mean(1))
            for b in ('BX','BXp','B'):
                v=point['BXz']-point[b];q=np.asarray(samples['BXz-'+b]);finite=q[np.isfinite(q)]
                contrasts.append(dict(mask=mask,policy=policy,contrast='BXz-'+b,n_pairs=10,mean=float(v.mean()),positive=int((v>0).sum()),
                    mode=mode,reps=10000,mean_block_weeks=13,low=float(np.quantile(finite,.025)),high=float(np.quantile(finite,.975)),invalid_draws=int((~np.isfinite(q)).sum()),
                    inferential_role='retrospective frozen-input sensitivity; conditional intervals do not adjust for search'))
    csv(RUN/'phase_a/SHARPE_LEVELS.csv',pd.DataFrame(means));csv(OUT/'PHASE_A_CLEAN_X_COUNTERFACTUALS.csv',pd.DataFrame(contrasts))

def run():
    handler();torch.set_num_threads(1);root=RUN/'phase_a';root.mkdir(parents=True,exist_ok=True);start=time.time()
    if (root/'STATUS.json').exists() and read(root/'STATUS.json')['status']=='COMPLETE':
        print('PhaseA already complete; no new actor rollouts or resampling',flush=True);return
    previous=read(root/'TIME.json') if (root/'TIME.json').exists() else dict(sessions=[])
    deadline=start+max(0,180-sum(s['seconds'] for s in previous['sessions']));state='RUNNING';rows=[]
    try:
        with ProcessPoolExecutor(max_workers=3) as pool:
            fs=[pool.submit(group,(s,a,deadline)) for s in SEEDS for a in ('BX','BXz','BXp')]
            for f in as_completed(fs):
                rows.extend(f.result());csv(root/'ALL_270_LEVELS.csv',pd.DataFrame(rows));print('PhaseA',len(rows),'/270 paths collected',flush=True)
        inference(pd.DataFrame(rows),deadline);state='COMPLETE'
    except BudgetStop as e:state='TIME_LIMIT_INCOMPLETE';print(str(e),flush=True)
    except BaseException as e:
        state='FAILED';note(root/'failures.jsonl',dict(utc=utc(),error=repr(e),traceback=__import__('traceback').format_exc()));raise
    finally:
        previous['sessions'].append(dict(seconds=time.time()-start,status=state));save(root/'TIME.json',previous)
        save(root/'STATUS.json',dict(status=state,paths_collected=len(rows),expected=270,utc=utc()))
    print('PhaseA',state,flush=True)
