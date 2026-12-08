"""All stage-one paths are exploratory; every attempted condition is retained."""
import time
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .common import *
from .data import Panel,prepare_cache,obs
from .evaluation import evaluate,actors_from
from experiments.foundation_revision_20261024.contracts import FEATURES,OBS_NAMES

ARCHIVES=((10000,),(17000,),(20000,),(25000,),(30000,),(33000,),(41000,),(50000,),
          (10000,17000,20000),(20000,25000,30000),(17000,25000,33000))

def state_files(source,points):
    manifest=source/'TRAINING_MANIFEST.json'
    if manifest.exists():
        expected=read(manifest)['files']
        for k in points:
            n=f'actor_{k:06d}.pt'
            if sha(source/n)!=expected[n]: raise ValueError('Source actor manifest mismatch: '+str(source/n))
    return [source/f'actor_{k:06d}.pt' for k in points]

def run_case(panel,source,points,arm,dest,meta,deadline,mutate=None):
    files=state_files(source,points)
    identity=dict(**meta,source={p.relative_to(ROOT).as_posix():sha(p) for p in files},points=points,panel=panel.signature,fee=.001)
    states=[torch.load(p,map_location='cpu',weights_only=False)['actor'] for p in files]
    return evaluate(panel,states,arm,dest,identity,deadline=deadline,mutate=mutate,design='legacy')

def append_level(rows,meta,m): rows.append(dict(**meta,**m))

def summarize_levels(frame,stem):
    csv(OUT/(stem+'_LEVELS.csv'),frame)
    if not len(frame): return
    keys=[x for x in ('stage','recipe','policy','variant') if x in frame.columns]
    aggregates=[];pairs=[]
    for kk,g in frame.groupby(keys,dropna=False):
        kk=(kk,) if len(keys)==1 else kk
        meta=dict(zip(keys,kk))
        for arm,a in g.groupby('arm'):
            aggregates.append(dict(**meta,arm=arm,seeds=len(a),**{k:float(a[k].mean()) for k in ('weekly_excess_sharpe','CAGR','max_daily_drawdown','mean_exposure','net_total_return')}))
        for a,b in [('Bz','B'),('BX','B'),('Bz','BX'),('BXz','BX'),('Bz','Bp'),('BXz','BXp')]:
            aa=g.loc[g.arm==a].set_index('seed');bb=g.loc[g.arm==b].set_index('seed');seeds=aa.index.intersection(bb.index)
            if len(seeds):
                v=aa.loc[seeds,'weekly_excess_sharpe']-bb.loc[seeds,'weekly_excess_sharpe']
                pairs.append(dict(**meta,contrast=a+'-'+b,paired_seeds=len(v),mean=float(v.mean()),SD=float(v.std(ddof=1)) if len(v)>1 else None,positive=int((v>0).sum()),negative=int((v<0).sum())))
    csv(OUT/(stem+'_MEANS.csv'),pd.DataFrame(aggregates));csv(OUT/(stem+'_CONTRASTS.csv'),pd.DataFrame(pairs))

def smooth_diagnostics(panel):
    from experiments.final_study_20261028.forecast import dated_events
    event=read(PRE/'final_hmm/EVENT_MAP.json');p=OUT/'cache';sm=np.load(p/'smooth.npz')['p_high'];train=panel.train
    rows=[]
    for name,values in [('original',panel.p_high),('tempered_tau4',sm)]:
        ev,_=dated_events(panel.f.loc['2020-01-01':'2026-06-30'],panel.dates[panel.valid],values[panel.valid],event)
        y=ev.event.to_numpy();q=ev.raw_forecast.to_numpy();v=values[panel.valid]
        rows.append(dict(representation=name,AUC=float(roc_auc_score(y,q)),Brier=float(np.mean((q-y)**2)),
            extreme_count=int(((v<1e-6)|(v>1-1e-6)).sum()),test_signals=len(v),extreme_fraction=float(((v<1e-6)|(v>1-1e-6)).mean()),
            train_mean=float(values[train].mean()),train_SD=float(values[train].std(ddof=0)),q_mapping='unchanged frozen through-2019 event map'))
    a,b=rows
    # Work-order gate is not relaxed on seeing outcomes. Exact AUC is measured;
    # no test-based tau or event recalibration is attempted.
    gate=abs(a['AUC']-b['AUC'])<=1e-12 and b['extreme_fraction']<.05 and b['Brier']<a['Brier']
    save(OUT/'SMOOTH_REPRESENTATION_CHECK.json',dict(rows=rows,strict_work_order_gate_passed=gate,
        D2_D4_training_eligible=gate,explanation='Tempered recursive filtering need not preserve rankings. No AUC/calibration improvement is assumed. Alternative log-odds branch is not silently searched.'))
    csv(OUT/'SMOOTH_REPRESENTATION_CHECK.csv',pd.DataFrame(rows))

def jacobian(panel,source,arm,seed,dest):
    path=dest/'JACOBIAN.csv'
    if path.exists(): return
    points=(33000,41000,50000);actors=actors_from([torch.load(p,map_location='cpu',weights_only=False)['actor'] for p in state_files(source,points)])
    actual=source/'evaluation/fee0.001_bandNone/decisions.parquet'
    dec=pd.read_parquet(actual);indices=panel.dates.get_indexer(pd.DatetimeIndex(dec.signal))
    x=np.stack([obs(panel.B[i],panel.X[i],panel.z[i],np.asarray(h),arm,'legacy') for i,h in zip(indices,dec.current_holdings)])
    o=torch.tensor(x,requires_grad=True)
    targets=[]
    for actor in actors:
        a=actor.sample(o,None,True)[0];c=a[:,:13]/a[:,:13].sum(-1,keepdim=True);e=a[:,13:]
        targets.append(torch.cat([e*c,1-e],-1))
    w=torch.stack(targets).mean(0);J=[]
    for k in range(14):J.append(torch.autograd.grad(w[:,k].sum(),o,retain_graph=k<13)[0].detach().numpy())
    J=np.stack(J,axis=1);value=np.abs(J).sum(1).mean(0)
    csv(path,pd.DataFrame(dict(seed=seed,arm=arm,coordinate=np.arange(60),feature=OBS_NAMES,mean_absolute_effective_weight_Jacobian_L1=value,signals=len(x))))

def report(status):
    root=OUT
    parts=['# WO-010 stage-one forensic report','',f'Status: **{status}**. All new paths are retrospective exploratory diagnostics on an already inspected test history. No retraining has occurred in Stage 1.','',
        'Frozen policies are reevaluated using their own evolving account, unchanged next-close execution and 10 bp risky L1 fees. Early checkpoint inspection is test-informed selection and does not replace WO-009. Zeroing/permutation changes inputs outside their joint support; it is a sensitivity diagnostic, not causal identification or proof of a necessary feature.','']
    for stem in ('STAGE1A','STAGE1B','STAGE1C'):
        p=root/(stem+'_LEVELS.csv')
        if p.exists(): parts.append(f'- {stem}: {len(pd.read_csv(p))} completed paths; see `{stem}_LEVELS.csv`, `_MEANS.csv` and `_CONTRASTS.csv`.')
    smooth=root/'SMOOTH_REPRESENTATION_CHECK.json'
    if smooth.exists(): parts+=['','## Frozen-filter temperature check','',json.dumps(read(smooth),indent=2)]
    a=root/'STAGE1A_CONTRASTS.csv'
    if a.exists():
        f=pd.read_csv(a);q=f.loc[f.contrast.isin(['Bz-B','BXz-BX'])]
        parts+=['','## Archived horizon effects','',q.to_markdown(index=False)]
    c=root/'STAGE1C_FEATURE_RANKING.csv'
    if c.exists():parts+=['','## Frozen-policy sensitivity ranking','',pd.read_csv(c).to_markdown(index=False),
        '', 'The five-feature D1 price-based set remains fixed from the work order (mom63,mom126,spread_mean21,equity_bond_corr63,market_down21). Test sensitivities are reported alongside it; they do not establish an exact optimal 4–8-feature subset. D1/BX drops four redundant coordinates; this is an exploratory matched design, not a repair of corrupted WO-009 data.']
    parts+=['','## Boundaries and interpretation','',
        'The proposed square-root-of-dimension explanation of saturation, the overtraining explanation and a causal buy-the-dip story are hypotheses. A positive score–exposure association is descriptive, not itself a software defect. Frozen scalers/filter parameters use only the historical training cutoff. New trial ranking uses known 2020–2026 returns, so new-seed extensions assess seed variability conditional on selected data; bootstrap intervals omit search uncertainty. No result is promised to meet the rescue thresholds.','']
    atomic(root/'STAGE1_FORENSIC_REPORT.md','\n'.join(parts).encode('utf8'))

def group_worker(task):
    """Read-only saved policies, independent output roots, one CPU thread."""
    torch.set_num_threads(1)
    kind,seed,arm,recipe,deadline=task;p=Panel(old=kind=='b');rows=[];missing=[]
    if kind=='a':
        source=OLD/'phase1/jobs'/f'SAC__s{seed}__{arm}';pp=p.for_arm(arm,seed)
        if arm.endswith('p'):pp.z=np.load(PRE/'placebos'/f'seed{seed}.npz')['z'][:len(p.dates)]
        for points in ARCHIVES:
            check(deadline);policy='_'.join(map(str,points));meta=dict(stage='WO009_archives',recipe='R0',seed=seed,arm=arm,policy=policy)
            m=run_case(pp,source,points,arm,OUT/'stage1a'/f's{seed}_{arm}'/policy,meta,deadline);append_level(rows,meta,m)
    elif kind=='b':
        origin='WO008' if recipe=='R0_GPU' else 'WO007'
        source=(PRE/'development/jobs'/f'SAC__{recipe}__lr0.0003__s{seed}__{arm}' if origin=='WO008' else ROOT/'outputs/rl_calibration_20261026/calibration/jobs'/f'{recipe}__seed{seed}__{arm}')
        for points in ((10000,),(25000,),(20000,25000,30000),(50000,)):
            check(deadline);policy='_'.join(map(str,points));meta=dict(stage=origin,recipe=recipe,seed=seed,arm=arm,policy=policy)
            if not all((source/f'actor_{k:06d}.pt').exists() for k in points):missing.append(dict(**meta,reason='Actor archive absent; no reconstruction by retraining'));continue
            dest=OUT/'stage1b'/f'{origin}_{recipe}_s{seed}_{arm}'/policy
            m=run_case(p,source,points,arm,dest,meta,deadline)
            dec=pd.read_parquet(dest/'decisions.parquet');ix=p.dates.get_indexer(pd.DatetimeIndex(dec.signal));ex=np.stack(dec.proposed_effective_target)[:,:13].sum(1)
            m['Pearson_actual_p_proposed_exposure']=float(np.corrcoef(p.p_high[ix],ex)[0,1]) if ex.std()>0 else None
            append_level(rows,meta,m)
    else:
        source=OLD/'phase1/jobs'/f'SAC__s{seed}__{arm}';dest=OUT/'stage1c'/f's{seed}_{arm}';dest.mkdir(parents=True,exist_ok=True)
        check(deadline);jacobian(p,source,arm,seed,dest)
        cases=[('factual','none',())]
        for block,cols in BLOCKS.items():cases.extend([(block,'zero',cols),(block,'keep',cols),(block,'permute',cols)])
        for i,name in enumerate(FEATURES):cases.extend([(name,'zero',(i,)),(name,'permute',(i,))])
        for label,mode,columns in cases:
            check(deadline);variant=label+'__'+mode
            rng=np.random.default_rng([1010,seed,100+sum(columns)]);test=np.flatnonzero(p.valid);mapping=dict(zip(test,rng.permutation(test)))
            def change(o,i,mode=mode,columns=columns,mapping=mapping):
                out=o.copy();cols=np.asarray(columns,dtype=int)
                if mode=='zero':out[cols+17]=0
                elif mode=='keep':out[17:34]=0;out[cols+17]=p.X[i,list(columns)]
                elif mode=='permute':out[cols+17]=p.X[mapping[i],list(columns)]
                return out
            meta=dict(stage='frozen_X_sensitivity',recipe='R0',seed=seed,arm=arm,policy='33000_41000_50000',variant=variant)
            m=run_case(p,source,(33000,41000,50000),arm,dest/variant,meta,deadline,change);append_level(rows,meta,m)
    return rows,missing

def run(limit_seconds=1200):
    from concurrent.futures import ProcessPoolExecutor,as_completed
    handler();torch.set_num_threads(1);start=time.time();OUT.mkdir(parents=True,exist_ok=True)
    prior=read(OUT/'STAGE1_TIME.json') if (OUT/'STAGE1_TIME.json').exists() else dict(sessions=[])
    # The entire forensic allowance, including earlier partial attempts,
    # remains bounded; a fresh invocation does not create another 20 minutes.
    charged=sum(x['seconds'] for x in prior['sessions']);deadline=start+max(0,limit_seconds-charged)
    status='RUNNING';missing=[]
    save(OUT/'STAGE1_STATUS.json',dict(status='RUNNING',utc=utc()))
    try:
        check(deadline);prepare_cache();smooth_diagnostics(Panel())
        all_tasks=dict(a=[('a',s,a,'R0',deadline) for s in SEEDS for a in ARMS],
            b=[('b',s,a,r,deadline) for r,seeds in [('R0_GPU',(47,59,71)),('R0',(11,23)),('T25',(11,23))] for s in seeds for a in ARMS[:4]],
            c=[('c',s,a,'R0',deadline) for s in SEEDS for a in ('BX','BXz')])
        for kind,tasks in all_tasks.items():
            rows=[]
            with ProcessPoolExecutor(max_workers=3) as pool:
                futures=[pool.submit(group_worker,t) for t in tasks]
                for future in as_completed(futures):
                    check(deadline);part,miss=future.result();rows.extend(part);missing.extend(miss)
                    summarize_levels(pd.DataFrame(rows),'STAGE1'+kind.upper())
                    print('Stage1'+kind.upper(),len(rows),'paths collected',flush=True)
            if kind=='b':save(OUT/'STAGE1B_MISSING_ARCHIVES.json',missing)
        js=[pd.read_csv(f) for f in (OUT/'stage1c').glob('*/JACOBIAN.csv')]
        csv(OUT/'STAGE1C_JACOBIAN_ALL.csv',pd.concat(js,ignore_index=True))
        j=pd.concat(js).groupby(['coordinate','feature']).mean(numeric_only=True).reset_index().sort_values('mean_absolute_effective_weight_Jacobian_L1',ascending=False)
        csv(OUT/'STAGE1C_FEATURE_RANKING.csv',j.loc[j.coordinate.between(17,33)])
        f=pd.read_csv(OUT/'STAGE1C_LEVELS.csv');base=f.loc[f.variant=='factual__none'].set_index(['seed','arm']).weekly_excess_sharpe
        effects=[dict(seed=r.seed,arm=r.arm,variant=r.variant,Sharpe_change=r.weekly_excess_sharpe-base.loc[(r.seed,r.arm)]) for r in f.itertuples()]
        csv(OUT/'STAGE1C_INTERVENTION_EFFECTS.csv',pd.DataFrame(effects));status='COMPLETE'
    except Stop as e:status='PAUSED';print(str(e),flush=True)
    except BaseException as e:
        status='FAILED';note(OUT/'failures.jsonl',dict(stage='parallel stage1',utc=utc(),error=repr(e),traceback=__import__('traceback').format_exc()));raise
    finally:
        prior['sessions'].append(dict(start_epoch=start,seconds=time.time()-start,status=status));save(OUT/'STAGE1_TIME.json',prior)
        save(OUT/'STAGE1_STATUS.json',dict(status=status,utc=utc()));report(status)
    return status
