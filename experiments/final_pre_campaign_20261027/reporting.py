"""All candidates retained; incomplete grids cannot win a ranking."""
import functools
import torch
import numpy as np
import pandas as pd
from .common import *
from .runner import policy_definitions,points
from .storage import verify_complete
from .inference import contrasts,bootstrap,stability

def select_candidate(candidates):
    complete=[c for c in candidates if c['complete'] and c['score'] is not None]
    if not complete:return None
    # Tie class is defined relative to the numerical maximum, not a
    # non-transitive pairwise comparison between nearly tied candidates.
    best=max(c['score'] for c in complete);tied=[c for c in complete if best-c['score']<=1e-6]
    def priority(c):return (c['recipe']!='R0_GPU',len(c['points'])>1,max(c['points']),c['lr'])
    return min(tied,key=priority)

def development_report():
    root=OUT/'development';jobs=development_jobs();rows=[];statuses=[];candidates=[];all_levels=[]
    for j in jobs:
        d=root/'jobs'/j['job_id'];complete=(d/'COMPLETE.json').exists();status='NOT_RUN'
        if complete:verify_complete(d);status='COMPLETE'
        elif (d/'JOB_STATUS.json').exists():status=read(d/'JOB_STATUS.json')['status']
        if (d/'FAILED.json').exists():status='FAILED'
        statuses.append(dict(**j,actual_status=status))
        for path in sorted((d/'validation').glob('*/METRICS.json')):
            if not (path.parent/'COMPLETE.json').exists():continue
            verify_complete(path.parent);policy=tuple(int(x) for x in path.parent.name.split('_'))
            rows.append(dict(**j,actual_status=status,policy='_'.join(map(str,policy)),points=policy,**read(path)))
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/'DEVELOPMENT_CHECKPOINTS.csv',index=False)
    for algorithm in ('SAC','PPO','TD3'):
        for recipe in (('R0_GPU','R0_L2_GPU') if algorithm=='SAC' else ('R0_GPU',)):
            for lr in ((.0003,) if algorithm=='SAC' else (.0003,.0001)):
                config=Config(algorithm=algorithm,recipe=recipe,lr=lr);seeds=(47,59,71) if algorithm=='SAC' else (47,59)
                for policy in policy_definitions(config):
                    subset=[];full=[]
                    for seed in seeds:
                        for arm in (ARMS if algorithm=='SAC' else ('B','Bz')):
                            js=[j for j in jobs if j['algorithm']==algorithm and j['recipe']==recipe and j['lr']==lr and j['seed']==seed and j['arm']==arm]
                            good=[r for r in rows if r['job_id']==js[0]['job_id'] and r['points']==policy and r['actual_status']=='COMPLETE']
                            if len(good)==1:full+=good
                            if arm in ('B','Bz') and len(good)==1:subset+=good
                    needed=len(seeds)*(4 if algorithm=='SAC' else 2)
                    valid=len(full)==needed and len(subset)==2*len(seeds) and all(r['weekly_excess_sharpe'] is not None for r in subset)
                    score=float(np.mean([r['weekly_excess_sharpe'] for r in subset])) if valid else None
                    levels={a:[next(r['weekly_excess_sharpe'] for r in full if r['arm']==a and r['seed']==s) for s in seeds]
                            for a in (ARMS if algorithm=='SAC' else ('B','Bz'))} if valid else {}
                    candidates.append(dict(algorithm=algorithm,recipe=recipe,lr=lr,points=policy,complete=valid,score=score,
                        levels=levels,paired_contrasts=contrasts(levels) if valid else {},
                        seed_uncertainty={a+'-'+b:dict(values=(np.asarray(levels[a])-levels[b]).tolist(),SD=float(np.std(np.asarray(levels[a])-levels[b],ddof=1)),
                            minimum=float(np.min(np.asarray(levels[a])-levels[b])),maximum=float(np.max(np.asarray(levels[a])-levels[b])),n=len(seeds))
                            for a,b in [('Bz','B')]+([('BXz','BX'),('Bz','BX'),('BX','B')] if algorithm=='SAC' else [])} if valid else {},
                        expected_grid=needed,observed=len(full)))
    selections={a:select_candidate([c for c in candidates if c['algorithm']==a]) if all(j['actual_status']=='COMPLETE' for j in statuses if j['algorithm']==a) else None
                for a in ('SAC','PPO','TD3')}
    complete=sum(j['actual_status']=='COMPLETE' for j in statuses)
    diagnostics=[dict(**j,actual_status='COMPLETE' if (root/'saved_diagnostics'/j['diagnostic_id']/'COMPLETE.json').exists() else 'NOT_RUN') for j in __import__('experiments.final_pre_campaign_20261027.evaluation',fromlist=['old_diagnostics']).old_diagnostics()]
    diagnostic_rows=[]
    for j in diagnostics:
        d=root/'saved_diagnostics'/j['diagnostic_id']
        if j['actual_status']!='COMPLETE':continue
        verify_complete(d);m=read(d/'METRICS.json');original=[]
        source=ROOT/'outputs/rl_calibration_20261026/calibration/jobs'/f"{j['recipe']}__seed{j['seed']}__{j['arm']}"/'validation'
        for point in j['points']:original.append(dict(point=point,**read(source/f'update_{point:06d}'/'METRICS.json')))
        diagnostic_rows.append(dict(job=j,executed=m,original_singles=original,
            no_order_minus_zero_band_Sharpe=m['weekly_excess_sharpe']-original[0]['weekly_excess_Sharpe_sqrt52'] if j['band'] is not None and m['weekly_excess_sharpe'] is not None and original[0]['weekly_excess_Sharpe_sqrt52'] is not None else None,
            disclaimer='historical CPU policies; no pooled five-seed GPU panel'))
    save(OUT/'SAVED_DIAGNOSTIC_RESULTS.json',diagnostic_rows)
    charge=read(root/'WORK.json') if (root/'WORK.json').exists() else {'sessions':[]}
    payload=dict(status='COMPLETE' if complete==40 and all(d['actual_status']=='COMPLETE' for d in diagnostics) else 'NOT_RUN' if not rows else 'PARTIAL',
        jobs=statuses,candidates=candidates,selections=selections,saved_diagnostics=diagnostics,saved_diagnostic_metrics=diagnostic_rows,actual_work=charge,
        old_CPU_seeds='historical WO007 11/23, separate; not pooled with fresh GPU seeds',main_release='NOT_AUTHORIZED',code_seal=sha(OUT/'RUNTIME_SEAL.json') if (OUT/'RUNTIME_SEAL.json').exists() else None)
    save(OUT/'DEVELOPMENT_RESULTS.json',payload)
    text=['# WO-008 development results — '+payload['status'],'',f'Completed jobs: {complete}/40. Saved diagnostic paths: {sum(d["actual_status"]=="COMPLETE" for d in diagnostics)}/48.',
          'Fit through 2013; continuous 2014–2018 validation. Fresh CUDA seeds 47/59/71 (SAC),47/59 (PPO/TD3). Historical CPU evidence remains separate.',
          'Mechanical choices require analysis confirmation; this report never releases the main campaign.','',
          '| Algorithm | Recipe/LR | Policy counts | Complete grid | Balanced B/Bz score |','|---|---|---|---|---|']
    for c in candidates:text.append(f"| {c['algorithm']} | {c['recipe']}/{c['lr']} | {c['points']} | {c['observed']}/{c['expected_grid']} | {c['score']} |")
    text+=['','All candidate levels and paired contrasts: DEVELOPMENT_RESULTS.json. All checkpoint behavior, return/risk/cost metrics: DEVELOPMENT_CHECKPOINTS.csv.',
           'Learning/replay/date coverage and logical counters: each TRAINING_COMPLETE.json. Physical optimizer/transition/time charges include failures/restarts: development/WORK.json.',
           '', 'Mechanical recommendations: '+str(selections),'', '| Job | Status |','|---|---|']
    text += [f"| {j['job_id']} | {j['actual_status']} |" for j in statuses]
    atomic_bytes(OUT/'WO-008_DEVELOPMENT_RESULTS.md','\n'.join(text).encode())
    return payload

def uncertainty_from_paths(paths,rf,output,*,reps=10000):
    """paths arm -> list of common dated weekly DataFrames (one for deterministic refs)."""
    dates=None;arrays={}
    for arm,frames in paths.items():
        data=[]
        for frame in frames:
            frame=frame.loc[frame.complete];ix=pd.DatetimeIndex(frame.date)
            if dates is None:dates=ix
            if not dates.equals(ix):raise ValueError('Inference requires identical complete-week rows')
            data.append(frame.net_return.to_numpy())
        arrays[arm]=np.asarray(data[0]) if arm.startswith('C') else np.stack(data)
    for length in (13,2,4,8,26):
        path=output/f'BOOTSTRAP_L{length}.json';identity=object_hash(dict(arrays=arrays,rf=rf,reps=reps,length=length,implementation=sha(__file__)))
        if path.exists():
            if read(path).get('_input_identity')!=identity:raise ValueError('Saved inference identity differs; dated correction required')
            continue
        result=bootstrap(arrays,rf,reps=reps,length=length);result['_input_identity']=identity;save(path,result)
