"""Read saved paths/metadata, emit complete or explicitly partial results."""
import pandas as pd
import numpy as np
from .common import *

def summarize():
    from .runner import verify_complete
    registry=read(OUT/'CALIBRATION_REGISTRY.json')['jobs'];root=OUT/'calibration'
    states=[];rows=[]
    for job in registry:
        dest=root/'jobs'/job['job_id']
        state={'status':'NOT_RUN','updates':0,'transitions':0}
        if (dest/'COMPLETE.json').exists():
            meta=verify_complete(dest);state.update(status='COMPLETE',updates=meta['updates'],transitions=meta['transitions'])
        elif (dest/'JOB_STATUS.json').exists():state=read(dest/'JOB_STATUS.json')
        states.append({**job,**state})
        for point in CHECKPOINTS:
            folder=dest/'validation'/f'update_{point:06d}'
            if not (folder/'COMPLETE.json').exists():continue
            verify_complete(folder)
            m=read(folder/'METRICS.json');d=pd.read_parquet(folder/'daily_path.parquet');r=d.net_return.to_numpy()
            rows.append({**job,'checkpoint_update':point,**m,
                         'raw_financial_reward':float((np.log1p(r)-2.5*r*r).sum()),'evaluation_complete':True})
    csv_save(OUT/'CALIBRATION_CHECKPOINT_SUMMARY.csv',pd.DataFrame(rows))
    save(OUT/'CALIBRATION_JOB_STATUS.json',states)
    contrasts=[];initialization=[]
    for recipe in RECIPES:
        for seed in SEEDS:
            for point in CHECKPOINTS:
                lookup={r['arm']:r for r in rows if r['recipe']==recipe and r['seed']==seed and r['checkpoint_update']==point}
                for label,a,b in [('Bz_minus_B','Bz','B'),('BXz_minus_BX','BXz','BX')]:
                    complete=a in lookup and b in lookup
                    av=lookup[a]['weekly_excess_Sharpe_sqrt52'] if complete else None
                    bv=lookup[b]['weekly_excess_Sharpe_sqrt52'] if complete else None
                    contrasts.append({'recipe':recipe,'seed':seed,'checkpoint':point,'contrast':label,
                         'pair_complete':complete,'Sharpe_increment':av-bv if av is not None and bv is not None else None})
    for seed in SEEDS:
        for arm in ARMS:
            for point in CHECKPOINTS:
                lookup={r['recipe']:r for r in rows if r['seed']==seed and r['arm']==arm and r['checkpoint_update']==point}
                complete='T25' in lookup and 'R25' in lookup
                a=lookup['T25']['weekly_excess_Sharpe_sqrt52'] if complete else None
                b=lookup['R25']['weekly_excess_Sharpe_sqrt52'] if complete else None
                initialization.append({'seed':seed,'arm':arm,'checkpoint':point,'pair_complete':complete,
                    'T25_minus_R25_Sharpe':a-b if a is not None and b is not None else None})
    csv_save(OUT/'CALIBRATION_INFORMATION_CONTRASTS.csv',pd.DataFrame(contrasts))
    csv_save(OUT/'CALIBRATION_INITIALIZATION_CONTRASTS.csv',pd.DataFrame(initialization))
    ranking=[]
    for recipe in RECIPES:
        final=[r for r in rows if r['recipe']==recipe and r['checkpoint_update']==50000]
        values=[r['weekly_excess_Sharpe_sqrt52'] for r in final]
        recipe_states=[s for s in states if s['recipe']==recipe]
        complete=(len(recipe_states)==8 and all(s['status']=='COMPLETE' for s in recipe_states)
                  and len(final)==8 and all(v is not None and np.isfinite(v) for v in values))
        ranking.append({'recipe':recipe,'complete_engineering_valid':complete,'completed_50k_jobs':len(final),
                        'mean_eight_50k_Sharpes':float(np.mean(values)) if complete else None})
    valid=sorted([r for r in ranking if r['complete_engineering_valid']],key=lambda x:-x['mean_eight_50k_Sharpes'])
    for i,row in enumerate(valid,1):row['mechanical_rank']=i
    csv_save(OUT/'CALIBRATION_MECHANICAL_RANKING.csv',pd.DataFrame(valid+[r for r in ranking if not r['complete_engineering_valid']]))
    refs=[]
    for folder in sorted((OLD/'pilot/benchmarks').iterdir()):
        if folder.is_dir():refs.append({'benchmark':folder.name,**read(folder/'METRICS.json')})
    csv_save(OUT/'CALIBRATION_BENCHMARK_SUMMARY.csv',pd.DataFrame(refs))
    count=sum(s['status']=='COMPLETE' for s in states)
    queue=read(root/'QUEUE_STATUS.json') if (root/'QUEUE_STATUS.json').exists() else {'status':'NOT RUN'}
    budget=read(root/'BUDGET.json') if (root/'BUDGET.json').exists() else {'jobs':{}}
    seconds=sum(r['charged_seconds'] for r in budget['jobs'].values())
    physical=sum(r['physical_updates_upper'] for r in budget['jobs'].values())
    logical=sum(s.get('updates',0) for s in states)
    status='COMPLETE' if count==32 and len(rows)==160 else 'PARTIAL' if queue['status']!='NOT RUN' or rows else 'NOT RUN'
    text=f'''# WO-007 calibration results — {status}

Development only: fit through 2013, validation 2014–2018. No final refit/test.

Verified completed jobs: **{count}/32**. Completed checkpoint evaluations: **{len(rows)}/160**.
Logical saved updates: **{logical:,}/1,600,000**. Charged physical update upper count: **{physical:,}/1,600,000**.
Charged active time: **{seconds/3600:.3f}/10 hours**. Queue: **{queue['status']}**.

All R0 references are fresh on the corrected density/exact-restore implementation. Old WO-006 outcomes are historical, not a version-matched R0 control. No automatic final recipe selection.

| Recipe | Seed | Arm | Status | Saved updates |
|---|---:|---|---|---:|
'''
    for s in states:text+=f"| {s['recipe']} | {s['seed']} | {s['arm']} | {s['status']} | {s.get('updates',0)} |\n"
    text+='\n## Fixed 50k comparison\n\n| Recipe | Seed | Arm | Net return | Weekly excess Sharpe | Raw financial reward | Mean cash |\n|---|---:|---|---:|---:|---:|---:|\n'
    for r in rows:
        if r['checkpoint_update']==50000:
            text+=f"| {r['recipe']} | {r['seed']} | {r['arm']} | {r['net_total_return']:.6f} | {r['weekly_excess_Sharpe_sqrt52']} | {r['raw_financial_reward']:.6f} | {r['mean_cash']:.6f} |\n"
    text+='\n## Mechanical common-recipe ranking\n\nThe declared arithmetic mean of eight 50k seed/arm net Sharpes is reported only for complete recipes. This is not ensemble performance or an automatic selection.\n\n'
    for r in valid:text+=f"- {r['mechanical_rank']}. {r['recipe']}: {r['mean_eight_50k_Sharpes']:.6f}\n"
    if not valid:text+='No complete recipe is rankable yet.\n'
    text+='''
Inspect both-seed B/BX health and all treatment/initialization trade-offs before analysis selection. A positive regime gap with deteriorating controls is insufficient. All checkpoints, failed/incomplete jobs and undefined metrics remain visible in the CSVs and statuses. No best-checkpoint replacement or automatic extra candidate.

CALIBRATION_CHECKPOINT_SUMMARY.csv includes full return/CAGR, drawdown, concentration, exposure, fees, turnover and reward fields. CALIBRATION_INFORMATION_CONTRASTS.csv records Bz−B and BXz−BX; CALIBRATION_INITIALIZATION_CONTRASTS.csv records T25−R25. CALIBRATION_BENCHMARK_SUMMARY.csv reuses the unchanged references; conventional increments are unchanged from WO-006 and retained separately. Training diagnostics and timing/coverage remain under calibration/jobs. Inspect alpha/entropy trajectories, learning losses/gradients and deterministic versus stochastic allocations; the preparation gradient/attainability evidence is in LEARNING_DIAGNOSIS.md and diagnostics/.

Two seeds and a selected development sample do not establish final uncertainty. Return this report and supporting evidence to analysis. No final fit/test, PPO/TD3, placebos or subsequent batch is launched by summarization.
'''
    atomic_bytes(OUT/'WO-007_CALIBRATION_RESULTS.md',text.encode())
    return {'status':status,'complete_jobs':count,'checkpoint_evaluations':len(rows),'logical_updates':logical,
            'physical_updates_upper':physical,'charged_seconds':seconds}
