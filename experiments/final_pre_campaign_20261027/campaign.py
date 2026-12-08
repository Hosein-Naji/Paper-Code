"""Complete main registry, schedule and explicit separate scientific release gate."""
import dataclasses
import time
import traceback
import torch
import numpy as np
import pandas as pd
from .common import *
from .runner import run_job,verify_seal
from .storage import verify_complete
from .evaluation import evaluate
from .resources import Resources
from .inference import PLACEBO_LENGTHS,stage1_metrics,stability

def registry():
    jobs=[]
    for algorithm in ('SAC','PPO','TD3'):
        seeds=(11,23,47,59,71,83,97,109,127,139) if algorithm=='SAC' else (11,23,47,59,71)
        arms=ARMS+('Bp','BXp') if algorithm=='SAC' else ARMS
        for seed in seeds:
            for arm in arms:jobs.append(dict(algorithm=algorithm,arm=arm,seed=seed,job_id=f'{algorithm}__s{seed}__{arm}',
                settings_reference=f'freeze.algorithms.{algorithm}',placebo_length=PLACEBO_LENGTHS[seed] if arm in ('Bp','BXp') else None,status='NOT_RUN'))
    return jobs

def scaled_schedule(algorithm,development_points,n_dev,n_final):
    quantum=1024 if algorithm=='PPO' else 1000
    points=sorted(set(int(np.ceil(k*n_final/n_dev/quantum))*quantum for k in development_points))
    maximum=max(points)
    if algorithm=='PPO':
        rollouts=maximum//1024
        return dict(points=points,transitions=maximum,rollouts=rollouts,minibatch_optimizer_steps=rollouts*40,actor_steps=rollouts*40,critic_steps=rollouts*40,
                    ratio=n_final/n_dev,workload_heuristic=True)
    return dict(points=points,cycles=maximum,transitions=5000+maximum,actor_steps=maximum if algorithm=='SAC' else maximum//2,
                critic_optimizer_steps=maximum,temperature_optimizer_steps=maximum if algorithm=='SAC' else 0,
                total_optimizer_steps=3*maximum if algorithm=='SAC' else maximum+maximum//2,ratio=n_final/n_dev,workload_heuristic=True)

def check_freeze(path):
    if not path:raise RuntimeError('Separate analysis-signed freeze artifact is required; development completion is insufficient')
    freeze=read(path);verify_seal()
    if freeze.get('schema')!='WO008_FINAL_FREEZE/v1' or freeze.get('release')!='APPROVED' or not freeze.get('signed_by') or not freeze.get('signed_utc'):
        raise ValueError('Unsigned/unapproved main freeze')
    if freeze['runtime_seal']!=sha(OUT/'RUNTIME_SEAL.json') or freeze['main_registry']!=sha(OUT/'MAIN_REGISTRY.json') or freeze['protocol']!=sha(OUT/'FINAL_PROTOCOL.json'):
        raise ValueError('Freeze identities differ from prepared package')
    if not read(OUT/'sources/RECONCILIATION.json')['ready'] or not read(OUT/'final_hmm/RESULT.json')['passed']:
        raise RuntimeError('Source or HMM readiness blocker')
    results=read(OUT/'DEVELOPMENT_RESULTS.json')
    if results['status']!='COMPLETE' or freeze['development_results']!=sha(OUT/'DEVELOPMENT_RESULTS.json'):
        raise ValueError('Incomplete or mismatched development evidence')
    n_final=read(OUT/'final_hmm/RESULT.json')['valid_transitions']
    for algorithm in ('SAC','PPO','TD3'):
        winner=results['selections'][algorithm];chosen=freeze['algorithms'][algorithm]
        if chosen['development_selection']!=winner:raise ValueError('Freeze does not match mechanical selection; dated amendment needed')
        if chosen['schedule']!=scaled_schedule(algorithm,winner['points'],494,n_final):raise ValueError('Final schedule differs')
    return freeze

def launch(freeze_path,resume=False,dry=False,chunk_pause=None):
    freeze=check_freeze(freeze_path)
    if dry:print(json.dumps(dict(ready_for_explicit_main_launch=True,jobs=100,freeze=sha(freeze_path),substantive_jobs_launched=0),indent=2));return
    from .final_data import FinalPanel
    install_handler();root=OUT/'main';root.mkdir(exist_ok=True)
    with QueueLock(root/'QUEUE.lock'):
        if (root/'QUEUE_STATUS.json').exists() and not resume:raise RuntimeError('Existing main requires --resume')
        status=dict(status='RUNNING',phase='final frozen deployment construction',current_job=None,freeze=sha(freeze_path));save(root/'QUEUE_STATUS.json',status)
        profile=read(root/'EXECUTION_PROFILE.json') if (root/'EXECUTION_PROFILE.json').exists() else dict(name='balanced',chunk_pause=.05)
        if chunk_pause is not None:
            if not 0<=chunk_pause<=5:raise ValueError('Chunk pause must be in [0,5]')
            profile['chunk_pause']=chunk_pause
        append(root/'profile_history.jsonl',dict(utc=utc(),**profile));save(root/'EXECUTION_PROFILE.json',profile)
        resources=Resources(root,chunk_pause=profile['chunk_pause'])
        try:
            panel=FinalPanel(deploy=True)
            for j in read(OUT/'MAIN_REGISTRY.json')['jobs']:
                check_stop();dest=root/'jobs'/j['job_id']
                if (dest/'COMPLETE.json').exists():verify_complete(dest);continue
                chosen=freeze['algorithms'][j['algorithm']];sel=chosen['development_selection'];schedule=chosen['schedule'];policy=tuple(schedule['points'])
                c=Config(algorithm=j['algorithm'],recipe=sel['recipe'],lr=sel['lr'],phase='main',checkpoint_counts=tuple([0]+list(policy)),
                    max_cycles=schedule.get('cycles',50000),rollouts=schedule.get('rollouts',54))
                status.update(phase='training and frozen own-account evaluation',current_job=j['job_id']);save(root/'QUEUE_STATUS.json',status)
                p=panel.for_arm(j['arm'],j['seed']);w=Work(root/'WORK.json',j['job_id'])
                try:
                    run_job(p,j,c,dest,w,resume=resume,resources=resources,identity_extra=dict(freeze=sha(freeze_path)))
                    states=[torch.load(dest/f'actor_{k:06d}.pt',map_location='cpu',weights_only=False)['actor'] for k in policy]
                    definitions=[(fee,None) for fee in (0.,.0005,.001,.0025,.005)] if j['algorithm']=='SAC' and j['arm'] in ARMS else [(.001,None)]
                    if j['algorithm']=='SAC' and j['arm'] in ARMS:definitions.append((.001,.02))
                    for fee,band in definitions:
                        folder=dest/'evaluation'/f'fee{fee}_band{band}'
                        evaluate(p,states,j['arm'],folder,dict(freeze=sha(freeze_path),job=j,policy=policy,fee=fee,band=band),
                            start='2020-01-01',end='2026-06-30',fee=fee,band=band,work=w,resources=resources)
                    save(dest/'COMPLETE.json',dict(identity=read(dest/'IDENTITY.json'),files={p.relative_to(dest).as_posix():sha(p) for p in dest.rglob('*')
                        if p.is_file() and p.name not in ('COMPLETE.json','JOB_STATUS.json') and 'states' not in p.parts}))
                finally:w.close('CLOSED')
            status.update(phase='conventional/passive sensitivities',current_job=None);save(root/'QUEUE_STATUS.json',status)
            from .conventional import prepare_conventional,run_path
            prepared=prepare_conventional(panel);save(root/'CONVENTIONAL_CONSTRUCTION.json',{k:v for k,v in prepared.items() if k!='rolling'})
            for fee in (0.,.0005,.001,.0025,.005):
                for variant in ('C0','C1','Cmean','fully_invested_C0','restricted_C0','equal_weight'):
                    for mix in ((.10,.25,.50) if variant in ('C1','Cmean') and fee==.001 else (.25,)):
                        w=Work(root/'WORK.json',f'{variant}_{fee}_{mix}')
                        try:run_path(panel,prepared,variant,root/'benchmarks'/f'{variant}_fee{fee}_mix{mix}',mixture=mix,fee=fee,resources=resources,work=w)
                        finally:w.close('CLOSED')
            published_paths(panel,root)
            # Event labels are next-week excess squared-return sum under the
            # frozen fitting threshold. Last and cutoff-crossing labels excluded.
            from experiments.final_methodology_run.data_stage1 import weekly_sum
            event_map=read(OUT/'final_hmm/EVENT_MAP.json');rv=weekly_sum(panel.f.market_excess_return.square()).reindex(panel.dates)
            ids=np.flatnonzero(panel.valid)[:-1];labels=(rv.to_numpy()[ids+1]>event_map['threshold']).astype(int)
            pred=(1-panel.p_high[ids])*event_map['q'][0]+panel.p_high[ids]*event_map['q'][1]
            save(root/'STAGE1_DIAGNOSTICS.json',stage1_metrics(pred,labels,event_map['event_rate']))
            pd.DataFrame(dict(signal=panel.dates[ids],target_end=panel.dates[ids+1],event=labels,probability=pred,
                high_state=panel.p_high[ids]>=.5,next_rv=rv.to_numpy()[ids+1])).to_csv(root/'STAGE1_DATED_EVENTS.csv',index=False)
            status.update(status='COMPLETE',phase='all frozen paths complete; inference/reporting',current_job=None)
        except Interrupted as e:status.update(status='INTERRUPTED',error=str(e))
        except BaseException as e:status.update(status='FAILED',error=repr(e),traceback=traceback.format_exc())
        finally:
            save(root/'QUEUE_STATUS.json',status)
            try:main_report()
            except BaseException as reporting_error:
                save(root/'REPORT_FAILURE.json',dict(error=repr(reporting_error),traceback=traceback.format_exc(),primary_status=status))
                print('Report failure; committed training preserved:',repr(reporting_error),flush=True)
                if status['status']=='COMPLETE':
                    status.update(status='REPORT_FAILED',error=repr(reporting_error));save(root/'QUEUE_STATUS.json',status)
        if status['status'] in ('FAILED','REPORT_FAILED'):raise RuntimeError(status['error'])

def published_paths(panel,root):
    from .calendar_metrics import weekly
    dates=panel.f.loc['2020-01-01':'2026-06-30'].index
    for name,col in [('market','market_total_return'),('RF','risk_free_return')]:
        d=pd.DataFrame(dict(date=dates,net_return=panel.f.loc[dates,col].to_numpy(),RF=panel.f.loc[dates,'risk_free_return'].to_numpy()))
        d['wealth']=(1+d.net_return).cumprod();dest=root/'published'/name;dest.mkdir(parents=True,exist_ok=True)
        d.to_parquet(dest/'daily_path.parquet',index=False);weekly(d).to_csv(dest/'weekly.csv',index=False)
        save(dest/'DEFINITION.json',dict(series=col,fees='published series definition, no invented replication fee',identity=panel.signature))

def main_report():
    from .reporting import uncertainty_from_paths
    from .storage import verify_complete
    root=OUT/'main';root.mkdir(exist_ok=True);jobs=registry();statuses=[];metrics_rows=[]
    paths={};base_week=None
    for j in jobs:
        dest=root/'jobs'/j['job_id'];status='NOT_RUN'
        if (dest/'COMPLETE.json').exists():verify_complete(dest);status='COMPLETE'
        statuses.append(dict(**j,actual_status=status))
        for file in (dest/'evaluation').glob('*/METRICS.json'):
            if not (file.parent/'COMPLETE.json').exists():continue
            metrics_rows.append(dict(**j,evaluation=file.parent.name,**read(file)))
        if status=='COMPLETE':
            w=pd.read_csv(dest/'evaluation/fee0.001_bandNone/weekly.csv',parse_dates=['date'])
            if j['algorithm']=='SAC':
                paths.setdefault(j['arm'],[]).append(w);base_week=w
    pd.DataFrame(metrics_rows).to_csv(root/'ALL_POLICY_METRICS.csv',index=False);save(root/'JOB_STATUS.json',statuses)
    complete=sum(s['actual_status']=='COMPLETE' for s in statuses)
    scientific_paths_complete=bool(complete==100 and (root/'QUEUE_STATUS.json').exists() and read(root/'QUEUE_STATUS.json')['status'] in ('COMPLETE','REPORT_FAILED')
        and (root/'STAGE1_DIAGNOSTICS.json').exists() and len(list((root/'benchmarks').glob('*/COMPLETE.json')))==34)
    if scientific_paths_complete:
        for arm in ('C0','C1','Cmean'):
            paths[arm]=[pd.read_csv(root/'benchmarks'/f'{arm}_fee0.001_mix0.25/weekly.csv',parse_dates=['date'])]
        out=root/'inference';out.mkdir(exist_ok=True);rf=base_week.loc[base_week.complete,'RF'].to_numpy()
        uncertainty_from_paths(paths,rf,out)
        for version in (13,26):
            subset=[s for s,L in PLACEBO_LENGTHS.items() if L==version];version_paths={}
            for arm in ('B','Bz','BX','BXz','Bp','BXp'):
                version_paths[arm]=[pd.read_csv(root/'jobs'/f'SAC__s{s}__{arm}'/'evaluation/fee0.001_bandNone/weekly.csv',parse_dates=['date']) for s in subset]
            uncertainty_from_paths(version_paths,rf,out/f'placebo_L{version}')
        stability_rows=[]
        for j in jobs:
            file=root/'jobs'/j['job_id']/'evaluation/fee0.001_bandNone/weekly.csv'
            stability_rows += [dict(job_id=j['job_id'],**r) for r in stability(pd.read_csv(file,parse_dates=['date']))]
        pd.DataFrame(stability_rows).to_csv(root/'ANNUAL_AND_LOYO_WEEKLY.csv',index=False)
        from .evidence import generate
        generate(root)
    text=f'# WO-008 main campaign — {"COMPLETE" if scientific_paths_complete else "NOT_RUN" if complete==0 else "PARTIAL"}\n\nCompleted jobs: {complete}/100. Final release requires a separate analysis-signed freeze and user launch.\n\nAll metrics, failures, seed-level paths and conditional uncertainty remain in this namespace. No desired-sign selection or automatic retuning.\n'
    atomic_bytes(OUT/'MAIN_STUDY_RESULTS.md',text.encode())
