"""Deferred explicit Phase2. Locked development selection, compatible TD3 resume."""
import signal
import traceback
import torch
import numpy as np
import pandas as pd
from .common import *
from .registry import jobs,path_folder,paths
from .storage import verify_complete,complete_path
from experiments.final_pre_campaign_20261027.campaign import scaled_schedule
from experiments.final_pre_campaign_20261027.reporting import select_candidate

def selections():
    registry=read(OUT/'PHASE2_REGISTRY.json');candidates=[];selection={};manifests={}
    for algorithm in ('PPO','TD3'):
        grid=[j for j in registry['development'] if j['algorithm']==algorithm]
        for j in grid:
            d=PARENT/'development/jobs'/j['job_id'];verify_complete(d);manifests[j['job_id']]=sha(d/'COMPLETE.json')
        for lr in (.0003,.0001):
            for policy in CANDIDATES:
                points=tuple(int(np.ceil(k/1024))*1024 for k in policy) if algorithm=='PPO' else tuple(policy)
                rows=[]
                for j in grid:
                    if j['lr']!=lr:continue
                    dest=PARENT/'development/jobs'/j['job_id']/'validation'/'_'.join(map(str,points));verify_complete(dest)
                    score=read(dest/'METRICS.json')['weekly_excess_sharpe']
                    if score is None:raise ValueError('Undefined appendix development score; no seed exclusion')
                    rows.append(dict(seed=j['seed'],arm=j['arm'],Sharpe=score))
                if len(rows)!=4:raise ValueError('Incomplete appendix candidate grid')
                candidates.append(dict(algorithm=algorithm,recipe='R0_GPU',lr=lr,points=points,complete=True,score=float(np.mean([r['Sharpe'] for r in rows])),seed_levels=rows))
        chosen=select_candidate([c for c in candidates if c['algorithm']==algorithm])
        selection[algorithm]=dict(development_selection=chosen,schedule=scaled_schedule(algorithm,chosen['points'],494,807))
    return dict(candidates=candidates,selections=selection,development_manifests=manifests)

def run(*,chunk_pause=None):
    from .release import verify_inputs
    verify_inputs();phase1=read(OUT/'phase1/REPORT_STATUS.json')
    if phase1['status']!='CORE_COMPLETE_APPENDIX_PENDING':raise ValueError('Core report not complete; appendix remains deferred')
    install_handler();root=OUT/'phase2';root.mkdir(exist_ok=True)
    with QueueLock(OUT/'sequence/QUEUE.lock'):
        # Complete the original development jobs with their original exact
        # runtime/config/identity. No state migration, reset or work deletion.
        import experiments.final_pre_campaign_20261027.common as original
        from experiments.final_pre_campaign_20261027.runner import run_job as old_run,evaluate_job as old_evaluate,verify_seal as old_verify
        from experiments.final_pre_campaign_20261027.resources import Resources as OldResources
        old_verify();original.STOP=False
        from . import common
        def bridge(*_):
            common.STOP=True;original.STOP=True;print('Stop requested; committing compatible appendix state.',flush=True)
        signal.signal(signal.SIGINT,bridge)
        pause=.05 if chunk_pause is None else chunk_pause
        if not 0<=pause<=5:raise ValueError('Invalid chunk pause')
        status=dict(status='RUNNING',phase='retained appendix development',utc=utc());save(root/'STATUS.json',status)
        try:
            with original.QueueLock(PARENT/'development/QUEUE.lock'):
                from experiments.rl_calibration_20261026.environment import Panel
                panel=Panel();resources=OldResources(root,chunk_pause=pause)
                for j in read(OUT/'PHASE2_REGISTRY.json')['development']:
                    check_stop();dest=PARENT/'development/jobs'/j['job_id']
                    if (dest/'COMPLETE.json').exists():verify_complete(dest);continue
                    status['current_job']=j['job_id'];save(root/'STATUS.json',status)
                    work=original.Work(PARENT/'development/WORK.json',j['job_id'])
                    c=original.Config(algorithm=j['algorithm'],recipe=j['recipe'],lr=j['lr'])
                    try:
                        old_run(panel,j,c,dest,work,resume=True,resources=resources)
                        old_evaluate(panel,j,c,dest,work,resources)
                    finally:work.close('CLOSED')
            check_stop();selected=selections()
            values=dict(schema=SCHEMA,phase=2,scientific_root=sha(OUT/'PHASE1_RELEASE.json'),runtime=sha(OUT/'RUNTIME_SEAL.json'),
                registry=sha(OUT/'PHASE2_REGISTRY.json'),**selected)
            immutable_json(OUT/'PHASE2_RELEASE.json',values)
            from .final_data import FinalPanel
            from .resources import Resources
            from .runner import run_job
            from .evaluation import evaluate
            panel=FinalPanel(deploy=True);resources=Resources(root,chunk_pause=pause)
            for j in jobs(2):
                check_stop();dest=root/'jobs'/j['job_id']
                if (dest/'COMPLETE.json').exists():verify_complete(dest);continue
                chosen=selected['selections'][j['algorithm']];sel=chosen['development_selection'];schedule=chosen['schedule'];points=tuple(schedule['points'])
                c=Config(algorithm=j['algorithm'],recipe='R0_GPU',lr=sel['lr'],phase='appendix',checkpoint_counts=(0,)+points,
                    max_cycles=schedule.get('cycles',50000),rollouts=schedule.get('rollouts',54))
                work=Work(root/'WORK.json',j['job_id'])
                try:
                    run_job(panel,j,c,dest,work,resume=True,resources=resources,identity_extra=dict(appendix_release=sha(OUT/'PHASE2_RELEASE.json')))
                    check_stop();states=[torch.load(dest/f'actor_{k:06d}.pt',map_location='cpu',weights_only=False)['actor'] for k in points]
                    folder=dest/'evaluation/fee0.001_bandNone'
                    evaluate(panel,states,j['arm'],folder,dict(release=sha(OUT/'PHASE2_RELEASE.json'),job=j,members=points),start='2020-01-01',end='2026-06-30',work=work,resources=resources)
                    complete_path(dest,read(dest/'IDENTITY.json'),['IDENTITY.json','TRAINING_COMPLETE.json','TRAINING_MANIFEST.json','evaluation/fee0.001_bandNone/COMPLETE.json'])
                finally:work.close('CLOSED')
            check_stop();report();status.update(status='FULL_STUDY_COMPLETE',phase='appendix and core reports complete')
        except (Interrupted,original.Interrupted) as e:status.update(status='INTERRUPTED',error=str(e))
        except BaseException as e:
            status.update(status='FAILED',error=repr(e));append(root/'failures.jsonl',dict(error=repr(e),traceback=traceback.format_exc(),utc=utc()))
        finally:save(root/'STATUS.json',status);print('Appendix:',status['status'],flush=True)
        if status['status']=='FAILED':raise RuntimeError(status['error'])

def report():
    from .inference import uncertainty
    root=OUT/'phase2';dest=root/'report';dest.mkdir(parents=True,exist_ok=True);metrics=[];all_effects=[]
    from .reporting import seed_effects,interval_table
    for algorithm in ('PPO','TD3'):
        arrays={};rf=None;dates=None
        for j in [j for j in jobs(2) if j['algorithm']==algorithm]:
            d=root/'jobs'/j['job_id'];verify_complete(d);p=d/'evaluation/fee0.001_bandNone';verify_complete(p)
            from .readback import reproduce
            reproduce(p);metrics.append(dict(**j,**read(p/'METRICS.json')))
            w=pd.read_csv(p/'weekly.csv',parse_dates=['date']);w=w.loc[w.complete]
            if dates is None:dates=pd.DatetimeIndex(w.date);rf=w.RF.to_numpy()
            if not dates.equals(pd.DatetimeIndex(w.date)):raise ValueError('Appendix week alignment differs')
            np.testing.assert_allclose(rf,w.RF,atol=1e-14,rtol=0);arrays.setdefault(j['arm'],[]).append(w.net_return.to_numpy())
        arrays={k:np.stack(v) for k,v in arrays.items()};uncertainty(arrays,rf,root/'derived/inference'/algorithm)
        levels={a:np.array([read(root/'jobs'/f'{algorithm}__s{s}__{a}'/'evaluation/fee0.001_bandNone/METRICS.json')['weekly_excess_sharpe'] for s in APPENDIX_SEEDS]) for a in ARMS}
        for a,b in [('Bz','B'),('BX','B'),('Bz','BX'),('BXz','BX')]:
            all_effects += [dict(algorithm=algorithm,seed=s,contrast=a+'-'+b,effect=v) for s,v in zip(APPENDIX_SEEDS,levels[a]-levels[b])]
    csv_save(dest/'ALL_40_APPENDIX_PATHS.csv',pd.DataFrame(metrics));csv_save(dest/'PAIRED_SEED_EFFECTS.csv',pd.DataFrame(all_effects))
    csv_save(dest/'ALL_INTERVALS.csv',interval_table(root/'derived/inference'))
    atomic_bytes(dest/'APPENDIX_RESULTS.md',b'# Mandatory appendix complete\n\n40 jobs/paths. Both uncertainty modes and all seed contrasts retained. Phase1 reports unchanged.\n')
    complete_path(dest,dict(scientific_root=sha(OUT/'PHASE1_RELEASE.json'),release=sha(OUT/'PHASE2_RELEASE.json')),[p.name for p in dest.iterdir() if p.is_file() and p.name!='COMPLETE.json'])
