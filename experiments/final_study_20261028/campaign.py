"""Explicit user-run Phase1 chain; no path from it to appendix dispatch."""
import traceback
import torch
import numpy as np
import pandas as pd
from .common import *
from .registry import jobs,paths,policy_cases,references,path_folder
from .storage import verify_complete,complete_path
from .resources import Resources

def validate_training(dest,identity):
    meta=read(dest/'TRAINING_MANIFEST.json')
    if meta['identity']!=identity:raise ValueError('Training manifest identity changed')
    for name,digest in meta['files'].items():
        if sha(dest/name)!=digest:raise ValueError('Training artifact changed: '+name)

def run_main(panel,resources,*,resume):
    from .runner import run_job
    from .evaluation import evaluate
    root=OUT/'phase1';root.mkdir(exist_ok=True)
    release=sha(OUT/'PHASE1_RELEASE.json')
    for job in jobs(1):
        check_stop();dest=root/'jobs'/job['job_id']
        if (dest/'COMPLETE.json').exists():verify_complete(dest);continue
        print('Main SAC',job['job_id'],flush=True)
        save(OUT/'sequence/STATUS.json',dict(status='RUNNING',phase='SAC training/evaluation',current=job['job_id'],utc=utc()))
        c=Config(phase='main',checkpoint_counts=ARCHIVE_CHECKPOINTS)
        work=Work(root/'WORK.json',job['job_id']);p=panel.for_arm(job['arm'],job['seed'])
        try:
            run_job(p,job,c,dest,work,resume=resume,resources=resources,identity_extra=dict(release=release,source_panel=p.signature,model_sha256=HMM_HASH))
            check_stop();identity=read(dest/'IDENTITY.json');validate_training(dest,identity)
            states=[torch.load(dest/f'actor_{k:06d}.pt',map_location='cpu',weights_only=False)['actor'] for k in DEPLOYED_POLICY_MEMBERS]
            for case in policy_cases(job):
                check_stop();folder=dest/'evaluation'/case['case_id']
                evaluate(p,states,job['arm'],folder,dict(release=release,job=job,deployed_policy_members=DEPLOYED_POLICY_MEMBERS,
                    fee=case['fee'],band=case['band']),start='2020-01-01',end='2026-06-30',fee=case['fee'],band=case['band'],work=work,resources=resources)
            complete_path(dest,identity,['IDENTITY.json','TRAINING_COMPLETE.json','TRAINING_MANIFEST.json']+
                [f'actor_{k:06d}.pt' for k in ARCHIVE_CHECKPOINTS]+[f'evaluation/{c["case_id"]}/COMPLETE.json' for c in policy_cases(job)])
        finally:work.close('CLOSED')
    save(root/'TRAINING_STATUS.json',dict(status='TRAINING_COMPLETE',completed=60,appendix_pending=True,utc=utc()))
    check_stop()
    from .conventional import prepare_conventional,run_path
    prepared=prepare_conventional(panel)
    for item in references():
        check_stop();folder=path_folder(root,item)
        if (folder/'COMPLETE.json').exists():verify_complete(folder);continue
        work=Work(root/'WORK.json',item['path_id'])
        try:
            if item['kind']=='benchmark':run_path(panel,prepared,item['variant'],folder,mixture=item['mixture'],fee=item['fee'],resources=resources,work=work)
            else:published(panel,item,folder)
        finally:work.close('CLOSED')
    from .forecast import generate
    check_stop();generate(panel,root)

def published(panel,item,dest):
    from .calendar_metrics import weekly,sharpe
    dest.mkdir(parents=True,exist_ok=True);dates=panel.f.loc['2020-01-01':'2026-06-30'].index
    d=pd.DataFrame(dict(date=dates,net_return=panel.f.loc[dates,item['series']].to_numpy(),RF=panel.f.loc[dates,'risk_free_return'].to_numpy()))
    d['wealth']=(1+d.net_return).cumprod();w=weekly(d);q=w.loc[w.complete];wealth=d.wealth.to_numpy()
    years=((dates[-1]-dates[0]).days+1)/365.25;draw=wealth/np.maximum.accumulate(np.r_[1.,wealth])[1:]-1
    m=dict(weekly_excess_sharpe=sharpe(q.excess_return),weekly_excess_vol=float(q.excess_return.std(ddof=1)*np.sqrt(52)),
        net_total_return=float(wealth[-1]-1),CAGR=float(wealth[-1]**(1/years)-1),max_daily_drawdown=float(draw.min()),
        definition=item['series']+'; no invented replication fee',complete_weeks=len(q),all_daily_rows=len(d))
    d.to_parquet(dest/'daily_path.parquet',index=False);csv_save(dest/'weekly.csv',w);save(dest/'METRICS.json',m)
    save(dest/'DEFINITION.json',dict(item=item,panel=panel.signature));complete_path(dest,dict(item=item,panel=panel.signature),('daily_path.parquet','weekly.csv','METRICS.json','DEFINITION.json'))

def sequence(*,resume=False,diagnostics_only=False,chunk_pause=None):
    from .release import verify_inputs,bind_phase1
    verify_inputs();root=OUT/'sequence';root.mkdir(exist_ok=True)
    with QueueLock(root/'QUEUE.lock'):
        if not resume and (root/'STATUS.json').exists():raise RuntimeError('Existing sequence: use resume')
        install_handler();profile=read(root/'PROFILE.json') if (root/'PROFILE.json').exists() else dict(name='balanced',chunk_pause=.05)
        if chunk_pause is not None:
            if not 0<=chunk_pause<=5:raise ValueError('Chunk pause must be in [0,5]')
            profile['chunk_pause']=chunk_pause
        save(root/'PROFILE.json',profile);append(root/'profile_history.jsonl',dict(utc=utc(),**profile))
        resources=Resources(root,chunk_pause=profile['chunk_pause']);status=dict(status='RUNNING',phase='diagnostics',utc=utc())
        save(root/'STATUS.json',status)
        try:
            from .diagnostics import run
            run(resources);check_stop()
            if diagnostics_only:
                status.update(status='DIAGNOSTICS_COMPLETE',phase='main not dispatched');return
            bind_phase1();check_stop()
            from .final_data import FinalPanel
            panel=FinalPanel(deploy=True);check_stop()
            phase=OUT/'phase1';phase.mkdir(exist_ok=True)
            market=pd.DataFrame(dict(signal=panel.dates[panel.valid],p_high=panel.p_high[panel.valid],z=panel.z[panel.valid]))
            csv_save(phase/'MARKET_SIGNALS.csv',market)
            save(phase/'DEPLOYMENT_IDENTITY.json',dict(panel=panel.signature,fit=HMM_HASH,release=sha(OUT/'PHASE1_RELEASE.json')))
            run_main(panel,resources,resume=resume);check_stop()
            status.update(status='CORE_PATHS_COMPLETE',phase='saved-path report');save(root/'STATUS.json',status)
            from .reporting import report
            report();check_stop()
            if read(phase/'REPORT_STATUS.json')['status']!='CORE_COMPLETE_APPENDIX_PENDING':raise RuntimeError('Core evidence is incomplete; successful training alone is insufficient')
            status.update(status='CORE_COMPLETE_APPENDIX_PENDING',phase='stopped at Phase1 boundary')
        except Interrupted as e:status.update(status='INTERRUPTED',error=str(e))
        except BaseException as e:
            status.update(status='REPORT_FAILED' if status.get('status')=='CORE_PATHS_COMPLETE' else 'FAILED',error=repr(e));append(root/'failures.jsonl',dict(utc=utc(),error=repr(e),traceback=traceback.format_exc(),last_status=read(root/'STATUS.json')))
        finally:
            status['utc']=utc();save(root/'STATUS.json',status);print('WO009:',status['status'],flush=True)
        if status['status'] in ('FAILED','REPORT_FAILED'):raise RuntimeError(status['error'])
