import os
import subprocess
import sys
import time
import traceback
import psutil
from . import common
from .common import *

def live(path):
    if not path.exists():return False
    p=read(path)
    try:return p['pid']!=os.getpid() and abs(psutil.Process(p['pid']).create_time()-p['created'])<.1
    except psutil.Error:return False

def status():
    from experiments.final_study_20261028.registry import jobs as original_jobs
    workers=[]
    for p in (OUT/'processes').glob('*.json'):
        if live(p):workers.append(read(p))
    appendix=[]
    for j in original_jobs(2):
        p=OLD/'phase2/jobs'/j['job_id'];r=read(p/'JOB_STATUS.json') if (p/'JOB_STATUS.json').exists() else dict(status='NOT_STARTED')
        appendix.append(dict(**j,**r))
    target=[]
    for j in jobs():
        p=folder(j);r=read(p/'JOB_STATUS.json') if (p/'JOB_STATUS.json').exists() else dict(status='NOT_STARTED',cycles=0,transitions=0)
        target.append(dict(**j,backend=backend(j['seed']) if (OUT/'DESIGN.json').exists() else None,**r))
    return dict(queue=read(OUT/'STATUS.json') if (OUT/'STATUS.json').exists() else 'PREPARED_NOT_LAUNCHED',
                live_queue=live(OUT/'QUEUE.lock'),live_workers=workers,original_queue_live=live(OLD/'sequence/QUEUE.lock'),
                appendix_jobs=appendix,appendix_complete=sum((OLD/'phase2/jobs'/j['job_id']/'COMPLETE.json').exists() for j in original_jobs(2)),
                appendix_paths=sum((OLD/'phase2/jobs'/j['job_id']/'evaluation/fee0.001_bandNone/COMPLETE.json').exists() for j in original_jobs(2)),
                appendix_handoff_complete=(OUT/'appendix_handoff/COMPLETE.json').exists(),targeted_jobs=target,
                targeted_complete=sum((folder(j)/'COMPLETE.json').exists() for j in jobs()),
                targeted_budget=read(OUT/'BUDGET.json') if (OUT/'BUDGET.json').exists() else 'NOT_STARTED')

def verify_stop():
    s=status()
    if s['live_queue'] or s['live_workers'] or s['original_queue_live']:
        raise RuntimeError('Writers are still active; wait for the terminal prompt')
    pointers=0
    for root in (OUT/'jobs',OLD/'phase2'):
        for pattern,subdir in [('LATEST.json','states'),('PROGRESS.json','progress_states')]:
            for p in root.rglob(pattern):
                row=read(p);f=(p.parent/row['path']).resolve()
                if not f.is_relative_to((p.parent/subdir).resolve()) or sha(f)!=row['sha256']:
                    raise ValueError('Recovery pointer/hash failed: '+str(p))
                pointers+=1
    return dict(clean_stop=True,live_queue=False,pointers_verified=pointers,
                shutdown='Normal shutdown after this command succeeds and the run terminal returns. Hard power loss is not guaranteed lossless.')

def stage_b_allowed(canonical_complete,handoff_complete,jobs_complete,paths_complete):
    if not (canonical_complete and handoff_complete and jobs_complete==40 and paths_complete==40):
        raise RuntimeError('Stage B is blocked until all40 appendix jobs/paths and standalone handoff verify')

def dry_run():
    verify()
    from experiments.final_study_20261028.appendix import selections
    r=selections()
    p=r['selections']['PPO'];t=r['selections']['TD3']
    assert p['development_selection']['lr']==.0003 and p['schedule']['points']==[17408]
    assert t['development_selection']['lr']==.0001 and t['schedule']['points']==[33000,41000,50000]
    return dict(passed=True,substantive_jobs_launched=0,learner_constructed=False,
                appendix_jobs=40,appendix_paths=40,PPO=p,TD3=t,targeted_jobs=10,
                targeted_cycles=500000,targeted_interactions=550000,targeted_optimizer_steps=1500000,
                targeted_policy=list(POINTS),backend_map=read(OUT/'DESIGN.json')['backend_map'],
                stage_B_budget='10800seconds less persisted preparation charge;1200secondreport reserve;downtime counts',
                ordering='appendix -> canonical report -> independently verified published handoff -> newSAC')

def pool(deadline):
    from .resources import Resources,pressure
    pending=[s for s in SEEDS if not all((folder(j)/'COMPLETE.json').exists() for j in jobs() if j['seed']==s)]
    active=[];slots=read(OUT/'DESIGN.json')['slots'];res=Resources(OUT/'pool_telemetry.jsonl');last=0.
    (OUT/'processes').mkdir(exist_ok=True)
    try:
        while pending or active:
            check(deadline);free=list(slots)
            for a in active:free.remove(a['device'])
            if not pressure(res.sample()):
                for device in free:
                    seed=next((s for s in pending if backend(s)==device),None)
                    if seed is None:continue
                    pending.remove(seed);log=(OUT/f'pair_s{seed}.log').open('a',encoding='utf8')
                    proc=subprocess.Popen([sys.executable,'-B','-m','experiments.targeted_bx_retrain_20261030','worker',
                        '--seed',str(seed),'--device',device,'--deadline',str(deadline)],stdout=log,stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_NO_WINDOW)
                    save(OUT/'processes'/f'seed{seed}.json',dict(pid=proc.pid,created=psutil.Process(proc.pid).create_time(),seed=seed,device=device))
                    active.append(dict(proc=proc,seed=seed,device=device,log=log));print('WO012 pair dispatched:',seed,device,flush=True)
            for a in active[:]:
                if a['proc'].poll() is None:continue
                a['log'].close();active.remove(a)
                if a['proc'].returncode:raise RuntimeError(f"Pair worker failed; retain pair_s{a['seed']}.log")
                if not all((folder(j)/'COMPLETE.json').exists() for j in jobs() if j['seed']==a['seed']):
                    check(deadline);raise Stop('Pair paused; exact compatible state retained')
            if time.time()-last>=60:
                print(__import__('json').dumps(dict(stage='B',remaining_pairs=len(pending),active=[dict(seed=a['seed'],device=a['device']) for a in active],
                    seconds_to_training_boundary=max(0,deadline-time.time()))),flush=True);last=time.time()
            time.sleep(.25)
    finally:
        if active:
            save(OUT/'STOP_REQUEST.json',dict(utc=utc(),reason='Parent exiting; workers must checkpoint'))
            waited=time.time()
            while any(a['proc'].poll() is None for a in active):
                if time.time()-waited>=30:print('Waiting for remaining workers to finish safe saves; keep terminal open.',flush=True);waited=time.time()
                time.sleep(.5)
            for a in active:a['log'].close()

def partial_note(message):
    s=status();save(OUT/'LIVE_STATUS_SNAPSHOT.json',s)
    text='# WO-012 execution status\n\n'+message+'\n\n'+\
        f"Appendix jobs/paths: {s['appendix_complete']}/40 and {s['appendix_paths']}/40. Appendix handoff complete: {s['appendix_handoff_complete']}. Targeted jobs complete: {s['targeted_complete']}/10.\n\n"+\
        'Committed counters and partial states are preserved. No new outcome is inferred from unfinished pairs. Use the same module with resume. The Stage B clock includes downtime and never resets; expiry may prevent further optimization.\n'
    atomic_bytes(OUT/'WO-012_EXECUTION_STATUS.md',text.encode('utf8'))
    try:
        import shutil
        shutil.copy2(OUT/'WO-012_EXECUTION_STATUS.md',Path('C:/Users/User/Desktop/WO-012_EXECUTION_STATUS.md'))
    except OSError as ex:append(OUT/'delivery_failures.jsonl',dict(utc=utc(),error=repr(ex)))

def report_only():
    handler();verify()
    from .reporting import appendix_handoff,targeted_handoff,verify_appendix_barrier
    with QueueLock(OUT/'QUEUE.lock'):
        if live(OLD/'sequence/QUEUE.lock'):raise RuntimeError('Original queue remains active')
        if (OUT/'STOP_REQUEST.json').exists():(OUT/'STOP_REQUEST.json').unlink()
        if (OLD/'phase2/STATUS.json').exists() and read(OLD/'phase2/STATUS.json')['status']=='FULL_STUDY_COMPLETE':appendix_handoff()
        if (OUT/'BUDGET.json').exists():
            common.DEADLINE=read(OUT/'BUDGET.json')['deadline_epoch']
            try:targeted_handoff()
            except BudgetStop:partial_note('Stage B budget expired; existing handoffs remain available. No new training or clock extension.')

def run(resume=False):
    verify();handler()
    from .reporting import appendix_handoff,verify_appendix_barrier,targeted_handoff
    with QueueLock(OUT/'QUEUE.lock'):
        if live(OLD/'sequence/QUEUE.lock') or live(ROOT/'outputs/diagnostic_rescue_20261029/wo011_20261030/QUEUE.lock'):
            raise RuntimeError('Another scientific queue is active; no competing dispatch')
        verify_stop()
        if (OUT/'STOP_REQUEST.json').exists():(OUT/'STOP_REQUEST.json').unlink()
        if (OUT/'STATUS.json').exists() and read(OUT/'STATUS.json')['status']=='COMPLETE_EXPLORATORY':
            verify_appendix_barrier()
            print('WO012 already complete; saved handoffs retained; no dispatch.',flush=True)
            return
        state=dict(status='RUNNING',stage='A',utc=utc());save(OUT/'STATUS.json',state)
        try:
            if not (OUT/'appendix_handoff/COMPLETE.json').exists():
                print('STAGE A: original qualified PPO/TD3 appendix; no Stage B clock yet.',flush=True)
                from experiments.final_study_20261028.appendix import run as original_appendix
                original_appendix(chunk_pause=.05)
                from experiments.final_study_20261028 import common as original
                previous_stop=original.STOP
                handler()
                if previous_stop or read(OLD/'phase2/STATUS.json')['status']=='INTERRUPTED':raise Stop('Original appendix paused; Stage B remains blocked')
                if read(OLD/'phase2/STATUS.json')['status']!='FULL_STUDY_COMPLETE':raise RuntimeError('Original appendix did not complete; Stage B remains blocked')
            appendix_handoff();verify_appendix_barrier()
            s=status();stage_b_allowed(read(OLD/'phase2/STATUS.json')['status']=='FULL_STUDY_COMPLETE',s['appendix_handoff_complete'],s['appendix_complete'],s['appendix_paths'])
            check();state.update(stage='B',status='RUNNING',utc=utc());save(OUT/'STATUS.json',state)
            charged=read(OUT/'PREPARATION_ACCOUNTING.json')['charged_seconds']
            budget=stage_budget(OUT/'BUDGET.json',charged)
            if read(OUT/'DESIGN.json')['qualification_sha256']!=sha(OUT/'qualification/RESULT.json'):raise ValueError('Qualification identity changed')
            common.DEADLINE=budget['training_deadline_epoch']
            try:
                # Keep the original scientific dispatcher out while the new
                # SAC pool is active; it never edits a sealed historical file.
                with QueueLock(OLD/'sequence/QUEUE.lock'):pool(budget['training_deadline_epoch'])
                state.update(status='TRAINING_AND_PATHS_COMPLETE',stage='B reporting')
            except BudgetStop as ex:state.update(status='BUDGET_TRAINING_BOUNDARY',message=str(ex),stage='B reporting')
            if (OUT/'STOP_REQUEST.json').exists() and not common.STOP:(OUT/'STOP_REQUEST.json').unlink()
            common.DEADLINE=budget['deadline_epoch']
            result=targeted_handoff()
            if result and result['status']=='COMPLETE_EXPLORATORY':state.update(status='COMPLETE_EXPLORATORY',stage='all required handoffs complete')
        except BudgetStop as ex:state.update(status='BUDGET_LIMITED',message=str(ex))
        except Stop as ex:state.update(status='PAUSED',message=str(ex))
        except BaseException as ex:
            state.update(status='FAILED',message=repr(ex));append(OUT/'failures.jsonl',dict(utc=utc(),error=repr(ex),traceback=traceback.format_exc()))
        finally:
            state['utc']=utc();save(OUT/'STATUS.json',state);partial_note(state.get('message',state['status']))
            from .reporting import writing_note
            writing_note()
            print('WO012:',state['status'],'Stage:',state['stage'],flush=True)
        if state['status']=='FAILED':raise RuntimeError(state['message'])
