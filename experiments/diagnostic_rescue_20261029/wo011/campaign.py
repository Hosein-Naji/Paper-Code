"""Single-deadline user launcher; completion, hybrid screen, one 5-seed extension."""
import os
import subprocess
import sys
import time
import traceback
import torch
import numpy as np
import pandas as pd
from .common import *
from .resources import Resources,pressure,backend_for

def status(verify_states=False):
    import psutil
    alive=[];rows=[]
    for file in (RUN/'processes').glob('*.json') if (RUN/'processes').exists() else []:
        r=read(file)
        try:
            if psutil.pid_exists(r['pid']) and abs(psutil.Process(r['pid']).create_time()-r['created'])<.1:alive.append(r)
        except psutil.Error:pass
    lock=RUN/'QUEUE.lock'
    if lock.exists():
        r=read(lock)
        try:
            if r['pid']!=os.getpid() and abs(psutil.Process(r['pid']).create_time()-r['created'])<.1:alive.append(dict(**r,job='queue parent'))
        except psutil.Error:pass
    for file in (RUN/'jobs').glob('*/JOB_STATUS.json') if (RUN/'jobs').exists() else []:rows.append(dict(job=file.parent.name,**read(file)))
    if verify_states:
        if alive:raise RuntimeError('WO011 writers remain active; do not shut down')
        from experiments.diagnostic_rescue_20261029.storage import load_pointer
        for file in (RUN/'jobs').glob('*/LATEST.json'):load_pointer(file.parent,file.name,read(file.parent/'IDENTITY.json'))
        for file in (RUN/'jobs').glob('*/TRAINING_COMPLETE.json'):
            for n,h in read(file)['files'].items():
                if sha(file.parent/n)!=h:raise ValueError('Completed actor hash mismatch')
    return dict(status=read(RUN/'STATUS.json') if (RUN/'STATUS.json').exists() else 'NOT_LAUNCHED',live_workers=alive,jobs=rows,stop_check_passed=verify_states and not alive)

def phase_b1():
    first=[job('D3',23,'BXz'),job('D1',47,'B')]
    fresh=[job(d,47,a) for d in ('D1','D3') for a in ARMS[:4] if not (d=='D1' and a=='B')]
    return first+fresh

def pool(jobs,deadline,policies=POLICIES):
    import psutil
    from .training import evaluate_job
    slots=['cpu','cpu','cuda:0'];pending=[];active=[];evaluated=set();root=RUN/'dispatch';root.mkdir(exist_ok=True);(RUN/'processes').mkdir(exist_ok=True)
    for j in jobs:
        save(root/(j['job_id']+'.json'),j);dest=source(j)
        if (dest/'FAILED.json').exists():raise RuntimeError('Preserved failure blocks automatic retry: '+j['job_id'])
        if not (dest/'TRAINING_COMPLETE.json').exists():pending.append(j)
    resources=Resources(RUN/'pool_telemetry.jsonl');last_progress=0.
    try:
        while pending or active:
            check(deadline);reading=resources.sample();free=list(slots)
            for a in active:free.remove(a['device'])
            # The last reading remains authoritative between new samples.
            if not pressure(reading):
                for device in free:
                    j=next((j for j in pending if backend_for(j['design'],j['seed'])==device),None)
                    if j is None:continue
                    pending.remove(j);dest=folder(j);dest.mkdir(parents=True,exist_ok=True);log=(dest/'terminal.log').open('a',encoding='utf8')
                    proc=subprocess.Popen([sys.executable,'-B','-m','experiments.diagnostic_rescue_20261029.wo011','worker','--job',j['job_id'],'--device',device,'--deadline',str(deadline)],
                        stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_NO_WINDOW)
                    save(RUN/'processes'/(j['job_id']+'.json'),dict(job=j['job_id'],pid=proc.pid,created=psutil.Process(proc.pid).create_time()))
                    active.append(dict(proc=proc,job=j,device=device,log=log));print('WO011 dispatched',j['job_id'],device,flush=True)
            for a in active[:]:
                if a['proc'].poll() is None:continue
                a['log'].close();active.remove(a)
                if a['proc'].returncode:raise RuntimeError('Worker failed; see '+a['job']['job_id']+'/terminal.log')
                if not (folder(a['job'])/'TRAINING_COMPLETE.json').exists():
                    if time.time()>=deadline:check(deadline)
                    raise Stop('Worker paused; checkpoint retained')
                evaluate_job(a['job'],policies,deadline);evaluated.add(a['job']['job_id'])
            if time.time()-last_progress>=60:
                print(__import__('json').dumps(dict(utc=utc(),pending=len(pending),active=[dict(job=a['job']['job_id'],device=a['device']) for a in active],
                    training_seconds_remaining=max(0,deadline-time.time()),overall_seconds_remaining=max(0,read(RUN/'BUDGET.json')['deadline_epoch']-time.time()))),flush=True);last_progress=time.time()
            time.sleep(.25)
        for j in jobs:
            if j['job_id'] not in evaluated:evaluate_job(j,policies,deadline)
    finally:
        if active:
            save(RUN/'STOP_REQUEST.json',dict(utc=utc(),reason='Parent exiting; safe-save workers'))
            while any(a['proc'].poll() is None for a in active):time.sleep(.5)
            for a in active:a['log'].close()

def collect():
    rows=[]
    for design in DESIGNS:
        for seed in (11,23,47):
            for arm in ARMS[:4]:
                j=job(design,seed,arm)
                for points in POLICIES:
                    p=path(j,points)
                    if (p/'COMPLETE.json').exists():
                        complete(p);rows.append(dict(design=design,seed=seed,arm=arm,policy='_'.join(map(str,points)),path=p.relative_to(ROOT).as_posix(),**read(p/'METRICS.json')))
    frame=pd.DataFrame(rows);csv(RUN/'ALL_SCREEN_LEVELS.csv',frame);return frame

def tier_scores(frame,fallback):
    rows=[]
    for (design,policy),g in frame.groupby(['design','policy']):
        if len(g)!=12 or set(zip(g.seed,g.arm))!={(s,a) for s in (11,23,47) for a in ARMS[:4]}:continue
        v=g.pivot(index='seed',columns='arm',values='weekly_excess_sharpe').sort_index();m=v.mean();finite=bool(np.isfinite(v.to_numpy(float)).all())
        b=float((v.Bz-v.B).mean());x=float((v.BXz-v.BX).mean());pb=int((v.Bz>v.B).sum());px=int((v.BXz>v.BX).sum());tier=4;score=b+x+.5*(m.Bz+m.BXz)
        if finite and b>.05 and x>.05 and max(m.Bz,m.BXz)>=.5:tier=1
        elif finite and x>=.08 and px>=2 and m.BXz>=.55 and m.BXz>m.B:tier=2;score=x+m.BXz+.5*b
        elif finite and b>=.10 and pb>=2:tier=3;score=b+m.Bz+.5*x
        rows.append(dict(design=design,policy=policy,tier=tier,score=float(score),all_Sharpes_defined=finite,B=float(m.B),Bz=float(m.Bz),BX=float(m.BX),BXz=float(m.BXz),
            Bz_B=b,BXz_BX=x,positive_Bz_B=pb,positive_BXz_BX=px,success_tier=tier<=3))
    rows.sort(key=lambda r:(r['tier'],-r['score'],r['design'],r['policy']))
    allowed=[r for r in rows if r['all_Sharpes_defined'] and (r['tier']<=3 or fallback=='tier4_composite')]
    return rows,allowed[0] if allowed else None

def promote():
    frame=collect()
    if len(frame)!=288:raise RuntimeError(f'Incomplete fair screen: {len(frame)}/288 paths; no automatic promotion')
    rule=read(RUN/'DESIGN.json')['fallback'];rows,best=tier_scores(frame,rule)
    if len(rows)!=24:raise ValueError('Expected24 full candidate panels')
    csv(RUN/'ALL_24_TIER_RANKINGS.csv',pd.DataFrame(rows));obj=dict(selected=best,fallback=rule,candidates=rows,selection_history='2020–June2026 already inspected; outcome-directed exploratory selection')
    if (RUN/'PROMOTION.json').exists() and read(RUN/'PROMOTION.json')!=clean(obj):raise ValueError('Frozen promotion changed')
    save(RUN/'PROMOTION.json',obj);return best

def run(resume=False):
    verify();handler();torch.set_num_threads(1)
    from experiments.rl_calibration_20261026.common import QueueLock
    from .reporting import report,analyze
    with QueueLock(RUN/'QUEUE.lock'):
        status(True)
        if (RUN/'STOP_REQUEST.json').exists():(RUN/'STOP_REQUEST.json').unlink()
        budget=campaign_budget(RUN/'BUDGET.json',resume)
        end=budget['deadline_epoch'];training_end=budget['training_deadline_epoch'];state=dict(status='RUNNING',phase='B1',utc=utc())
        if (RUN/'STATUS.json').exists() and read(RUN/'STATUS.json').get('status')=='COMPLETE_EXPLORATORY':
            report();print('WO011 already complete; no additional dispatch',flush=True);return
        if time.time()>=end:
            state.update(status='GLOBAL_BUDGET_EXPIRED',phase='saved-path report only');save(RUN/'STATUS.json',state);report();return
        try:
            if not (RUN/'PROMOTION.json').exists():
                # B1 jobs have priority. Independent CPU hybrid jobs can fill
                # slots while the GPU finishes its remaining B1 seed group.
                state['phase']='B_completion_and_D4_CORE';save(RUN/'STATUS.json',state)
                pool(phase_b1()+[job('D4_CORE',s,a) for s in (11,23,47) for a in ARMS[:4]],training_end);selected=promote()
            else:selected=read(RUN/'PROMOTION.json')['selected']
            if selected is None:state.update(status='NO_TIER_QUALIFIER',phase='report')
            else:
                state.update(phase='C_genuine_extension_and_placebos',selected=selected);save(RUN/'STATUS.json',state)
                policy=(tuple(map(int,selected['policy'].split('_'))),);design=selected['design']
                # Genuine jobs come first in each backend's queue. Compatible
                # free slots may work on placebos while genuine jobs on the
                # other backend finish, without changing paired assignments.
                extension=[job(design,s,a) for s in (59,71) for a in ARMS[:4]]+[job(design,s,a) for s in FIVE for a in ('Bp','BXp')]
                pool(extension,training_end,policy)
                state.update(status='TRAINING_AND_SELECTED_PATHS_COMPLETE',phase='report')
        except BudgetStop as ex:state.update(status='TRAINING_TIME_REACHED',message=str(ex),phase=state['phase'])
        except Stop as ex:state.update(status='PAUSED',message=str(ex))
        except BaseException as ex:
            state.update(status='FAILED',message=repr(ex));note(RUN/'failures.jsonl',dict(utc=utc(),error=repr(ex),traceback=traceback.format_exc()))
        finally:
            state['utc']=utc();save(RUN/'STATUS.json',state);collect()
            if state['status'] not in ('PAUSED','FAILED'):
                if (RUN/'STOP_REQUEST.json').exists():(RUN/'STOP_REQUEST.json').unlink()
                try:
                    analyze(end)
                    from .reporting import FINAL
                    if (FINAL/'ANALYSIS_STATUS.json').exists() and read(FINAL/'ANALYSIS_STATUS.json')['status']=='COMPLETE':
                        state.update(status='COMPLETE_EXPLORATORY',phase='report_complete',utc=utc());save(RUN/'STATUS.json',state)
                except (Stop,BudgetStop) as ex:note(RUN/'analysis_incomplete.jsonl',dict(utc=utc(),error=str(ex)))
                except Exception as ex:note(RUN/'report_failures.jsonl',dict(utc=utc(),error=repr(ex),traceback=traceback.format_exc()))
            report();print('WO011',state['status'],flush=True)
        if state['status']=='FAILED':raise RuntimeError(state['message'])

def dry_run():
    r=verify();assert read(RUN/'qualification/PREFLIGHT.json')['passed'];assert read(RUN/'benchmark/RESULT.json')['passed']
    assert read(RUN/'qualification/CONTROL_PREFLIGHT.json')['passed']
    assert len(phase_b1())==9
    return dict(dry_run=True,substantive_jobs_launched=0,learner_constructed=False,remaining_inherited_cycles=232931,hybrid_jobs=12,hybrid_cycles=360000,
        maximum_selected_extension_jobs=18,global_wall_seconds=12600,reporting_reserve_seconds=900,local_stage_cutoff=False,
        worker_slots=['cuda:0','cpu','cpu'],partial_models_remain_on_CPU=True,design=read(RUN/'DESIGN.json'),release=sha(RUN/'RELEASE.json'))
