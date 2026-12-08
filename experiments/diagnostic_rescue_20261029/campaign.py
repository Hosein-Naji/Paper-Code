"""User-launched gated exploratory queue with an absolute persistent deadline."""
import os
import subprocess
import sys
import time
import traceback
import torch
import pandas as pd
import numpy as np
from .common import *

def make_job(design,seed,arm):return dict(design=design,seed=seed,arm=arm,job_id=f'{design}__s{seed}__{arm}')

def status(verify=False):
    import psutil
    r=read(OUT/'CAMPAIGN_STATUS.json') if (OUT/'CAMPAIGN_STATUS.json').exists() else dict(status='NOT_LAUNCHED')
    alive=[];jobs=[]
    lock=OUT/'QUEUE.lock'
    if lock.exists():
        x=read(lock)
        if x['pid']!=os.getpid() and psutil.pid_exists(x['pid']):
            try:
                if abs(psutil.Process(x['pid']).create_time()-x['created'])<.1:alive.append(dict(**x,role='queue parent'))
            except psutil.Error:pass
    for p in (OUT/'jobs').glob('*/JOB_STATUS.json') if (OUT/'jobs').exists() else []:
        x=read(p);x['job']=p.parent.name;jobs.append(x)
    for f in (OUT/'processes').glob('*.json') if (OUT/'processes').exists() else []:
        x=read(f)
        if psutil.pid_exists(x['pid']):
            try:
                if abs(psutil.Process(x['pid']).create_time()-x['created'])<.1:alive.append(x)
            except psutil.Error:pass
    if verify:
        if alive:raise RuntimeError('Workers are still running; do not shut down yet')
        from .storage import load_pointer
        for p in (OUT/'jobs').glob('*/LATEST.json'):
            identity=read(p.parent/'IDENTITY.json');load_pointer(p.parent,p.name,identity)
        for p in (OUT/'jobs').glob('*/TRAINING_COMPLETE.json'):
            for n,h in read(p)['files'].items():
                if sha(p.parent/n)!=h:raise ValueError('Actor integrity failed')
    return dict(**r,live_workers=alive,jobs=jobs,stop_check_passed=verify and not alive)

def queue(jobs,devices,deadline,policies=POLICIES):
    import psutil
    from .training import evaluate_job,resource_sample,pressure
    dispatch=OUT/'dispatch';dispatch.mkdir(exist_ok=True);(OUT/'processes').mkdir(exist_ok=True)
    assignment_path=OUT/'DEVICE_ASSIGNMENTS.json';assignment=read(assignment_path) if assignment_path.exists() else {}
    pending=[]
    for i,j in enumerate(jobs):
        if j['job_id'] not in assignment:
            # Every arm for a given candidate/seed uses the same backend.
            # Device allocation is frozen before observing its results.
            group=SEEDS.index(j['seed'])+('D1','D2','D3','D4').index(j['design'])
            assignment[j['job_id']]=devices[group%len(devices)]
        save(dispatch/(j['job_id']+'.json'),j)
        dest=OUT/'jobs'/j['job_id']
        if (dest/'FAILED.json').exists():raise RuntimeError('Preserved failed job blocks automatic retry: '+j['job_id'])
        if not (dest/'TRAINING_COMPLETE.json').exists():pending.append(j)
    save(assignment_path,assignment);active=[];evaluated=set();lastsample=0.;lastprogress=0.
    def stop_children(reason):save(OUT/'STOP_REQUEST.json',dict(reason=reason,utc=utc()))
    try:
        while pending or active:
            check(deadline)
            if time.time()-lastprogress>=60:
                current=[]
                for item in active:
                    path=OUT/'jobs'/item['job']['job_id']/'JOB_STATUS.json'
                    current.append(dict(job=item['job']['job_id'],device=item['device'],saved=read(path) if path.exists() else 'initializing'))
                print(json.dumps(dict(utc=utc(),pending_training_jobs=len(pending),active=current,remaining_stage_seconds=max(0,deadline-time.time()))),flush=True)
                lastprogress=time.time()
            # A single slot per GPU and distinct one-thread CPU processes.
            used=[x['device'] for x in active];free=list(devices)
            for d in used:free.remove(d)
            r=resource_sample() if time.time()-lastsample>=10 else None
            if r is not None:note(OUT/'pool_telemetry.jsonl',r);lastsample=time.time()
            if r is None or not pressure(r):
                for device in free:
                    eligible=next((j for j in pending if assignment[j['job_id']]==device),None)
                    if eligible is None:continue
                    pending.remove(eligible);dest=OUT/'jobs'/eligible['job_id'];dest.mkdir(parents=True,exist_ok=True)
                    log=(dest/'terminal.log').open('a',encoding='utf8')
                    args=[sys.executable,'-B','-m','experiments.diagnostic_rescue_20261029','worker','--job',eligible['job_id'],'--device',device,'--deadline',str(deadline)]
                    proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_NO_WINDOW)
                    created=psutil.Process(proc.pid).create_time()
                    save(OUT/'processes'/(eligible['job_id']+'.json'),dict(pid=proc.pid,created=created,job=eligible['job_id']))
                    active.append(dict(proc=proc,job=eligible,device=device,log=log))
                    print('Dispatched',eligible['job_id'],device,flush=True)
            for item in active[:]:
                proc=item['proc']
                if proc.poll() is None:continue
                item['log'].close();active.remove(item)
                if proc.returncode:raise RuntimeError('Worker failed; see terminal.log: '+item['job']['job_id'])
                if not (OUT/'jobs'/item['job']['job_id']/'TRAINING_COMPLETE.json').exists():raise Stop('Worker paused before training completion')
                # Inference uses a distinct parent CPU thread; it never trains.
                evaluate_job(item['job'],policies,deadline=deadline);evaluated.add(item['job']['job_id'])
            time.sleep(.25)
        for j in jobs:
            if j['job_id'] not in evaluated:evaluate_job(j,policies,deadline=deadline)
    except BaseException as e:
        stop_children(str(e));raise
    finally:
        if active:
            stop_children('Queue exiting; safe-save all workers')
            # Wait for durable recovery states rather than terminate learners.
            while any(x['proc'].poll() is None for x in active):
                time.sleep(.5)
            for x in active:x['log'].close()

def collect_screen(designs):
    from .stage1 import summarize_levels
    rows=[]
    for d in designs:
        for seed in (11,23,47):
            for arm in ARMS[:4]:
                j=make_job(d,seed,arm);root=OUT/'jobs'/j['job_id']/'evaluation'
                for policy in POLICIES:
                    name='_'.join(map(str,policy));path=root/name/'METRICS.json'
                    if (root/name/'COMPLETE.json').exists():rows.append(dict(stage='Stage2',recipe=d,design=d,seed=seed,arm=arm,policy=name,**read(path)))
    frame=pd.DataFrame(rows);csv(OUT/'STAGE2_ALL_CANDIDATE_LEVELS.csv',frame)
    if len(frame):summarize_levels(frame,'STAGE2')
    return frame

def rank(designs):
    frame=collect_screen(designs);allframes=[]
    if len(frame):allframes.append(frame.assign(origin='stage2',configuration=frame.design))
    if (OUT/'STAGE1A_LEVELS.csv').exists():
        a=pd.read_csv(OUT/'STAGE1A_LEVELS.csv');a=a.loc[a.seed.isin((11,23,47)) & a.arm.isin(ARMS[:4])]
        allframes.append(a.assign(origin='stage1',configuration='legacy'))
    rows=[]
    if allframes:
        for (origin,configuration,policy),g in pd.concat(allframes).groupby(['origin','configuration','policy']):
            expected={(s,a) for s in (11,23,47) for a in ARMS[:4]}
            if len(g)!=12 or set(zip(g.seed,g.arm))!=expected:continue
            v=g.pivot(index='seed',columns='arm',values='weekly_excess_sharpe').sort_index();means=v.mean()
            dz=v.Bz-v.B;dx=v.BXz-v.BX
            finite=bool(np.isfinite(v[list(ARMS[:4])].to_numpy(float)).all())
            eligible=bool(finite and dz.mean()>.10 and (dz>0).sum()>=3 and dx.mean()>0 and means.Bz>.55)
            rows.append(dict(origin=origin,configuration=configuration,policy=policy,paired_seeds=3,
                B=float(means.B),Bz=float(means.Bz),BX=float(means.BX),BXz=float(means.BXz),Bz_minus_B=float(dz.mean()),BXz_minus_BX=float(dx.mean()),
                positive_Bz_B=int((dz>0).sum()),positive_BXz_BX=int((dx>0).sum()),eligible=eligible,all_12_Sharpes_defined=finite,
                score=float((means.Bz+means.BXz)/2+dz.mean()+dx.mean()),
                Bz_beats_equal_weight=bool(means.Bz>.577526),BXz_increment_gt_008=bool(dx.mean()>.08)))
    ranked=sorted(rows,key=lambda r:(not r['eligible'],-r['score'],r['configuration'],r['policy']))
    csv(OUT/'ALL_RESCUE_RANKINGS.csv',pd.DataFrame(ranked))
    eligible=[r for r in ranked if r['eligible']]
    selected=eligible[0] if eligible else None
    result=dict(selected=selected,candidates=ranked,selection_period='2020-01-02..2026-06-30 already inspected test; exploratory',
        promotion_rule='Bz-B > .10; all 3 initial pairs positive (>=70%); BXz-BX >0; mean Bz Sharpe>.55; stated composite score; deterministic lexical tie',
        no_winner_policy='Stop without relaxing thresholds or training undeclared alternatives')
    if (OUT/'PROMOTION.json').exists() and read(OUT/'PROMOTION.json')!=clean(result):raise ValueError('Frozen promotion would change')
    save(OUT/'PROMOTION.json',result);return selected

def run(resume=False):
    handler();torch.set_num_threads(1);verify_release()
    from .reporting import report
    # Exclusive parent lock protects independent per-job writers.
    from experiments.rl_calibration_20261026.common import QueueLock
    with QueueLock(OUT/'QUEUE.lock'):
        status(verify=True)
        stop=OUT/'STOP_REQUEST.json'
        if stop.exists():stop.unlink() # only isolated transient control token
        budget_path=OUT/'CAMPAIGN_BUDGET.json'
        if budget_path.exists():
            if not resume:raise RuntimeError('Existing budget requires resume; deadline is never reset')
            budget=read(budget_path)
        else:
            if read(OUT/'STAGE1_STATUS.json')['status']!='COMPLETE':raise RuntimeError('Stage1 incomplete; do not train through an incomplete forensic gate')
            charge=sum(r['seconds'] for r in read(OUT/'STAGE1_TIME.json')['sessions'])
            charge+=read(OUT/'qualification/PREFLIGHT.json')['seconds']+read(OUT/'benchmark/BENCHMARK.json')['seconds']
            charge+=read(OUT/'qualification/REPORTER_PREFLIGHT.json')['seconds']+60.
            budget=dict(created_utc=utc(),prior_measured_seconds=charge,wall_cap_seconds=23400,
                absolute_deadline_epoch=time.time()+max(0,23400-charge),downtime_counts=True)
            save(budget_path,budget)
        deadline=budget['absolute_deadline_epoch']
        previous=read(OUT/'CAMPAIGN_STATUS.json') if (OUT/'CAMPAIGN_STATUS.json').exists() else {}
        if previous.get('status') in ('COMPLETE_EXPLORATORY','NO_ELIGIBLE_RESCUE'):
            report();print('Already finished:',previous['status'],flush=True);return
        if time.time()>=deadline:
            save(OUT/'CAMPAIGN_STATUS.json',dict(**{k:v for k,v in previous.items() if k not in ('status','message','utc')},
                status='BUDGET_EXPIRED',message='Absolute6.5hour budget expired; no training/evaluation dispatched and deadline not reset.',utc=utc()))
            report();print('WO010 BUDGET_EXPIRED: saved work retained; no deadline reset.',flush=True);return
        bench=read(OUT/'benchmark/BENCHMARK.json');devices=bench['devices']
        if not devices:raise RuntimeError('No thermally/memory-safe pool passed benchmark')
        smooth=read(OUT/'SMOOTH_REPRESENTATION_CHECK.json')['D2_D4_training_eligible']
        designs=['D1','D3']+(['D2','D4'] if smooth else [])
        state=dict(status='RUNNING',stage='stage2',utc=utc(),deadline=deadline,designs=designs)
        try:
            save(OUT/'CAMPAIGN_STATUS.json',state)
            # The ~2h Stage2 allocation is enforced. A partial grid remains
            # evidence, never ranked as if all designs had equal opportunity.
            if not (OUT/'PROMOTION.json').exists():
                screen=budget.get('stage2_deadline_epoch')
                if screen is None:
                    screen=min(deadline,time.time()+7200);budget['stage2_deadline_epoch']=screen;save(budget_path,budget)
                jobs=[make_job(d,s,a) for s in (11,23,47) for a in ARMS[:4] for d in designs]
                queue(jobs,devices,screen);check(deadline);selected=rank(designs)
            else:selected=read(OUT/'PROMOTION.json')['selected']
            if selected is None:state.update(status='NO_ELIGIBLE_RESCUE',stage='complete search; no promotion')
            elif selected['origin']=='stage1':
                # All ten archived-seed/six-arm policies already exist in
                # Stage1A. Reusing them adds no independent validation.
                save(OUT/'FINAL_POLICY.json',dict(selection=selected,seeds=list(SEEDS),origin='stage1',new_training_jobs=0))
                state.update(status='FINAL_PATHS_READY',stage='exploratory archived-policy extension')
            else:
                d=selected['configuration'];state.update(stage='stage3',winner=selected);save(OUT/'CAMPAIGN_STATUS.json',state)
                # Reserve ten minutes for saved-path inference/costs/figures.
                # Choose 5 or10 seeds before their outcomes using measured
                # conservative throughput, never the sign of early results.
                estimated_rate=.65*bench['measured_pool_cycles_per_second']
                available=max(0,deadline-time.time()-600)
                target=10 if (60-12)*30000/estimated_rate<=available else 5
                if 'target_seeds' in budget:target=budget['target_seeds']
                else:budget['target_seeds']=target;save(budget_path,budget)
                intended=list(SEEDS[:target])
                save(OUT/'FINAL_POLICY.json',dict(selection=selected,seeds=intended,origin='stage2',full_six_arm_training_jobs=6*target,
                    seed_count_rule='timing-only conservative projection before extension outcomes'))
                jobs=[make_job(d,s,a) for s in intended for a in ARMS]
                chosen=(tuple(map(int,selected['policy'].split('_'))),)
                try:queue(jobs,devices,deadline-600,chosen)
                except BudgetStop:
                    if (OUT/'STOP_REQUEST.json').exists():(OUT/'STOP_REQUEST.json').unlink()
                state.update(status='FINAL_PATHS_READY',stage='seed extension complete')
            save(OUT/'CAMPAIGN_STATUS.json',state)
            if state['status']=='FINAL_PATHS_READY':
                from .reporting import final_analysis
                final_analysis(deadline)
                complete=OUT/'final_tables_and_figures/FINAL_ANALYSIS_COMPLETE.json'
                if complete.exists() and read(complete)['all_fee_cases_complete']:
                    state.update(status='COMPLETE_EXPLORATORY',stage='saved common panel, inference and tables complete')
                else:state.update(status='INCOMPLETE_EXTENSION',stage='fewer than five common six-arm seeds or incomplete analysis')
        except BudgetStop as e:
            collect_screen(designs);state.update(status='BUDGET_STOPPED',message=str(e))
            # Keep the common six-arm panel already complete when time ends.
            # Reporting unfinished panels never pretends that 5/10 finished.
            if (OUT/'FINAL_POLICY.json').exists():
                try:
                    from .reporting import final_analysis
                    final_analysis(time.time()+1,allow_new_paths=False)
                except Stop:pass
        except Stop as e:state.update(status='PAUSED',message=str(e))
        except BaseException as e:
            state.update(status='FAILED',message=repr(e));note(OUT/'failures.jsonl',dict(utc=utc(),error=repr(e),traceback=traceback.format_exc()))
        finally:
            state['utc']=utc();save(OUT/'CAMPAIGN_STATUS.json',state)
            try:report()
            except Exception as e:note(OUT/'report_failures.jsonl',dict(utc=utc(),error=repr(e),traceback=traceback.format_exc()))
            print('WO010',state['status'],flush=True)
        if state['status']=='FAILED':raise RuntimeError(state['message'])

def dry_run():
    release=verify_release()
    assert read(OUT/'STAGE1_STATUS.json')['status']=='COMPLETE'
    assert read(OUT/'qualification/PREFLIGHT.json')['passed']
    bench=read(OUT/'benchmark/BENCHMARK.json');assert bench['devices']
    designs=release['qualified_designs'];jobs=[make_job(d,s,a) for s in (11,23,47) for a in ARMS[:4] for d in designs]
    assert len(jobs)==len(designs)*12 and len({j['job_id'] for j in jobs})==len(jobs)
    result=dict(dry_run=True,substantive_training_jobs_launched=0,learner_constructed=False,eligible_designs=designs,stage2_jobs=len(jobs),
        cycles_per_job=30000,warmup_per_job=5000,actor_checkpoints=list(POINTS),evaluated_policies=POLICIES,
        pool=bench['selected_pool'],devices=bench['devices'],release_sha256=sha(OUT/'PREPARATION_RELEASE.json'),absolute_cap_seconds=23400,
        promotion='complete matched panel and fixed rescue thresholds; no winner if none qualifies',protected_original_write_paths=0)
    save(OUT/'DRY_RUN_DISPATCH.json',result);return result
