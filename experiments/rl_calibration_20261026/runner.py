import copy
import pathlib
import shutil
import time
import traceback
import uuid
import numpy as np
import pandas as pd
import torch
import psutil

from . import common
from .common import *
from .agent import Agent, checkpoint, load_checkpoint, atomic_torch, tensor_hash
from .environment import Panel
from .evaluate import evaluate
from experiments.rl_development_20261024.verification import verify_daily_metrics

def verify_complete(folder):
    folder=pathlib.Path(folder);meta=read(folder/'COMPLETE.json')
    for name,digest in meta['files'].items():
        file=(folder/name).resolve()
        if not file.is_relative_to(folder.resolve()) or sha(file)!=digest:
            raise ValueError('Completed artifact integrity mismatch: '+name)
    return meta

def identity(panel,job,config,purpose):
    return {'schema':SCHEMA,'purpose':purpose,'job_id':job['job_id'],'recipe':config.recipe,
            'seed':job['seed'],'arm':job['arm'],'config':config.dictionary(),
            'data_signature':panel.signature,'fit_cutoff':'2013-12-31','validation':'2014-01-01..2018-12-31',
            'HMM':'C2004 D2 baseline MAP05 seed11; unchanged accepted object',
            'density':'13 intrinsic coordinates; stable latent log-Jacobian',
            'restore':'validated exact-copy holdings','sampler':'unchanged complete52 uniform starts',
            'teacher_sha256':read(OUT/'TEACHER_REUSE_CERTIFICATE.json')['bridges'][SEEDS.index(job['seed'])]['sha256'] if config.initialization=='COMMON_TEACHER' else None,
            'runtime_seal':sha(OUT/'RUNTIME_SEAL.json') if (OUT/'RUNTIME_SEAL.json').exists() else object_hash(code_hashes())}

def new_loop():
    return {'transitions':0,'chunk_resets':0,'date_counts':{},'history':[],
            'samples_since_log':[],'evaluations':[],
            'timing':{'environment':0.,'learning':0.,'checkpoint':0.,'evaluation':0.}}

def transition(agent,env,obs,ledger):
    check_stop();ledger.before(transitions=1)
    action=agent.act(obs);date=str(env.signals[env.ptr].date())
    nxt,reward,terminated,truncated,info=env.step(action)
    if terminated:raise RuntimeError('Economic termination stops queue; never discard outcome')
    agent.replay.add(obs,action,reward,nxt,terminated,truncated,info['bootstrap_valid'])
    return (env.reset() if truncated else nxt),{'date':date,'truncated':truncated,
            'action':action.copy(),'next_obs':nxt.copy(),'reward':reward,'wealth_factor':info['wealth_factor']}

def commit_latest(dest,ident,agent,env,obs,loop,purpose,ledger=None,*,fault=None):
    folder=dest/'states';folder.mkdir(parents=True,exist_ok=True)
    old=read(dest/'LATEST.json') if (dest/'LATEST.json').exists() else None
    # UUID names never overwrite the file referenced by a committed pointer.
    file=folder/f'state_u{agent.updates:06d}_{uuid.uuid4().hex}.pt'
    checkpoint(file,ident,agent,env,obs,loop,purpose)
    current={'path':file.relative_to(dest).as_posix(),'sha256':sha(file),
             'updates':agent.updates,'transitions':loop['transitions'],'identity_hash':object_hash(ident)}
    if fault=='after_state':raise Interrupted('Injected between state and pointer commits')
    prior=old.get('history',[{k:v for k,v in old.items() if k!='history'}]) if old else []
    pointer={**current,'history':[current]+prior[:1]}
    save(dest/'LATEST.json',pointer)
    if ledger:ledger.saved(agent.updates,loop['transitions'])
    # Delete only a known superseded prior commit after the pointer transaction.
    keep={x['path'] for x in pointer['history']}
    for item in prior:
        if item['path'] in keep:continue
        path=dest/item['path']
        if path.exists():
            append(dest/'superseded_resume_states.jsonl',{'path':item['path'],'sha256':sha(path),'utc':utc()})
            try:path.unlink()
            except OSError as error:append(dest/'cleanup_history.jsonl',{'path':item['path'],'error':str(error)})

def load_latest(dest,ident,agent,env,purpose):
    pointer=read(dest/'LATEST.json');file=(dest/pointer['path']).resolve()
    if not file.is_relative_to(dest.resolve()) or sha(file)!=pointer['sha256'] or pointer['identity_hash']!=object_hash(ident):
        raise ValueError('Committed checkpoint pointer mismatch; no silent fallback')
    return load_checkpoint(file,ident,agent,env,purpose)

def actor_snapshot(dest,ident,agent,point,purpose):
    file=dest/f'actor_{point:06d}.pt';digest=tensor_hash(agent.actor.state_dict())
    if file.exists():
        old=torch.load(file,map_location='cpu',weights_only=False)
        if old['identity']!=ident or old['actor_hash']!=digest or tensor_hash(old['actor'])!=digest:
            raise ValueError('Existing actor checkpoint mismatch')
    else:
        atomic_torch(file,{'schema':SCHEMA,'purpose':purpose,'identity':ident,'updates':point,
                           'actor':copy.deepcopy(agent.actor.state_dict()),'actor_hash':digest})

def evaluate_checkpoint(panel,job,agent,dest,point,loop,ledger,purpose):
    folder=dest/'validation'/f'update_{point:06d}'
    if (folder/'COMPLETE.json').exists():
        verify_complete(folder)
        if point not in loop['evaluations']:loop['evaluations'].append(point)
        return
    if folder.exists() and any(folder.iterdir()):
        archive=dest/'incomplete_evaluation_history'/f'update_{point:06d}_{uuid.uuid4().hex}'
        archive.mkdir(parents=True)
        for file in folder.iterdir():
            if file.is_file():shutil.copy2(file,archive/file.name)
    start=time.perf_counter()
    if purpose=='user_calibration':
        from .diagnostics import gradient_summary,latent_sample
        probe=read(OUT/'diagnostics/TRAINING_PROBES.json')
        from experiments.foundation_revision_20261024.contracts import observation
        training=Panel()
        inputs=np.stack([observation(training.B[i],training.X[i],training.z[i],h,job['arm'])
                         for i,h in zip(probe['indices'],probe['holdings'])])
        x=torch.tensor(inputs)
        eps=torch.randn((len(x),13),generator=torch.Generator().manual_seed(90907))
        result=gradient_summary(agent,x,eps)
        with torch.no_grad():
            deterministic=agent.actor.sample(x,torch.Generator().manual_seed(60611),True)[0]
            stochastic,lp,*_=latent_sample(agent.actor,x,eps)
        result.update(alpha=float(agent.alpha),training_states=len(x),
                      deterministic_composition_HHI=float(deterministic[:,:13].square().sum(1).mean()),
                      stochastic_composition_HHI=float(stochastic[:,:13].square().sum(1).mean()),
                      deterministic_mean_exposure=float(deterministic[:,-1].mean()),
                      stochastic_mean_exposure=float(stochastic[:,-1].mean()),
                      sampled_entropy=float(-lp.mean()),no_learning=True)
        save(dest/f'TRAINING_GRADIENT_ACTION_DIAGNOSTICS_{point:06d}.json',result)
    evaluate(panel,agent.actor.state_dict(),job['arm'],dest=folder,budget=ledger,purpose=purpose)
    save(folder/'INDEPENDENT_METRICS.json',verify_daily_metrics(folder/'daily_path.parquet',folder/'METRICS.json',panel.u.index))
    save(folder/'COMPLETE.json',{'checkpoint_update':point,'purpose':purpose,'files':{
        p.relative_to(folder).as_posix():sha(p) for p in folder.rglob('*') if p.is_file() and p.name!='COMPLETE.json'}})
    loop['timing']['evaluation']+=time.perf_counter()-start
    loop['evaluations'].append(point)

def job_run(panel,job,config,teacher,ledger,resume,*,base=None,purpose='user_calibration',evaluation_panel=None):
    if purpose=='user_calibration' and config.dictionary()!=Config(config.recipe).dictionary():
        raise ValueError('Sealed production config required')
    if purpose!='user_calibration' and (base is None or config.max_updates>300 or not getattr(evaluation_panel,'synthetic',False)):
        raise ValueError('Isolated engineering path, bounded updates and synthetic evaluator required')
    dest=(base if base is not None else OUT/'calibration/jobs')/job['job_id']
    dest.mkdir(parents=True,exist_ok=True);ident=identity(panel,job,config,purpose)
    if (dest/'COMPLETE.json').exists():
        meta=verify_complete(dest)
        if meta['identity']!=ident:raise ValueError('Completed identity mismatch')
        print('Verified/skipped completed',job['job_id'],flush=True)
        return 'COMPLETE'
    if (dest/'FAILED.json').exists():raise RuntimeError('Failed job requires diagnosis; no automatic retry')
    if (dest/'JOB_STATUS.json').exists() and not resume:raise RuntimeError('Existing job requires resume')
    agent=env=obs=loop=None
    try:
        agent=Agent(job['seed'],config,teacher);env=panel.environment(job['arm'],job['seed'],config.chunk)
        obs=env.reset();loop=new_loop()
        if resume and (dest/'LATEST.json').exists():obs,loop=load_latest(dest,ident,agent,env,purpose)
        elif list(dest.glob('actor_*.pt')):raise ValueError('Orphan actor without committed checkpoint')
        save(dest/'IDENTITY.json',ident)
        save(dest/'JOB_STATUS.json',{'status':'RUNNING','updates':agent.updates,'transitions':loop['transitions']})
        points=CHECKPOINTS if purpose=='user_calibration' else (0,config.max_updates)
        evalpanel=evaluation_panel if evaluation_panel is not None else panel
        if agent.updates in points:
            actor_snapshot(dest,ident,agent,agent.updates,purpose)
            commit_latest(dest,ident,agent,env,obs,loop,purpose,ledger)
            evaluate_checkpoint(evalpanel,job,agent,dest,agent.updates,loop,ledger,purpose)
            commit_latest(dest,ident,agent,env,obs,loop,purpose,ledger)
        last_commit=time.perf_counter()
        while agent.updates<config.max_updates:
            start=time.perf_counter();obs,rec=transition(agent,env,obs,ledger)
            loop['timing']['environment']+=time.perf_counter()-start
            loop['transitions']+=1;loop['chunk_resets']+=int(rec['truncated'])
            loop['date_counts'][rec['date']]=loop['date_counts'].get(rec['date'],0)+1
            updated=False
            if loop['transitions']>config.warmup:
                ledger.before(updates=1);start=time.perf_counter();stats=agent.update()
                loop['timing']['learning']+=time.perf_counter()-start;loop['samples_since_log'].append(stats);updated=True
                if agent.updates%100==0:
                    group=loop['samples_since_log'];row={k:float(np.mean([r[k] for r in group])) for k in group[0]}
                    row.update(updates=agent.updates,transitions=loop['transitions'],unique_dates=len(loop['date_counts']),
                               RSS_bytes=psutil.Process().memory_info().rss)
                    loop['history'].append(row);loop['samples_since_log']=[]
                    csv_save(dest/'training_diagnostics.csv',pd.DataFrame(loop['history']))
                if agent.updates%1000==0:
                    print(job['job_id'],f'{agent.updates:,}/{config.max_updates:,} updates; alpha={stats["alpha"]:.6g}',flush=True)
            due=updated and agent.updates in points
            if due:
                actor_snapshot(dest,ident,agent,agent.updates,purpose)
                commit_latest(dest,ident,agent,env,obs,loop,purpose,ledger)
                evaluate_checkpoint(evalpanel,job,agent,dest,agent.updates,loop,ledger,purpose)
            if due or (updated and agent.updates%1000==0) or time.perf_counter()-last_commit>=60:
                start=time.perf_counter();commit_latest(dest,ident,agent,env,obs,loop,purpose,ledger)
                loop['timing']['checkpoint']+=time.perf_counter()-start;last_commit=time.perf_counter()
                save(dest/'JOB_STATUS.json',{'status':'RUNNING','updates':agent.updates,'transitions':loop['transitions']})
        commit_latest(dest,ident,agent,env,obs,loop,purpose,ledger)
        save(dest/'TRAINING_COVERAGE.json',{'date_counts':loop['date_counts'],'unique_signal_dates':len(loop['date_counts']),
              'transitions':loop['transitions'],'replay_draws':agent.replay.draws,'replay_occupancy':agent.replay.size})
        save(dest/'TIMING.json',loop['timing'])
        status={'status':'COMPLETE','updates':agent.updates,'transitions':loop['transitions']}
        # Commit completion manifest first; status is advisory and repairable.
        save(dest/'JOB_STATUS.json',{'status':'COMMITTING',**{k:v for k,v in status.items() if k!='status'}})
        files={p.relative_to(dest).as_posix():sha(p) for p in dest.rglob('*') if p.is_file()
               and p.name not in ('COMPLETE.json','JOB_STATUS.json') and not p.name.endswith('.pending')}
        save(dest/'COMPLETE.json',{'schema':SCHEMA,'identity':ident,'updates':agent.updates,'transitions':loop['transitions'],
                                 'files':files,'utc':utc()})
        save(dest/'JOB_STATUS.json',status)
        return 'COMPLETE'
    except BaseException as error:
        status='INTERRUPTED' if isinstance(error,Interrupted) else 'BUDGET_EXHAUSTED' if isinstance(error,BudgetExceeded) else 'FAILED'
        primary={'status':status,'error_type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc(),
                 'updates':agent.updates if agent is not None else 0,
                 'transitions':loop['transitions'] if loop is not None else 0,'utc':utc()}
        for label,operation in [
            ('checkpoint',lambda:commit_latest(dest,ident,agent,env,obs,loop,purpose,ledger) if agent is not None and loop is not None and status!='FAILED' else None),
            ('status',lambda:save(dest/'JOB_STATUS.json',primary)),
            ('failure',lambda:save(dest/'FAILED.json',primary) if status=='FAILED' else append(dest/'interruptions.jsonl',primary))]:
            try:operation()
            except BaseException as secondary:print('Secondary cleanup failure',label,str(secondary),'Primary:',repr(error),flush=True)
        raise

def dry_run():
    from .prepare import verify_seal
    verify_seal();registry=read(OUT/'CALIBRATION_REGISTRY.json')['jobs']
    if len(registry)!=32 or sum(j['max_updates'] for j in registry)!=1600000:
        raise ValueError('Sealed full matrix mismatch')
    result={'passed':True,'jobs':registry,'logical_update_cap':1600000,'physical_update_cap':1600000,
            'active_seconds_cap':36000,'job_seconds_cap':5400,'fresh_R0':True,
            'no_agents_teachers_or_rollouts_constructed':True,'queue_launched':False}
    save(OUT/'DRY_RUN_DISPATCH.json',result)
    print('Dry run passed: 32 jobs, 1.6m updates, 10-hour active / 1.6m physical ceilings. No training.')
    return result

def run(resume=False,dry=False):
    if dry:return dry_run()
    from .prepare import verify_seal
    verify_seal();approval=read(OUT/'preflight/APPROVAL.json')
    if not approval['passed'] or approval['runtime_seal']!=sha(OUT/'RUNTIME_SEAL.json'):
        raise RuntimeError('Current-seal preflight approval required')
    install_stop_handler();queue=OUT/'calibration';queue.mkdir(exist_ok=True)
    with QueueLock(queue/'RUNNING.lock'):
        path=queue/'QUEUE_STATUS.json'
        state=read(path) if path.exists() else {'status':'NOT_RUN','jobs':{},'sessions':[],'history':[]}
        if state['status']=='FAILED':raise RuntimeError('Queue failure requires diagnosis; no retry')
        state['sessions'].append({'utc':utc(),'resume':resume});state.update(status='RUNNING',current=None,message=None)
        save(path,state);budget=None;current=None
        try:
            panel=Panel();teachers={}
            for bridge in read(OUT/'TEACHER_REUSE_CERTIFICATE.json')['bridges']:
                p=ROOT/bridge['path']
                if sha(p)!=bridge['sha256']:raise ValueError('Teacher source changed')
                teachers[bridge['seed']]=torch.load(p,map_location='cpu',weights_only=False)['actor']
            for job in read(OUT/'CALIBRATION_REGISTRY.json')['jobs']:
                check_stop();current=job['job_id'];state.update(current=current,message=None);save(path,state)
                budget=user_budget(current);cfg=Config(job['recipe'])
                result=job_run(panel,job,cfg,teachers[job['seed']] if cfg.initialization=='COMMON_TEACHER' else None,budget,resume)
                budget.close(result);budget=None;state['jobs'][current]=result;save(path,state)
            state.update(status='COMPLETE',current=None,message=None)
        except BaseException as error:
            status='INTERRUPTED' if isinstance(error,Interrupted) else 'BUDGET_EXHAUSTED' if isinstance(error,BudgetExceeded) else 'FAILED'
            evidence={'utc':utc(),'current':current,'status':status,'message':str(error),'traceback':traceback.format_exc()}
            state.update(status=status,current=current,message=str(error));state['history'].append(evidence)
            try:append(queue/'FAILURES_AND_INTERRUPTS.jsonl',evidence)
            except BaseException as secondary:print('Failure log unavailable:',secondary,'Primary:',repr(error),flush=True)
            print('Queue stopped:',status,repr(error),flush=True)
        finally:
            if budget is not None:
                try:budget.close(state['status'])
                except BaseException as secondary:print('Budget close failed; conservative lease retained:',secondary,flush=True)
            try:save(path,state)
            except BaseException as secondary:print('Status save failed:',secondary,flush=True)
            try:
                from .summarize import summarize
                summarize()
            except BaseException as secondary:print('Partial report could not be written:',secondary,flush=True)
    print('Calibration status:',state['status'],'Report:',OUT/'WO-007_CALIBRATION_RESULTS.md',flush=True)
    if state['status'] in ('FAILED','BUDGET_EXHAUSTED'):
        raise RuntimeError(state['message'])
