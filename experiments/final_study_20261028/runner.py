"""Serial development dispatcher. Main release uses a separate signed freeze."""
import copy
import dataclasses
import gc
import time
import traceback
import torch
import numpy as np
from . import common
from .common import *
from .algorithms import Learner,cpu_tree
from .storage import commit,restore,actor_save,verify_complete
from .evaluation import evaluate,old_diagnostics
from .resources import Resources

def points(c):
    if c.engineering:return (0,c.rollout*c.rollouts) if c.algorithm=='PPO' else (0,c.max_cycles)
    if c.checkpoint_counts:return c.checkpoint_counts
    if c.algorithm=='PPO':return tuple(sorted(set([0]+[int(np.ceil(k/c.rollout))*c.rollout for k in CHECKPOINTS[1:]]+[c.rollout*c.rollouts])))
    return CHECKPOINTS

def point(c,learner,loop):
    return loop['rollouts']*c.rollout if c.algorithm=='PPO' else learner.cycles

def empty_buffer():
    return {k:[] for k in ('obs','latent','logp','value','reward','next_value','term','trunc')}

def new_loop():
    return dict(transitions=0,rollouts=0,buffer=empty_buffer(),date_counts={},history=[],snapshots=[],evaluations=[],
        timing=dict(environment=0.,optimization=0.,evaluation=0.,checkpoint=0.,cooling=0.))

def train_operation(learner,env,obs,loop,work):
    """One transaction boundary: complete transition/update or PPO minibatch."""
    c=learner.c;b=loop['buffer'];start=time.perf_counter()
    if c.algorithm=='PPO' and len(b['reward'])==c.rollout:
        finished=learner.ppo_minibatch(b,work)
        loop['timing']['optimization']+=time.perf_counter()-start
        if finished:loop['rollouts']+=1;loop['buffer']=empty_buffer()
        return obs,False
    work.before(transitions=1)
    date=str(env.signals[env.ptr].date())
    if c.algorithm=='PPO':action,z,lp,val=learner.act(obs,rollout=True)
    else:action=learner.act(obs)
    nxt,reward,term,trunc,info=env.step(action)
    if term:raise RuntimeError('Economic termination; preserve failure, no outcome deletion')
    loop['transitions']+=1;loop['date_counts'][date]=loop['date_counts'].get(date,0)+1
    if c.algorithm=='PPO':
        with torch.no_grad():nv=float(learner.value(learner.tensor(nxt).unsqueeze(0))[0,0])
        for key,v in zip(('obs','latent','logp','value','reward','next_value','term','trunc'),(obs.copy(),z,lp,val,reward,nv,term,trunc)):b[key].append(v)
    else:learner.replay.add(obs,action,reward,nxt,term,trunc,info['bootstrap_valid'])
    obs=env.reset() if trunc else nxt
    loop['timing']['environment']+=time.perf_counter()-start
    if c.algorithm!='PPO' and loop['transitions']>c.warmup:
        start=time.perf_counter();learner.update(work);loop['timing']['optimization']+=time.perf_counter()-start
    if learner.last and (loop['transitions']%500==0 or c.engineering):
        loop['history'].append(dict(transitions=loop['transitions'],**learner.last))
    return obs,trunc

def finished(c,learner,loop):
    return loop['rollouts']>=c.rollouts if c.algorithm=='PPO' else learner.cycles>=c.max_cycles

def run_job(panel,job,c,dest,work,*,resume=False,resources=None,identity_extra=None,stop_after=None):
    dest.mkdir(parents=True,exist_ok=True)
    if c.engineering and (not getattr(panel,'synthetic',False) or c.max_cycles>200 or c.rollout*c.rollouts>1500):
        raise ValueError('Engineering purpose/cap mismatch')
    ident=dict(schema=SCHEMA,job=job,config=c.dictionary(),panel=panel.signature,purpose='engineering' if c.engineering else c.phase,
               seal=sha(OUT/'RUNTIME_SEAL.json') if (OUT/'RUNTIME_SEAL.json').exists() else None,extra=identity_extra)
    if (dest/'COMPLETE.json').exists():
        meta=verify_complete(dest)
        if meta['identity']!=ident:raise ValueError('Completed identity differs')
        return 'COMPLETE'
    if (dest/'TRAINING_MANIFEST.json').exists():
        meta=read(dest/'TRAINING_COMPLETE.json')
        if meta['identity']!=ident:raise ValueError('Completed training identity differs')
        for name,digest in read(dest/'TRAINING_MANIFEST.json')['files'].items():
            if sha(dest/name)!=digest:raise ValueError('Completed training artifact differs: '+name)
        return 'TRAINING_COMPLETE'
    if (dest/'FAILED.json').exists():raise RuntimeError('Preserved failed job requires diagnosis; no automatic retry')
    if (dest/'LATEST.json').exists() and not resume:raise RuntimeError('Existing run: use resume')
    learner=Learner(job['seed'],c);env=panel.environment(job['arm'],job['seed'],c.chunk);obs=env.reset();loop=new_loop()
    if (dest/'LATEST.json').exists():obs,loop=restore(dest,ident,learner,env)
    cooling_base=loop['timing']['cooling'];cooling_start=resources.cooling_seconds if resources else 0.
    def persist():
        if resources:loop['timing']['cooling']=cooling_base+resources.cooling_seconds-cooling_start
        start=time.perf_counter();commit(dest,ident,learner,env,obs,loop)
        loop['timing']['checkpoint']+=time.perf_counter()-start
    def snapshot():
        k=point(c,learner,loop)
        if k not in points(c) or k in loop['snapshots']:return
        existed=(dest/f'actor_{k:06d}.pt').exists()
        t=time.perf_counter();file=actor_save(dest,learner,k,ident);loop['snapshots'].append(k)
        append(dest/'archive_io.jsonl',dict(point=k,file_bytes=file.stat().st_size,bytes_written=0 if existed else file.stat().st_size,
            reused=existed,seconds=time.perf_counter()-t,utc=utc()))
        # Actor-only archives do not serialize the replay. Periodic/full stop
        # recovery remains independent; replaying an actor point verifies it.
    try:
        save(dest/'IDENTITY.json',ident);snapshot();lastsave=time.perf_counter()
        while not finished(c,learner,loop):
            check_stop()
            if resources:resources.tick(persist)
            obs,chunk=train_operation(learner,env,obs,loop,work)
            if c.algorithm!='PPO' or not loop['buffer']['reward']:snapshot()
            if resources and chunk:resources.tick(persist,chunk=True)
            if time.perf_counter()-lastsave>=60 or (loop['transitions']%1000==0 and (c.algorithm!='PPO' or not loop['buffer']['reward'])):
                persist();lastsave=time.perf_counter()
                print(json.dumps(dict(job=job['job_id'],phase='training',logical_transitions=loop['transitions'],cycles=learner.cycles,
                    optimizer_steps=learner.optimizer_steps,physical_session_transitions=work.t,physical_session_optimizer_steps=work.o,
                    target_cycles=c.max_cycles if c.algorithm!='PPO' else None,target_rollouts=c.rollouts if c.algorithm=='PPO' else None)),flush=True)
            if stop_after is not None and loop['transitions']>=stop_after:raise Interrupted('Engineering staged stop')
        snapshot();persist()
        save(dest/'TRAINING_COMPLETE.json',dict(identity=ident,transitions=loop['transitions'],cycles=learner.cycles,
            optimizer_steps=learner.optimizer_steps,actor_steps=learner.actor_steps,rollouts=loop['rollouts'],history=loop['history'],date_counts=loop['date_counts'],
            replay_draws=learner.replay.draws if learner.replay else None,timing=loop['timing']))
        immutable_json(dest/'TRAINING_MANIFEST.json',dict(identity=ident,files={p.name:sha(p) for p in
            [dest/'IDENTITY.json',dest/'TRAINING_COMPLETE.json']+sorted(dest.glob('actor_*.pt'))}))
        save(dest/'JOB_STATUS.json',dict(status='TRAINING_COMPLETE',transitions=loop['transitions'],cycles=learner.cycles,optimizer_steps=learner.optimizer_steps))
        return 'TRAINING_COMPLETE'
    except Interrupted:
        persist();save(dest/'JOB_STATUS.json',dict(status='INTERRUPTED',transitions=loop['transitions'],cycles=learner.cycles,optimizer_steps=learner.optimizer_steps));raise
    except BaseException as e:
        save(dest/'FAILED.json',dict(error=repr(e),traceback=traceback.format_exc(),transitions=loop['transitions'],cycles=learner.cycles))
        try:persist()
        except Exception as secondary:append(dest/'secondary_errors.jsonl',dict(error=repr(secondary)))
        raise
    finally:
        del learner;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()

def policy_definitions(c):
    def rounded(k):return int(np.ceil(k/c.rollout))*c.rollout if c.algorithm=='PPO' else k
    return [tuple(rounded(k) for k in p) for p in CANDIDATES]

def evaluate_job(panel,job,c,dest,work,resources,*,start='2014-01-01',end='2018-12-31'):
    evaluation_start=time.perf_counter()
    definitions=[(p,) for p in points(c)]+[p for p in policy_definitions(c) if len(p)>1]
    states={p:torch.load(dest/f'actor_{p:06d}.pt',map_location='cpu',weights_only=False)['actor'] for p in points(c)}
    for policy in definitions:
        check_stop();folder=dest/'validation'/('_'.join(map(str,policy)))
        ident=dict(training_identity=read(dest/'IDENTITY.json'),points=policy,fee=.001,band=None,backend='CPU float32 deterministic; own ledger float64',start=start,end=end)
        evaluate(panel,[states[p] for p in policy],job['arm'],folder,ident,start=start,end=end,work=work,resources=resources)
    append(dest/'evaluation_sessions.jsonl',dict(utc=utc(),seconds=time.perf_counter()-evaluation_start,definitions=len(definitions)))
    save(dest/'COMPLETE.json',dict(identity=read(dest/'IDENTITY.json'),files={p.relative_to(dest).as_posix():sha(p) for p in dest.rglob('*')
        if p.is_file() and p.name not in ('COMPLETE.json','JOB_STATUS.json','telemetry.jsonl','RESOURCE_PAUSE.json') and 'states' not in p.parts}))
    save(dest/'JOB_STATUS.json',dict(status='COMPLETE',**{k:read(dest/'TRAINING_COMPLETE.json')[k] for k in ('transitions','cycles','optimizer_steps')}))

def verify_seal():
    from .release import verify_inputs
    return verify_inputs()

def validate_runtime(expected):
    import importlib.metadata
    import subprocess
    import sys
    if pathlib.Path(sys.executable).resolve()!=pathlib.Path(expected['executable']).resolve():
        raise RuntimeError('Interpreter changed; use the qualified executable')
    for name,version in expected['packages'].items():
        if importlib.metadata.version(name)!=version:raise RuntimeError('Package changed: '+name+'; requalification required')
    if torch.version.cuda!=expected['cuda_build'] or not torch.cuda.is_available():raise RuntimeError('Qualified CUDA build unavailable')
    if torch.cuda.get_device_name(0)!=expected['device']:raise RuntimeError('CUDA device changed; no fallback')
    r=subprocess.run(['nvidia-smi','--query-gpu=driver_version,name','--format=csv,noheader'],capture_output=True,text=True,timeout=5,creationflags=0x08000000)
    if r.returncode or not r.stdout.strip():raise RuntimeError('Driver identity unavailable; no unqualified dispatch')
    driver,device=r.stdout.strip().splitlines()[0].split(',',1)
    if driver.strip()!=expected['driver'] or device.strip()!=expected['device']:
        raise RuntimeError('Driver/device identity changed; requalification required')

def dry_run():
    verify_seal();jobs=read(OUT/'DEVELOPMENT_REGISTRY.json')['jobs'];assert len(jobs)==40
    assert len(read(OUT/'SAVED_DIAGNOSTICS_REGISTRY.json'))==48
    return dict(dry_run=True,jobs=40,saved_paths=48,training_transitions=2202368,SAC_cycles=1200000,TD3_critic_cycles=400000,TD3_actor_steps=200000,
                PPO_minibatch_steps=17280,training_backend='cuda:0',substantive_jobs_launched=0,main_jobs=100,main_release='BLOCKED until separate signed freeze')

def run(resume=False,dry=False,chunk_pause=None):
    if dry:print(json.dumps(dry_run(),indent=2));return
    verify_seal()
    from experiments.rl_calibration_20261026.environment import Panel
    install_handler();panel=Panel();root=OUT/'development';root.mkdir(exist_ok=True)
    with QueueLock(root/'QUEUE.lock'):
        if (root/'QUEUE_STATUS.json').exists() and not resume:raise RuntimeError('Existing queue requires resume')
        status=dict(status='RUNNING',phase='training',current_job=None,error=None,utc=utc());save(root/'QUEUE_STATUS.json',status)
        profile=read(root/'EXECUTION_PROFILE.json') if (root/'EXECUTION_PROFILE.json').exists() else dict(name='balanced',chunk_pause=.05)
        if chunk_pause is not None:
            if not 0<=chunk_pause<=5:raise ValueError('Chunk pause must be in [0,5] seconds')
            profile['chunk_pause']=chunk_pause
        append(root/'profile_history.jsonl',dict(utc=utc(),**profile));save(root/'EXECUTION_PROFILE.json',profile)
        resources=Resources(root,chunk_pause=profile['chunk_pause'])
        try:
            for j in read(OUT/'DEVELOPMENT_REGISTRY.json')['jobs']:
                check_stop();dest=root/'jobs'/j['job_id']
                if (dest/'COMPLETE.json').exists():verify_complete(dest);continue
                status.update(phase='training/evaluation',current_job=j['job_id']);save(root/'QUEUE_STATUS.json',status)
                print(f"[{j['order']}/40] {j['job_id']} CUDA training",flush=True)
                w=Work(root/'WORK.json',j['job_id'])
                try:
                    c=Config(algorithm=j['algorithm'],recipe=j['recipe'],lr=j['lr'])
                    run_job(panel,j,c,dest,w,resume=resume,resources=resources)
                    evaluate_job(panel,j,c,dest,w,resources)
                finally:w.close('CLOSED')
            status['phase']='saved_policy_diagnostics';save(root/'QUEUE_STATUS.json',status)
            for j in read(OUT/'SAVED_DIAGNOSTICS_REGISTRY.json'):
                check_stop();dest=root/'saved_diagnostics'/j['diagnostic_id'];status['current_job']=j['diagnostic_id'];save(root/'QUEUE_STATUS.json',status)
                source=ROOT/'outputs/rl_calibration_20261026/calibration/jobs'/f"{j['recipe']}__seed{j['seed']}__{j['arm']}"
                states=[torch.load(source/f'actor_{p:06d}.pt',map_location='cpu',weights_only=False)['actor'] for p in j['points']]
                w=Work(root/'WORK.json',j['diagnostic_id'])
                try:evaluate(panel,states,j['arm'],dest,dict(job=j,seal=sha(OUT/'RUNTIME_SEAL.json')),band=j['band'],work=w,resources=resources)
                finally:w.close('CLOSED')
            status.update(status='COMPLETE',phase='development complete; analysis freeze pending',current_job=None,error=None)
        except Interrupted as e:status.update(status='INTERRUPTED',error=str(e))
        except BaseException as e:status.update(status='FAILED',error=repr(e),traceback=traceback.format_exc())
        finally:
            save(root/'QUEUE_STATUS.json',status)
            from .reporting import development_report
            try:development_report()
            except BaseException as report_error:
                save(root/'REPORT_FAILURE.json',dict(error=repr(report_error),traceback=traceback.format_exc(),primary_status=status))
                print('Report failure; committed work preserved:',repr(report_error),flush=True)
                if status['status']=='COMPLETE':
                    status.update(status='REPORT_FAILED',error=repr(report_error));save(root/'QUEUE_STATUS.json',status)
            print('WO008 status:',status['status'],flush=True)
        if status['status'] in ('FAILED','REPORT_FAILED'):raise RuntimeError(status['error'])
