"""Job-isolated trainers. All substantive dispatch is user-launched."""
import dataclasses
import gc
import time
import traceback
import torch
import numpy as np
from .common import *
from .data import Panel
from .learner import Learner
from .storage import commit_pointer,load_pointer,save_actor
from .evaluation import evaluate

class Work:
    def __init__(self,path):
        self.path=path;self.start=time.time();self.t=0;self.o=0
        self.data=read(path) if path.exists() else dict(sessions=[])
        self.row=dict(start_utc=utc(),status='ACTIVE',seconds=0,transitions=0,optimizer_steps=0)
        self.data['sessions'].append(self.row);self.flush(reserve=True)
    def before(self,transitions=0,optimizers=0):
        self.t+=transitions;self.o+=optimizers
        if self.t%100==1 and transitions:self.flush(reserve=True)
    def flush(self,reserve=False,status=None):
        self.row.update(seconds=time.time()-self.start+(5 if reserve else 0),transitions=self.t+(100 if reserve else 0),optimizer_steps=self.o+(300 if reserve else 0))
        if status:self.row['status']=status
        save(self.path,self.data)

def operation(learner,env,o,loop,work):
    work.before(transitions=1);action=learner.act(o);n,r,term,trunc,info=env.step(action)
    if term:raise RuntimeError('Economic termination retained as failure')
    learner.replay.add(o,action,r,n,term,trunc,info['bootstrap_valid']);loop['transitions']+=1
    date=info['signal'];loop['date_counts'][date]=loop['date_counts'].get(date,0)+1
    o=env.reset() if trunc else n
    if loop['transitions']>learner.c.warmup:learner.update(work)
    return o

def resource_sample():
    import psutil,subprocess,shutil
    v=psutil.virtual_memory();r=dict(utc=utc(),host_used=v.used,host_available=v.available,disk_free=shutil.disk_usage(OUT).free)
    try:
        s=subprocess.run(['nvidia-smi','--query-gpu=temperature.gpu,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=4,creationflags=0x08000000)
        temp,mem=s.stdout.strip().splitlines()[0].split(',');r.update(gpu_temperature=float(temp),gpu_free_MiB=float(mem))
    except Exception as e:r.update(gpu_temperature=None,error=repr(e))
    return r

def pressure(r):
    return r.get('gpu_temperature') is None or r['gpu_temperature']>=80 or r['host_used']>=12_000_000_000 or r['host_available']<1.5*1024**3 or r['disk_free']<5*1024**3

def worker(job,device,deadline):
    from experiments.rl_calibration_20261026.common import QueueLock
    dest=OUT/'jobs'/job['job_id'];dest.mkdir(parents=True,exist_ok=True)
    with QueueLock(dest/'JOB.lock'):return run_worker(job,device,deadline)

def run_worker(job,device,deadline):
    handler();verify_release()
    dest=OUT/'jobs'/job['job_id'];dest.mkdir(parents=True,exist_ok=True)
    config=Config(design=job['design'],device=device)
    panel=Panel(job['design']);identity=clean(dict(job=job,config=config.dictionary(),panel=panel.signature,release=sha(OUT/'PREPARATION_RELEASE.json')))
    if (dest/'FAILED.json').exists():raise RuntimeError('Failed job preserved; automatic retraining disabled')
    if (dest/'TRAINING_COMPLETE.json').exists():
        r=read(dest/'TRAINING_COMPLETE.json')
        if r['identity']!=identity:raise ValueError('Completed job identity differs')
        for n,h in r['files'].items():
            if sha(dest/n)!=h:raise ValueError('Completed actor corrupted')
        return
    learner=Learner(job['seed'],config);env=panel.environment(job['arm'],job['seed']);o=env.reset()
    loop=dict(transitions=0,date_counts={},archived=[],history=[])
    if (dest/'LATEST.json').exists():
        s=load_pointer(dest,'LATEST.json',identity);learner.restore(s['learner']);env.restore(s['env']);o=s['obs'];loop=s['loop']
    save(dest/'IDENTITY.json',identity);work=Work(dest/'WORK.json');lastsave=time.time();lastresource=0.;status='RUNNING'
    def persist():
        commit_pointer(dest,'LATEST.json',identity,dict(learner=learner.state(),env=env.state(),obs=o.copy(),loop=loop))
        save(dest/'JOB_STATUS.json',dict(status='SAVED',cycles=learner.cycles,transitions=loop['transitions'],optimizer_steps=learner.optimizer_steps,utc=utc()))
        work.flush(reserve=True)
    try:
        while learner.cycles<config.max_cycles:
            check(deadline)
            if time.time()-lastresource>=10:
                r=resource_sample();note(dest/'telemetry.jsonl',r);lastresource=time.time()
                if pressure(r):
                    persist()
                    while pressure(r):
                        check(deadline);time.sleep(1)
                        if time.time()-lastresource>=10:r=resource_sample();note(dest/'telemetry.jsonl',r);lastresource=time.time()
            o=operation(learner,env,o,loop,work)
            if learner.cycles in POINTS and learner.cycles not in loop['archived']:
                save_actor(dest,learner,learner.cycles,identity);loop['archived'].append(learner.cycles)
                loop['history'].append(dict(cycles=learner.cycles,transitions=loop['transitions'],**{k:v for k,v in learner.last.items() if k!='cycles'}))
            if time.time()-lastsave>=60:
                persist();lastsave=time.time();print(json.dumps(dict(job=job['job_id'],cycles=learner.cycles,transitions=loop['transitions'])),flush=True)
        persist()
        save(dest/'TRAINING_COMPLETE.json',dict(identity=identity,cycles=learner.cycles,transitions=loop['transitions'],optimizer_steps=learner.optimizer_steps,
            date_counts=loop['date_counts'],history=loop['history'],files={f'actor_{k:06d}.pt':sha(dest/f'actor_{k:06d}.pt') for k in POINTS}))
        status='TRAINING_COMPLETE'
    except Stop as e:status='PAUSED';print(job['job_id'],str(e),flush=True);persist()
    except BaseException as e:
        status='FAILED';save(dest/'FAILED.json',dict(error=repr(e),traceback=traceback.format_exc(),utc=utc()))
        try:persist()
        except Exception as secondary:note(dest/'secondary_errors.jsonl',dict(error=repr(secondary)))
        raise
    finally:
        work.flush(status=status)
        save(dest/'JOB_STATUS.json',dict(status=status,cycles=learner.cycles,transitions=loop['transitions'],optimizer_steps=learner.optimizer_steps,utc=utc()))
        del learner;gc.collect()

def evaluate_job(job,policies=POLICIES,deadline=None):
    dest=OUT/'jobs'/job['job_id'];panel=Panel(job['design']).for_arm(job['arm'],job['seed'])
    if not (dest/'TRAINING_COMPLETE.json').exists():return []
    done=read(dest/'TRAINING_COMPLETE.json');rows=[]
    for points in policies:
        check(deadline)
        files=[dest/f'actor_{p:06d}.pt' for p in points]
        for f in files:
            if sha(f)!=done['files'][f.name]:raise ValueError('Actor archive mismatch')
        states=[torch.load(f,map_location='cpu',weights_only=False)['actor'] for f in files];policy='_'.join(map(str,points))
        m=evaluate(panel,states,job['arm'],dest/'evaluation'/policy,dict(job=job,policy=points,source={f.name:sha(f) for f in files}),deadline=deadline)
        rows.append(dict(design=job['design'],seed=job['seed'],arm=job['arm'],policy=policy,**m))
    return rows
