import gc
import time
import traceback
import torch
import numpy as np
from .common import *
from .models import learner,panel,effective_design
from .resources import Resources,backend_for
from .evaluation import evaluate
from experiments.diagnostic_rescue_20261029.storage import load_pointer,commit_pointer,save_actor
from experiments.diagnostic_rescue_20261029.training import operation

class Work:
    def __init__(self,dest):
        self.path=dest/'WO011_WORK.json';self.state=read(self.path) if self.path.exists() else dict(sessions=[])
        self.start=time.time();self.t=self.o=0;self.last=0.
        self.row=dict(work_order='WO011',start_utc=utc(),status='ACTIVE',seconds=0,transitions=0,optimizer_steps=0)
        self.state['sessions'].append(self.row);self.flush(True)
    def before(self,transitions=0,optimizers=0):
        self.t+=transitions;self.o+=optimizers
        if time.time()-self.last>=10:self.flush(True)
    def flush(self,reserve=False,status=None):
        self.row.update(seconds=time.time()-self.start+(10 if reserve else 0),transitions=self.t+(1000 if reserve else 0),optimizer_steps=self.o+(3000 if reserve else 0))
        if status:self.row['status']=status
        save(self.path,self.state);self.last=time.time()

def worker(j,device,deadline):
    from experiments.rl_calibration_20261026.common import QueueLock
    dest=folder(j);dest.mkdir(parents=True,exist_ok=True)
    with QueueLock(dest/'JOB.lock'):
        try:run_job(j,device,deadline)
        except Stop as ex:
            # A stop during startup precedes any physical training. Preserve
            # the inherited checkpoint/status counts instead of classifying
            # this normal stop as a crashed learner process.
            r=read(dest/'JOB_STATUS.json') if (dest/'JOB_STATUS.json').exists() else dict(cycles=0,transitions=0,optimizer_steps=0)
            save(dest/'JOB_STATUS.json',dict(status='PAUSED',cycles=r.get('cycles',0),transitions=r.get('transitions',0),optimizer_steps=r.get('optimizer_steps',0),utc=utc(),message=str(ex)))
            print(str(ex),flush=True)

def run_job(j,device,deadline):
    handler();verify();check(deadline)
    if device!=backend_for(j['design'],j['seed']):raise ValueError('Paired backend assignment changed')
    dest=folder(j);c=Config(design=j['design'],device=device);p=panel(j['design'])
    inherited=dest/'INHERITED.json'
    identity=read(dest/'IDENTITY.json') if inherited.exists() else clean(dict(schema='WO011/v1',job=j,config=c.dictionary(),panel=p.signature,release=sha(RUN/'RELEASE.json')))
    if identity['config']!=c.dictionary() or identity['panel']!=p.signature:raise ValueError('Inherited model/config/panel would change')
    if (dest/'FAILED.json').exists():raise RuntimeError('Preserved failure requires diagnosis; no automatic retry')
    if (dest/'TRAINING_COMPLETE.json').exists():
        for n,h in read(dest/'TRAINING_COMPLETE.json')['files'].items():
            if sha(dest/n)!=h:raise ValueError('Completed actor changed')
        return
    l=learner(j['seed'],c);e=p.environment(j['arm'],j['seed']);o=e.reset();loop=dict(transitions=0,date_counts={},archived=[],history=[])
    if (dest/'LATEST.json').exists():
        s=load_pointer(dest,'LATEST.json',identity);l.restore(s['learner']);e.restore(s['env']);o=s['obs'];loop=s['loop']
    save(dest/'IDENTITY.json',identity);w=Work(dest);resources=Resources(dest/'telemetry.jsonl');lastsave=time.time();state='RUNNING'
    def persist():
        commit_pointer(dest,'LATEST.json',identity,dict(learner=l.state(),env=e.state(),obs=o.copy(),loop=loop))
        save(dest/'JOB_STATUS.json',dict(status='SAVED',cycles=l.cycles,transitions=loop['transitions'],optimizer_steps=l.optimizer_steps,utc=utc()));w.flush(True)
    try:
        while l.cycles<30000:
            check(deadline);resources.tick(persist,deadline);o=operation(l,e,o,loop,w)
            if l.cycles in POINTS and l.cycles not in loop['archived']:
                save_actor(dest,l,l.cycles,identity);loop['archived'].append(l.cycles)
                loop['history'].append(dict(cycles=l.cycles,transitions=loop['transitions'],**{k:v for k,v in l.last.items() if k!='cycles'}))
            if time.time()-lastsave>=60:
                persist();lastsave=time.time();print(__import__('json').dumps(dict(job=j['job_id'],cycles=l.cycles,transitions=loop['transitions'])),flush=True)
        persist();save(dest/'TRAINING_COMPLETE.json',dict(identity=identity,cycles=l.cycles,transitions=loop['transitions'],optimizer_steps=l.optimizer_steps,
            date_counts=loop['date_counts'],history=loop['history'],files={f'actor_{k:06d}.pt':sha(dest/f'actor_{k:06d}.pt') for k in POINTS}));state='TRAINING_COMPLETE'
    except Stop as ex:state='PAUSED';persist();print(str(ex),flush=True)
    except BaseException as ex:
        state='FAILED';save(dest/'FAILED.json',dict(utc=utc(),error=repr(ex),traceback=traceback.format_exc()))
        try:persist()
        except Exception as second:note(dest/'secondary_errors.jsonl',dict(error=repr(second)))
        raise
    finally:
        w.flush(status=state);save(dest/'JOB_STATUS.json',dict(status=state,cycles=l.cycles,transitions=loop['transitions'],optimizer_steps=l.optimizer_steps,utc=utc()))
        del l;gc.collect()

def evaluate_job(j,policies=POLICIES,deadline=None):
    src=source(j)
    if not (src/'TRAINING_COMPLETE.json').exists():return []
    done=read(src/'TRAINING_COMPLETE.json');p=panel(j['design']).for_arm(j['arm'],j['seed']);rows=[]
    for points in policies:
        check(deadline);dest=path(j,points)
        if (dest/'COMPLETE.json').exists():complete(dest);m=read(dest/'METRICS.json')
        else:
            files=[src/f'actor_{k:06d}.pt' for k in points]
            for f in files:
                if sha(f)!=done['files'][f.name]:raise ValueError('Actor source differs')
            states=[torch.load(f,map_location='cpu',weights_only=False)['actor'] for f in files]
            m=evaluate(p,states,j['arm'],dest,dict(work_order='WO011',job=j,policy=points,actors={f.name:sha(f) for f in files}),deadline=deadline,design=effective_design(j['design']))
        rows.append(dict(design=j['design'],seed=j['seed'],arm=j['arm'],policy='_'.join(map(str,points)),path=dest.relative_to(ROOT).as_posix(),**m))
    return rows
