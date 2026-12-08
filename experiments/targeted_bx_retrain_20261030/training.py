import gc
import time
import traceback
import torch
import numpy as np
from . import common
from .common import *
from .data import MaskedPanel,identity
from .resources import Resources
from experiments.final_study_20261028.algorithms import Learner
from experiments.final_study_20261028.runner import train_operation,new_loop
from experiments.final_study_20261028.storage import commit,restore,actor_save,verify_complete,complete_path

class Work:
    """Isolated per-job physical ledger; unfinished crash reservations remain charged."""
    def __init__(self,path):
        self.path=path; self.state=read(path) if path.exists() else dict(sessions=[])
        self.start=time.time(); self.t=self.o=0; self.last=0.
        self.row=dict(start_utc=utc(),status='ACTIVE',seconds=0.,transitions=0,optimizer_steps=0)
        self.state['sessions'].append(self.row); self.flush()
    def wall(self):
        if time.time()-self.last>=10: self.flush()
    def before(self,transitions=0,optimizers=0):
        self.t+=transitions; self.o+=optimizers
        if self.t>self.row['transitions'] or self.o>self.row['optimizer_steps']: self.flush()
        self.wall()
    def flush(self,status=None):
        self.row.update(seconds=time.time()-self.start+(0 if status else 10),
                        transitions=self.t+(0 if status else 1000),optimizer_steps=self.o+(0 if status else 3000))
        if status:self.row['status']=status
        save(self.path,self.state);self.last=time.time()

def train(j,p,device):
    dest=folder(j);dest.mkdir(parents=True,exist_ok=True)
    c=Config(device=device); ident=identity(j,c,p)
    if (dest/'COMPLETE.json').exists():
        if verify_complete(dest)['identity']!=ident:raise ValueError('Completed job identity changed')
        return
    if (dest/'FAILED.json').exists():raise RuntimeError('Preserved failure requires diagnosis: '+j['job_id'])
    if (dest/'TRAINING_MANIFEST.json').exists():
        for n,h in read(dest/'TRAINING_MANIFEST.json')['files'].items():
            if sha(dest/n)!=h:raise ValueError('Training manifest changed')
        if read(dest/'TRAINING_COMPLETE.json')['identity']!=ident:raise ValueError('Training identity changed')
        return
    l=Learner(j['seed'],c); e=p.environment(j['arm'],j['seed'],c.chunk); o=e.reset(); loop=new_loop()
    if (dest/'LATEST.json').exists():o,loop=restore(dest,ident,l,e)
    immutable(dest/'IDENTITY.json',ident)
    w=Work(dest/'WORK.json');res=Resources(dest/'telemetry.jsonl');last=time.time();state='RUNNING'
    def persist():
        commit(dest,ident,l,e,o,loop);w.flush()
    def snapshot():
        if l.cycles in POINTS and l.cycles not in loop['snapshots']:
            actor_save(dest,l,l.cycles,ident);loop['snapshots'].append(l.cycles)
    try:
        while l.cycles<c.max_cycles:
            check();res.tick(persist)
            o,_=train_operation(l,e,o,loop,w);snapshot()
            if time.time()-last>=60:
                persist();last=time.time()
                print(__import__('json').dumps(dict(job=j['job_id'],cycles=l.cycles,transitions=loop['transitions'],target_cycles=50000)),flush=True)
        snapshot();persist()
        assert l.cycles==50000 and loop['transitions']==55000 and l.optimizer_steps==150000 and l.actor_steps==50000
        assert loop['snapshots']==list(POINTS)
        save(dest/'TRAINING_COMPLETE.json',dict(identity=ident,cycles=l.cycles,transitions=loop['transitions'],optimizer_steps=l.optimizer_steps,
            actor_steps=l.actor_steps,date_counts=loop['date_counts'],history=loop['history'],timing=loop['timing']))
        immutable(dest/'TRAINING_MANIFEST.json',dict(identity=ident,files={n:sha(dest/n) for n in
            ['IDENTITY.json','TRAINING_COMPLETE.json']+[f'actor_{k:06d}.pt' for k in POINTS]}))
        state='TRAINING_COMPLETE'
    except Stop:
        state='PAUSED';persist();raise
    except BaseException as ex:
        state='FAILED';save(dest/'FAILED.json',dict(error=repr(ex),traceback=traceback.format_exc(),utc=utc()))
        try:persist()
        except Exception as second:append(dest/'secondary_errors.jsonl',dict(error=repr(second)))
        raise
    finally:
        w.flush(state);save(dest/'JOB_STATUS.json',dict(status=state,cycles=l.cycles,transitions=loop['transitions'],optimizer_steps=l.optimizer_steps,utc=utc()))
        del l;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()

def worker(seed,device,deadline):
    handler(); common.DEADLINE=deadline;verify()
    if backend(seed)!=device:raise ValueError('Fixed pair backend cannot migrate on resume')
    p=MaskedPanel()
    from .evaluation import evaluate_job
    for j in [j for j in jobs() if j['seed']==seed]:
        check()
        with QueueLock(folder(j)/'JOB.lock'):
            train(j,p,device)
            check();evaluate_job(j)
