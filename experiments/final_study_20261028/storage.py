import os
import time
import uuid
import torch
from .common import *
from .algorithms import cpu_tree
from experiments.rl_development_20261024.common import atomic_replace

def atomic_torch(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.pending')
    with tmp.open('wb') as f:
        torch.save(obj,f);f.flush();os.fsync(f.fileno())
    atomic_replace(tmp,path)

def commit(dest,identity,learner,env,obs,loop,*,fault=False):
    folder=dest/'states';folder.mkdir(parents=True,exist_ok=True)
    old=read(dest/'LATEST.json') if (dest/'LATEST.json').exists() else None
    file=folder/(uuid.uuid4().hex+'.pt')
    atomic_torch(file,dict(schema=SCHEMA,identity=identity,learner=learner.state(),env=env.state(),obs=obs.copy(),loop=loop))
    cur=dict(path=file.relative_to(dest).as_posix(),sha256=sha(file),identity_hash=object_hash(identity),
             transitions=loop['transitions'],cycles=learner.cycles,optimizer_steps=learner.optimizer_steps)
    if fault:raise Interrupted('Injected after new immutable state, before pointer')
    history=old.get('history',[{k:v for k,v in old.items() if k!='history'}]) if old else []
    save(dest/'LATEST.json',{**cur,'history':[cur]+history[:1]})
    save(dest/'JOB_STATUS.json',dict(status='SAVED',**{k:cur[k] for k in ('transitions','cycles','optimizer_steps')}))
    keep={x['path'] for x in [cur]+history[:1]}
    for prior in history:
        path=(dest/prior['path']).resolve()
        if prior['path'] not in keep and path.is_relative_to(folder.resolve()) and path.exists():
            append(dest/'superseded.jsonl',prior)
            try:path.unlink()
            except OSError as e:append(dest/'cleanup_errors.jsonl',dict(path=str(path),error=repr(e)))

def restore(dest,identity,learner,env):
    pointer=read(dest/'LATEST.json');path=(dest/pointer['path']).resolve()
    if not path.is_relative_to((dest/'states').resolve()) or sha(path)!=pointer['sha256'] or pointer['identity_hash']!=object_hash(identity):raise ValueError('Checkpoint pointer/hash/identity mismatch')
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state['schema']!=SCHEMA or state['identity']!=identity:raise ValueError('Wrong checkpoint schema/identity')
    learner.restore(state['learner']);env.restore(state['env'])
    return state['obs'].copy(),state['loop']

def actor_save(dest,learner,point,identity):
    file=dest/f'actor_{point:06d}.pt'
    payload=dict(schema=SCHEMA,identity=identity,point=point,actor=cpu_tree(learner.actor.state_dict()))
    if file.exists():
        prior=torch.load(file,map_location='cpu',weights_only=False)
        if prior.get('schema')!=SCHEMA or prior.get('point')!=point or prior['identity']!=identity or set(prior['actor'])!=set(payload['actor']) or any(not torch.equal(v,prior['actor'][k]) for k,v in payload['actor'].items()):raise ValueError('Immutable actor differs')
    else:atomic_torch(file,payload)
    return file

def verify_complete(dest):
    meta=read(dest/'COMPLETE.json')
    for p,digest in meta['files'].items():
        path=(dest/p).resolve()
        if not path.is_relative_to(dest.resolve()) or sha(path)!=digest:raise ValueError('Completed artifact damaged: '+p)
    return meta

def save_progress(dest,payload):
    folder=dest/'progress_states';folder.mkdir(exist_ok=True)
    path=folder/(uuid.uuid4().hex+'.pt');atomic_torch(path,payload)
    pointer=dest/'PROGRESS.json';old=read(pointer) if pointer.exists() else None
    row=dict(path=path.relative_to(dest).as_posix(),sha256=sha(path),identity_hash=object_hash(payload['identity']))
    history=old.get('history',[{k:v for k,v in old.items() if k!='history'}]) if old else []
    save(pointer,dict(**row,history=[row]+history[:1]))
    for item in history[1:]:
        prior=(dest/item['path']).resolve()
        if prior.is_relative_to(folder.resolve()) and prior.exists():
            try:prior.unlink()
            except OSError as e:append(dest/'cleanup_errors.jsonl',dict(path=str(prior),error=repr(e)))

def load_progress(dest,identity):
    pointer=read(dest/'PROGRESS.json');path=(dest/pointer['path']).resolve()
    if not path.is_relative_to((dest/'progress_states').resolve()) or sha(path)!=pointer['sha256'] or pointer['identity_hash']!=object_hash(identity):
        raise ValueError('Partial evaluation hash/path/identity mismatch')
    s=torch.load(path,map_location='cpu',weights_only=False)
    if s['identity']!=identity:raise ValueError('Partial evaluation identity differs')
    return s

def complete_path(dest,identity,names):
    immutable_json(dest/'COMPLETE.json',dict(identity=identity,files={name:sha(dest/name) for name in names}))
