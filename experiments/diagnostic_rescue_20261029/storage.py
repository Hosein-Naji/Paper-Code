import os
import uuid
import torch
from .common import *
from experiments.final_pre_campaign_20261027.algorithms import cpu_tree

def atomic_torch(path,value):
    path=Path(path).resolve()
    if not path.is_relative_to(OUT.resolve()): raise ValueError('Tensor save outside isolated root')
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.pending')
    with tmp.open('wb') as f: torch.save(value,f);f.flush();os.fsync(f.fileno())
    from experiments.rl_development_20261024.common import atomic_replace
    atomic_replace(tmp,path)

def commit_pointer(dest,name,identity,payload):
    dest=Path(dest);p=dest/'states'/f'{uuid.uuid4().hex}.pt'
    atomic_torch(p,dict(identity=identity,payload=payload))
    prior=read(dest/name) if (dest/name).exists() else None
    cur=dict(file=p.relative_to(dest).as_posix(),sha256=sha(p),identity=digest(identity))
    old=prior.get('history',[]) if prior else []
    save(dest/name,dict(**cur,history=[cur]+old[:1]))
    # Keep current and preceding committed state; remove only own superseded
    # recovery files after the new pointer is durable. No source deletion.
    for row in old[1:]:
        f=(dest/row['file']).resolve()
        if f.is_relative_to((dest/'states').resolve()) and f.exists():
            try: f.unlink()
            except OSError as e: note(dest/'cleanup_errors.jsonl',dict(file=str(f),error=repr(e)))

def load_pointer(dest,name,identity):
    r=read(Path(dest)/name);p=(Path(dest)/r['file']).resolve()
    if not p.is_relative_to((Path(dest)/'states').resolve()) or sha(p)!=r['sha256'] or digest(identity)!=r['identity']:
        raise ValueError('Recovery pointer/hash/identity mismatch')
    s=torch.load(p,map_location='cpu',weights_only=False)
    if s['identity']!=clean(identity): raise ValueError('Recovery payload identity mismatch')
    return s['payload']

def save_actor(dest,learner,point,identity):
    p=Path(dest)/f'actor_{point:06d}.pt';state=cpu_tree(learner.actor.state_dict())
    if p.exists():
        r=torch.load(p,map_location='cpu',weights_only=False)
        if r['identity']!=identity or any(not torch.equal(r['actor'][k],v) for k,v in state.items()): raise ValueError('Immutable actor differs after recovery')
    else: atomic_torch(p,dict(identity=identity,point=point,actor=state))
    return p
