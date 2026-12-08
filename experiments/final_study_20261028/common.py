import copy
import dataclasses
import json
import os
import pathlib
import signal
import time
from experiments.rl_calibration_20261026.common import (
    sha, save, read, clean, object_hash, append, utc, QueueLock, atomic_bytes)

ROOT = pathlib.Path(__file__).resolve().parents[2]
CODE = pathlib.Path(__file__).parent
PARENT = ROOT/'outputs/final_pre_campaign_20261027'
OUT = ROOT/'outputs/final_study_20261028'
SCHEMA = 'WO009/v1'
ARMS = ('B','Bz','BX','BXz')
CHECKPOINTS = (0,5000,10000,20000,25000,30000,40000,50000)
CANDIDATES = ((10000,),(25000,),(50000,),(20000,25000,30000),(30000,40000,50000))
STOP = False
SAC_SEEDS = (11,23,47,59,71,83,97,109,127,139)
APPENDIX_SEEDS = (11,23,47,59,71)
ARCHIVE_CHECKPOINTS = (0,10000,17000,20000,25000,30000,33000,41000,50000)
DEPLOYED_POLICY_MEMBERS = (33000,41000,50000)
PARENT_SEAL = 'f7d47a5be7f20624efa79e330c0a6da271bd5a69c7301142c4687fd24ee47b28'
HMM_HASH = 'dda4ceb90ac4434a77cbf8c7689243f296fdc564180524799c50dbb08d68741d'

def immutable_json(path,value):
    if path.exists():
        if read(path)!=clean(value):raise ValueError('Immutable object differs: '+str(path))
    else:save(path,value)

def csv_save(path,frame):
    atomic_bytes(path,frame.to_csv(index=False).encode())

class Interrupted(Exception):
    pass

def install_handler():
    global STOP
    STOP = False
    def handler(*_):
        global STOP
        STOP = True
        print('Stop requested; waiting for a safe checkpoint boundary.', flush=True)
    signal.signal(signal.SIGINT, handler)

def check_stop():
    if STOP:
        raise Interrupted('Graceful user stop')

@dataclasses.dataclass(frozen=True)
class Config:
    algorithm: str = 'SAC'
    recipe: str = 'R0_GPU'
    lr: float = .0003
    device: str = 'cuda:0'
    hidden: tuple = (128,128)
    gamma: float = .99
    tau: float = .005
    batch_size: int = 256
    capacity: int = 105000
    warmup: int = 5000
    max_cycles: int = 50000
    chunk: int = 52
    rollout: int = 1024
    epochs: int = 10
    minibatch: int = 256
    rollouts: int = 54
    engineering: bool = False
    phase: str = 'development'
    checkpoint_counts: tuple = ()
    @property
    def weight_decay(self):
        return 1e-4 if self.recipe == 'R0_L2_GPU' else 0.
    def dictionary(self):
        return clean(dataclasses.asdict(self))
    def __post_init__(self):
        if self.algorithm not in ('SAC','PPO','TD3') or self.recipe not in ('R0_GPU','R0_L2_GPU'):
            raise ValueError('Undeclared algorithm/recipe')
        if self.device != 'cuda:0' and not self.engineering:
            raise ValueError('Production training requires the qualified CUDA device')
        if self.gamma != .99 or self.hidden != (128,128):
            raise ValueError('Scientific contract changed')

def engineering_config(algorithm='SAC',device='cuda:0',**kw):
    return dataclasses.replace(Config(algorithm=algorithm,device=device,engineering=True,
        capacity=96,warmup=8,max_cycles=16,rollout=16,epochs=2,minibatch=8,rollouts=2,
        batch_size=16,chunk=5),**kw)

def development_jobs():
    jobs=[]
    for recipe in ('R0_GPU','R0_L2_GPU'):
        for seed in (47,59,71):
            for arm in ARMS:
                jobs.append(dict(algorithm='SAC',recipe=recipe,lr=.0003,seed=seed,arm=arm))
    for algorithm in ('PPO','TD3'):
        for lr in (.0003,.0001):
            for seed in (47,59):
                for arm in ('B','Bz'):
                    jobs.append(dict(algorithm=algorithm,recipe='R0_GPU',lr=lr,seed=seed,arm=arm))
    for i,j in enumerate(jobs):
        j.update(order=i+1,job_id=f"{j['algorithm']}__{j['recipe']}__lr{j['lr']}__s{j['seed']}__{j['arm']}",status='NOT_RUN')
    return jobs

class Work:
    """Reserve before physical work. Crash leases remain charged. No retry reset."""
    def __init__(self,path,key,engineering=False):
        self.path=path;self.key=key;self.engineering=engineering
        self.state=read(path) if path.exists() else {'schema':SCHEMA,'sessions':[]}
        if engineering and len(self.state['sessions'])>=30:
            raise RuntimeError('30 preflight attempts exhausted')
        self.row={'key':key,'utc':utc(),'status':'ACTIVE','seconds':0.,'transitions':0,'optimizer_steps':0}
        self.state['sessions'].append(self.row)
        self.start=time.perf_counter();self.t=0;self.o=0;self.wall_reserved=0.;self.closed=False
        self.wall()
    def totals(self,field):
        return sum(s[field] for s in self.state['sessions'])
    def wall(self):
        elapsed=time.perf_counter()-self.start
        if elapsed+3 < self.wall_reserved:return
        other=self.totals('seconds')-self.row['seconds']
        if self.engineering and other+elapsed>=2700:raise RuntimeError('45 minute engineering ceiling')
        self.wall_reserved=elapsed+10
        self.row['seconds']=self.wall_reserved;save(self.path,self.state)
    def before(self,transitions=0,optimizers=0):
        self.wall()
        if self.engineering:
            if self.t+transitions>1500 or self.o+optimizers>600:raise RuntimeError('Per-attempt preflight cap')
            if self.totals('transitions')+transitions>24000 or self.totals('optimizer_steps')+optimizers>6000:
                raise RuntimeError('Global preflight cap')
        # Small reservations avoid per-cycle IO; overcharge survives hard exit.
        if self.t+transitions>self.row['transitions'] or self.o+optimizers>self.row['optimizer_steps']:
            self.row['transitions']=min(1500 if self.engineering else 10**12,self.t+transitions+15)
            self.row['optimizer_steps']=min(600 if self.engineering else 10**12,self.o+optimizers+15)
            if self.engineering:
                for field,cap in [('transitions',24000),('optimizer_steps',6000)]:
                    self.row[field]=min(self.row[field],cap-(self.totals(field)-self.row[field]))
            save(self.path,self.state)
        self.t+=transitions;self.o+=optimizers
    def close(self,status):
        if self.closed:return
        self.row.update(status=status,seconds=time.perf_counter()-self.start,transitions=self.t,optimizer_steps=self.o)
        save(self.path,self.state);self.closed=True

class EngineeringMeter:
    """WO009 cumulative cap, including all failures/repeats; synthetic only."""
    def __init__(self,name):
        self.path=OUT/'qualification/WORK.json';self.path.parent.mkdir(exist_ok=True)
        self.name=name;self.start=time.perf_counter();self.t=self.o=0
        state=read(self.path) if self.path.exists() else {'sessions':[]}
        self.index=len(state['sessions']);state['sessions'].append(dict(name=name,status='ACTIVE',weekly_transitions=0,daily_ledger_steps=0,optimizer_steps=0,seconds=10.))
        save(self.path,state);self.wall()
    def wall(self):
        state=read(self.path);row=state['sessions'][self.index];elapsed=time.perf_counter()-self.start
        if sum(s['seconds'] for i,s in enumerate(state['sessions']) if i!=self.index)+elapsed+1>900:raise RuntimeError('WO009900-second active engineering cap')
        row['seconds']=elapsed+5;save(self.path,state)
    def before(self,transitions=0,optimizers=0,daily=0):
        self.wall();state=read(self.path)
        if sum(s['weekly_transitions']+s['daily_ledger_steps'] for s in state['sessions'])+transitions+daily>200:raise RuntimeError('WO009200 synthetic transition cap')
        if sum(s['optimizer_steps'] for s in state['sessions'])+optimizers>600:raise RuntimeError('WO009600 actual optimizer cap')
        row=state['sessions'][self.index];row['weekly_transitions']+=transitions;row['daily_ledger_steps']+=daily;row['optimizer_steps']+=optimizers
        save(self.path,state);self.t+=transitions;self.o+=optimizers
    def close(self,status):
        state=read(self.path);state['sessions'][self.index].update(status=status,seconds=time.perf_counter()-self.start);save(self.path,state)

def protected_hashes():
    files={p for d in ('experiments/rl_calibration_20261026','experiments/rl_development_20261024',
        'outputs/rl_calibration_20261026','outputs/rl_development_20261024','revision_roadmap')
        for p in (ROOT/d).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}
