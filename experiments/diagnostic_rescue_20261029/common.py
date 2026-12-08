import dataclasses
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
CODE = Path(__file__).parent
OUT = ROOT/'outputs/diagnostic_rescue_20261029'
OLD = ROOT/'outputs/final_study_20261028'
PRE = ROOT/'outputs/final_pre_campaign_20261027'
ARMS = ('B','Bz','BX','BXz','Bp','BXp')
SEEDS = (11,23,47,59,71,83,97,109,127,139)
POINTS = (5000,10000,15000,20000,25000,30000)
POLICIES = tuple((p,) for p in POINTS) + ((10000,15000,20000),(20000,25000,30000))
SHARED = (2,3,4,13,8)
CLEAN = tuple(i for i in range(17) if i not in (6,7,11,12))
BLOCKS = dict(X_trend=(0,1,2,3,4),X_cross_down=(13,8,9,10),X_macro=(14,15,16),X_redundant_vol=(5,6,7,11,12))
STOP = False

class Stop(Exception): pass
class BudgetStop(Stop): pass

def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    return h.hexdigest()
def clean(x):
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if hasattr(x,'tolist'): return clean(x.tolist())
    if isinstance(x,float) and not __import__('math').isfinite(x): return None
    return x
def digest(x): return hashlib.sha256(json.dumps(clean(x),sort_keys=True,separators=(',',':')).encode()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def atomic(p,b):
    p=Path(p).resolve()
    if not (p.is_relative_to(OUT.resolve()) or p.is_relative_to(CODE.resolve())): raise ValueError('WO010 write escaped isolated roots')
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.pending')
    with tmp.open('wb') as f: f.write(b);f.flush();os.fsync(f.fileno())
    from experiments.rl_development_20261024.common import atomic_replace
    atomic_replace(tmp,p)
def save(p,x): atomic(p,json.dumps(clean(x),indent=2,allow_nan=False).encode('utf8'))
def csv(p,frame): atomic(p,frame.to_csv(index=False).encode('utf8'))
def markdown_prose(value):
    """Space count/unit prose while preserving code, paths and field names."""
    import re
    pieces=re.split(r'(```[\s\S]*?```|`[^`\n]+`)',value)
    for i in range(0,len(pieces),2):
        s=pieces[i]
        for a,b in [('Stage1','Stage 1'),('Stage2','Stage 2'),('Stage3','Stage 3'),('5or10','5 or 10'),('half-L2','half L2')]:s=s.replace(a,b)
        s=re.sub(r'(?<=\d)(?=(?:archived|older|feature|frozen|ensembles|paired|positive|negative|jobs|job|seeds|seed|signals|holdings|actors|hours|hour|minutes|minute|seconds|second|cycles|interactions|optimizersteps|SACcycles|weekly|complete|individual|single|bp|or|full|then)\b)', ' ',s)
        s=re.sub(r'\b(at|from|to|AUC|Brier|Bz|BXz|BX|B)(?=\d)',r'\1 ',s)
        s=re.sub(r'(?<=\d)(?=(?:SAC|CPU|GPU|RL)\b)',' ',s)
        s=re.sub(r'\b(Completed|for|seeds|The|unscaled|requested|because|Temperature|dependent|mandatory|least|synchronized|inspected|June|absolute|persistent|on|remains|enforces|chooses|and|with|all|literal|decimal|passed|only)(?=\d|D[1-4])',r'\1 ',s)
        s=re.sub(r'(?<=[A-Za-z])(?=[+−]\d)',' ',s)
        s=re.sub(r'\bis(?=[+−]?\d)','is ',s)
        for a,b in [('SACcycles','SAC cycles'),('optimizersteps','optimizer steps'),('10kbootstrap','10k bootstrap'),('%throughput','% throughput'),('12GiBpool','12 GiB pool'),('aggregate**','aggregate **'),('estimate**','estimate **'),('About**','About **'),('devices[','devices [')]:s=s.replace(a,b)
        s=re.sub(r'(?<=[A-Za-z]),(?=\d)',', ',s)
        s=re.sub(r'(?<=\d)(?=(?:bytes|original|existing|draw|GiB|GB)\b)',' ',s)
        pieces[i]=s
    return ''.join(pieces)
def note(p,x):
    p=Path(p).resolve()
    if not p.is_relative_to(OUT.resolve()): raise ValueError('Log escaped isolated root')
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',encoding='utf8') as f: f.write(json.dumps(clean(x))+'\n');f.flush();os.fsync(f.fileno())
def handler():
    global STOP
    STOP=False
    def stop(*_):
        global STOP
        STOP=True
        print('Stop requested. Waiting for safe saves; do not close this terminal yet.',flush=True)
    signal.signal(signal.SIGINT,stop)
def check(deadline=None):
    if STOP or (OUT/'STOP_REQUEST.json').exists(): raise Stop('Graceful stop requested')
    if deadline is not None and time.time()>=deadline: raise BudgetStop('Absolute 6.5-hour campaign deadline reached')

@dataclasses.dataclass(frozen=True)
class Config:
    design: str='D1'
    device: str='cpu'
    algorithm: str='SAC'
    recipe: str='R0_WO010'
    hidden: tuple=(128,128)
    lr: float=.0003
    gamma: float=.99
    tau: float=.005
    batch_size: int=256
    capacity: int=105000
    warmup: int=5000
    max_cycles: int=30000
    chunk: int=52
    weight_decay: float=0.
    def dictionary(self): return clean(dataclasses.asdict(self))

def code_hashes():
    files=list(CODE.glob('*.py'))+list(CODE.glob('*.ps1'))
    seal=read(OLD/'RUNTIME_SEAL.json')
    files += [ROOT/p for p in seal['code']]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(files))}

def verify_release():
    r=read(OUT/'PREPARATION_RELEASE.json')
    if code_hashes()!=r['code']:raise ValueError('Effective code set/hash differs from qualified release')
    import sys,importlib.metadata
    if Path(sys.executable).resolve()!=Path(r['runtime']['executable']).resolve():raise ValueError('Use the qualified Python executable')
    for name,version in r['runtime']['packages'].items():
        if importlib.metadata.version(name)!=version:raise ValueError('Qualified package version changed: '+name)
    for name,h in r['code'].items():
        if sha(ROOT/name)!=h: raise ValueError('WO010 effective code changed: '+name)
    for name,h in r['inputs'].items():
        if sha(ROOT/name)!=h: raise ValueError('WO010 frozen input changed: '+name)
    return r

def protected_snapshot():
    # Files are read, never touched. Include actors and source financial paths,
    # avoid rehashing multi-GB replay binaries in every worker.
    files=list((ROOT/'experiments/final_study_20261028').rglob('*.py'))
    files += [p for p in OLD.rglob('*') if p.is_file() and 'states' not in p.parts and p.suffix not in ('.zip',)]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}
