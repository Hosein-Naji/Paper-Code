import pathlib,os,json,hashlib,datetime,dataclasses,time,signal
ROOT=pathlib.Path(__file__).resolve().parents[2]
CODE=pathlib.Path(__file__).parent
OUT=ROOT/'outputs/rl_development_20261024'
F4=ROOT/'outputs/foundation_revision_20261024'
F5=ROOT/'outputs/foundation_completion_20261024'
MODEL=F5/'regime/MAP05/C2004_D2_baseline_seed11'
SCHEMA='WO006_development/v1'
ARMS=('B','Bz','BX','BXz')
RECIPES=('RANDOM','COMMON_TEACHER')
SEEDS=(11,23)
CHECKPOINTS=(0,5000,10000,25000,50000)
STOP=False
class Interrupted(Exception):pass
class BudgetExceeded(Exception):pass
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def object_hash(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def clean(x):
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(tuple,list)):return [clean(v) for v in x]
 if hasattr(x,'tolist'):return clean(x.tolist())
 if isinstance(x,float):
  import math
  return x if math.isfinite(x) else None
 return x
def atomic_replace(source,target):
 """Retry only Windows access/sharing/lock errors; never weaken atomicity.

 Ten replace attempts, at most4.575s requested backoff. The completed pending
 file and prior commit are retained if access stays blocked. No learning is
 retried and no budget, permission, destination or file contents are reset.
 """
 delays=(.025,.05,.1,.2,.4,.8,1.,1.,1.)
 for attempt in range(len(delays)+1):
  try:
   os.replace(source,target)
   if attempt:print(f'Atomic save recovered after {attempt} Windows file-access retries: {pathlib.Path(target).name}',flush=True)
   return
  except OSError as error:
   if os.name!='nt' or getattr(error,'winerror',None) not in (5,32,33):raise
   if attempt==len(delays):
    error.add_note('Bounded Windows atomic-replace retries exhausted; previous commit and pending file retained. Stop for diagnosis; no training retry.')
    raise
   if attempt==0:print(f'Windows temporarily denied atomic replacement of {pathlib.Path(target).name}; retrying file operation only (maximum 4.575s backoff).',flush=True)
   time.sleep(delays[attempt])

def atomic_bytes(p,body,*,interrupt_before_replace=False):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.pending')
 with tmp.open('wb') as f:f.write(body);f.flush();os.fsync(f.fileno())
 if interrupt_before_replace:raise Interrupted('Injected interrupted atomic write; old committed file remains valid')
 atomic_replace(tmp,p)
def save(p,x):atomic_bytes(p,json.dumps(clean(x),indent=2,allow_nan=False).encode())
def read(p):return json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
def append_jsonl(p,x):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a',encoding='utf-8') as f:f.write(json.dumps(clean(x),allow_nan=False)+'\n');f.flush()
def code_hashes():
 files=list(CODE.glob('*.py'))+list(CODE.glob('*.ps1'))
 for directory,names in [('experiments/foundation_revision_20261024',['accounting.py','contracts.py','environment.py','learning.py']),('experiments/foundation_completion_20261024',['hmm.py','conventional.py']),('experiments/final_rl_bakeoff',['sac_runtime.py'])]:files.extend(ROOT/directory/n for n in names)
 return {str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in files}
@dataclasses.dataclass(frozen=True)
class Config:
 gamma:float=.99
 actor_lr:float=.0003
 critic_lr:float=.0003
 alpha_lr:float=.00003
 tau:float=.005
 init_alpha:float=.001
 target_entropy:float=-20.
 hidden:tuple=(128,128)
 batch_size:int=256
 capacity:int=105000
 warmup:int=5000
 max_updates:int=50000
 chunk:int=52
 reward_multiplier:float=1.
 device:str='cpu'
 teacher_epochs:int=800
 teacher_patience:int=40
 def __post_init__(self):
  if not 0<self.gamma<1 or self.device!='cpu' or self.max_updates>50000 or self.reward_multiplier!=1:raise ValueError('WO006 fixed discounted CPU development contract')
 def dictionary(self):return clean(dataclasses.asdict(self))
def engineering_config():return Config(capacity=2048,warmup=256,max_updates=100,teacher_epochs=160,teacher_patience=40)
def job_id(recipe,seed,arm):return f'{recipe}__seed{seed}__{arm}'
def jobs():return [{'job_id':job_id(r,s,a),'recipe':r,'seed':s,'arm':a,'max_updates':50000,'checkpoints':list(CHECKPOINTS),'status':'NOT_RUN'} for r in RECIPES for s in SEEDS for a in ARMS]
def install_stop_handler():
 global STOP
 STOP=False
 def handler(signum,frame):
  global STOP
  STOP=True;print('\nStop requested. Finishing the current atomic operation and saving a resumable state…',flush=True)
 signal.signal(signal.SIGINT,handler)
def check_stop():
 if STOP:raise Interrupted('User requested graceful stop')
class Budget:
 """Persistent conservative leases survive abrupt process loss.

 Reserve wall time in30s blocks and updates in100-cycle blocks BEFORE work.
 Normal closure refunds unused reservation; abrupt loss retains it as an upper
 bound, so replayed/lost work never resets physical or active-wall budgets.
 """
 def __init__(self,path,key,*,total_limit=43200,job_limit=5400):
  self.path=pathlib.Path(path);self.key=key;self.total_limit=total_limit;self.job_limit=job_limit;self.state=read(path) if self.path.exists() else {'jobs':{},'sessions':[]};self.start=time.perf_counter();self.base=self.state['jobs'].get(key,{'charged_seconds':0.,'physical_updates_upper':0,'physical_transitions_upper':0}).copy();self.elapsed_charged=0.;self.updates=0;self.transitions=0;self.reserve_updates=0;self.reserve_transitions=0;self.session={'key':key,'utc':utc(),'base':self.base.copy(),'status':'active'};self.state['sessions'].append(self.session);self.wall(0)
 def _store(self):
  self.state['jobs'][self.key]={'charged_seconds':self.base['charged_seconds']+self.elapsed_charged,'physical_updates_upper':self.base['physical_updates_upper']+self.reserve_updates,'physical_transitions_upper':self.base['physical_transitions_upper']+self.reserve_transitions};save(self.path,self.state)
 def wall(self,reserve=30.):
  elapsed=time.perf_counter()-self.start;wanted=max(self.elapsed_charged,elapsed+reserve);other=sum(v['charged_seconds'] for k,v in self.state['jobs'].items() if k!=self.key)
  if self.base['charged_seconds']+wanted>self.job_limit or other+self.base['charged_seconds']+wanted>self.total_limit:raise BudgetExceeded('Persistent active time ceiling; no automatic extension')
  self.elapsed_charged=wanted;self._store()
 def before(self,*,updates=0,transitions=0):
  if time.perf_counter()-self.start+5>self.elapsed_charged:self.wall()
  changed=False
  if self.updates+updates>self.reserve_updates:self.reserve_updates=max(self.updates+updates,self.reserve_updates+100);changed=True
  if self.transitions+transitions>self.reserve_transitions:self.reserve_transitions=max(self.transitions+transitions,self.reserve_transitions+100);changed=True
  # Persist reservation BEFORE mutation; counters count a cycle even if it fails.
  if changed:self._store()
  self.updates+=updates;self.transitions+=transitions
 def close(self,status):
  self.elapsed_charged=time.perf_counter()-self.start;self.reserve_updates=self.updates;self.reserve_transitions=self.transitions;self.session.update(status=status,actual_seconds=self.elapsed_charged,physical_updates=self.updates,physical_transitions=self.transitions);self._store()
class QueueLock:
 def __init__(self,path):self.path=pathlib.Path(path)
 def __enter__(self):
  import psutil
  if self.path.exists():
   old=read(self.path)
   try:alive=psutil.Process(old['pid']).create_time()==old['created']
   except psutil.Error:alive=False
   if alive:raise RuntimeError('This queue is already running; no concurrent pilot')
   append_jsonl(self.path.with_suffix('.history.jsonl'),{'stale_lock':old,'removed_utc':utc()});self.path.unlink()
  self.path.parent.mkdir(parents=True,exist_ok=True)
  with self.path.open('x',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'created':psutil.Process().create_time(),'utc':utc()},f)
  return self
 def __exit__(self,*args):self.path.unlink(missing_ok=True)
