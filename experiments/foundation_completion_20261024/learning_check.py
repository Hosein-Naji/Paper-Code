"""Fixed-hyperparameter teacher-free learning and real trained-resume check."""
import time,copy,traceback,subprocess,sys,datetime,io
import torch
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
import numpy as np,pandas as pd,psutil
from .common import *
from experiments.foundation_revision_20261024.learning import ContinuingSAC as PrimitiveSAC,Replay as PrimitiveReplay
from experiments.foundation_revision_20261024.contracts import LearningConfig,ContractError,ARMS
from experiments.foundation_revision_20261024.accounting import action_to_holdings
from experiments.foundation_revision_20261024.environment import SignalEnvironment

class ObservedReplay(PrimitiveReplay):
 def sample(self,batch,device):
  # Record indices without consuming the real sampling stream twice.
  clone=np.random.default_rng();clone.bit_generator.state=copy.deepcopy(self.rng.bit_generator.state)
  self.last_indices=clone.integers(0,len(self.rows),size=batch)
  return super().sample(batch,device)

class CompletionSAC(PrimitiveSAC):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs);self.replay=ObservedReplay(self.replay.capacity,self.streams[2]);self.guard_observations=[]
 def checked_step(self,loss,opt,params,name):
  super().checked_step(loss,opt,params,name)
  self.guard_observations.append({'kind':name,'loss':float(loss.detach()),'max_gradient':max(float(p.grad.detach().abs().max()) for p in params if p.grad is not None),'max_parameter':max(float(p.detach().abs().max()) for p in params)})
 def checkpoint(self,env,obs,identity,*,engineering=True):
  s=super().checkpoint(env,obs,identity,engineering=engineering);r=self.replay
  s['replay']={'rows':copy.deepcopy(r.rows),'capacity':r.capacity,'ptr':r.ptr,'rng_state':copy.deepcopy(r.rng.bit_generator.state),'last_indices':getattr(r,'last_indices',None)}
  s['checkpoint_format']='plain_replay/v2';s['completion_schema']=SCHEMA;s['I1']='frozen fitted training model';s['K']='single contiguous test; example only';return s
 def restore(self,s,env,identity,*,allow_engineering=False):
  if s.get('completion_schema')!=SCHEMA or s.get('checkpoint_format')!='plain_replay/v2':raise ContractError('Portable WO005/v2 schema required; older custom-object/WO004/legacy rejected')
  data=s['replay'];r=ObservedReplay(data['capacity'],self.streams[2]);r.rows=copy.deepcopy(data['rows']);r.ptr=data['ptr'];r.rng.bit_generator.state=copy.deepcopy(data['rng_state'])
  if data['last_indices'] is not None:r.last_indices=data['last_indices'].copy()
  adapted={**s,'replay':r};return super().restore(adapted,env,identity,allow_engineering=allow_engineering)

def environment(arm):
 d=OLD/'data/C2004';model=OLD/'hmm/C2004_D2_baseline_seed11';path=pd.read_parquet(model/'filtered_path.parquet');inp=np.load(model/'inputs.npz');tr=path.training.to_numpy();u=pd.read_parquet(d/'daily_risky.parquet').loc[:'2013-12-31'];f=pd.read_parquet(d/'daily_factors.parquet').loc[u.index]
 return SignalEnvironment(u.index,u.to_numpy(),f.risk_free_return.to_numpy(),pd.DatetimeIndex(path.loc[tr,'signal_date']),inp['B'][tr],inp['X'][tr],inp['z'][tr],cutoff='2013-12-31',arm=arm,seed=11,training=True,config=LearningConfig())

def compare_tree(a,b,path='root'):
 if isinstance(a,torch.Tensor):
  if not torch.equal(a,b):raise AssertionError('Resume tensor mismatch: '+path)
 elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b,err_msg=path)
 elif isinstance(a,dict):
  assert a.keys()==b.keys(),path
  for k in a:compare_tree(a[k],b[k],path+'/'+str(k))
 elif isinstance(a,(tuple,list)):
  assert len(a)==len(b),path
  for i,(x,y) in enumerate(zip(a,b)):compare_tree(x,y,path+'/'+str(i))
 elif isinstance(a,PrimitiveReplay):compare_tree(vars(a),vars(b),path+'/replay')
 elif isinstance(a,np.random.Generator):compare_tree(a.bit_generator.state,b.bit_generator.state,path+'/rng')
 else:assert a==b,(path,a,b)

def advance(agent,env,obs):
 action=agent.act(obs);target=action_to_holdings(action);assert abs(target.sum()-1)<1e-12 and target.min()>=0
 nxt,r,t,tr,info=env.step(action);np.testing.assert_allclose(nxt[46:],env.h,atol=3e-8)
 assert not t and info['bootstrap_valid'] and np.isfinite(env.wealth) and env.wealth>0
 agent.replay.add(obs,action,r,nxt,t,tr,bootstrap_valid=info['bootstrap_valid'],status=info['status']);np.testing.assert_array_equal(agent.replay.rows[-1][1],action)
 # Stored critic action is composition+exposure, not fourteen executed weights.
 after=env.reset() if tr else nxt
 return after,{'action':action.copy(),'target':target,'next_observation':nxt.copy(),'reward':r,'truncated':tr,'status':info['status'],'wealth':info['wealth_factor']},info

def worker(arm,attempt):
 dest=OUT/'learning'/f'{attempt:02d}_{arm}';dest.mkdir(parents=True,exist_ok=False);start=time.perf_counter();physical=0;transitions=0;phase='setup';logs=[];peak=0;setup=None;update_s=env_s=0.;agent=None
 try:
  env=environment(arm);obs=env.reset();initial_holdings=env.h.copy();agent=CompletionSAC(11,LearningConfig(),2048,'cpu');initial={n:sha_bytes(b''.join(v.detach().numpy().tobytes() for v in getattr(agent,n).state_dict().values())) for n in ['actor','q1','q2']};identity={'schema':SCHEMA,'arm':arm,'sources':{'input':sha(OLD/'hmm/C2004_D2_baseline_seed11/inputs.npz'),'daily':sha(OLD/'data/C2004/daily_risky.parquet')},'code':code_hashes(),'primitives':{n:sha(ROOT/'experiments/foundation_revision_20261024'/n) for n in ['learning.py','accounting.py','environment.py','contracts.py']}}
  save(dest/'identity.json',identity);setup=time.perf_counter()-start;phase='learning';truncations=0;first_dates=[]
  while agent.updates<200:
   if transitions>=1200:raise RuntimeError('Transition budget exhausted')
   t0=time.perf_counter();obs,record,info=advance(agent,env,obs);env_s+=time.perf_counter()-t0;transitions+=1;truncations+=record['truncated']
   if len(first_dates)<5:first_dates.append(info['signal'])
   if len(agent.replay.rows)>=512:
    t0=time.perf_counter();loss=agent.update();update_s+=time.perf_counter()-t0;physical+=1;logs.append({'update':agent.updates,**loss})
   peak=max(peak,psutil.Process().memory_info().rss)
  assert len(agent.guard_observations)==600 and physical==200
  all_guards=agent.guard_observations
  resume=None
  if arm=='B':
   phase='trained_resume';s=copy.deepcopy(agent.checkpoint(env,obs,identity));torch.save(s,dest/'checkpoint_update200.pt');loaded=torch.load(dest/'checkpoint_update200.pt',map_location='cpu',weights_only=False)
   # Uninterrupted branch uses its original separate env. Reloaded branch starts separately.
   branch=[]
   for j in range(10):
    obs,rec,_=advance(agent,env,obs);transitions+=1;t0=time.perf_counter();loss=agent.update();update_s+=time.perf_counter()-t0;physical+=1;branch.append({'transition':rec,'indices':agent.replay.last_indices.copy(),'loss':loss})
   end=copy.deepcopy(agent.checkpoint(env,obs,identity));clone=CompletionSAC(11,LearningConfig(),2048,'cpu');env2=environment(arm);obs2=clone.restore(loaded,env2,identity,allow_engineering=True)
   for j in range(10):
    obs2,rec2,_=advance(clone,env2,obs2);transitions+=1;t0=time.perf_counter();loss2=clone.update();update_s+=time.perf_counter()-t0;physical+=1;compare_tree(rec2,branch[j]['transition']);compare_tree(clone.replay.last_indices,branch[j]['indices']);compare_tree(loss2,branch[j]['loss'])
   end2=clone.checkpoint(env2,obs2,identity);compare_tree(end,end2)
   rejection={}
   for label,obj,ident,allow in [('legacy',{'schema':'legacy'},identity,True),('WO004', {k:v for k,v in loaded.items() if k!='completion_schema'},identity,True),('identity',loaded,{'wrong':True},True),('engineering_to_scientific',loaded,identity,False)]:
    try:clone.restore(obj,env2,ident,allow_engineering=allow)
    except ContractError:rejection[label]=True
    else:raise AssertionError('Invalid checkpoint accepted')
   torch.save({'branch':branch,'end':end},dest/'expected_resume.pt')
   child=subprocess.run([sys.executable,'-B','-m','experiments.foundation_completion_20261024.resume_process',str(dest)],cwd=ROOT,capture_output=True,text=True,timeout=120)
   (dest/'fresh_process_stdout.log').write_text(child.stdout,encoding='utf-8');(dest/'fresh_process_stderr.log').write_text(child.stderr,encoding='utf-8')
   if child.returncode:raise RuntimeError('Fresh-process resume failed; preserve shared failure')
   cross=read(dest/'FRESH_PROCESS_RESUME.json');physical+=10;transitions+=10;update_s+=cross['update_seconds'];all_guards.extend(clone.guard_observations);all_guards.extend(read(dest/'fresh_process_gradient_guards.json'))
   resume={'checkpoint_update':200,'cycles_per_branch':10,'physical_update_cycles':230,'logical_end_update':210,'all_comparisons_exact':True,'fresh_process_exact':True,'compared':['observations','sampled_actions','executed_targets','replay_batch_indices','losses','actor/critics/targets','temperature','optimizers','replay_rows/pointer/RNG','exploration_rng','env_date/holding_rng','wealth/current_holdings','next_observation'],'max_tolerance':0.,'rejections':rejection}
   save(dest/'RESUME_COMPARISON.json',resume);agent=clone;env=env2;obs=obs2
  assert physical<=250 and transitions<=1200
  pd.DataFrame(logs).to_csv(dest/'learning_updates.csv',index=False);pd.DataFrame(all_guards).to_csv(dest/'gradient_guards.csv',index=False);torch.save(agent.checkpoint(env,obs,identity),dest/'engineering_final.pt')
  memory=psutil.Process().memory_info();result={'arm':arm,'attempt':attempt,'status':'passed','completed_transitions':transitions,'physical_update_cycles':physical,'main_updates':200,'logical_final_updates':agent.updates,'actor_critic_temperature_updates_main':[200,200,200],'initial_network_hashes':initial,'initial_holdings':initial_holdings.tolist(),'initial_signals':first_dates,'random_stream_seeds':agent.streams,'truncations':truncations,'setup_seconds':setup,'update_seconds':update_s,'environment_seconds':env_s,'total_seconds':time.perf_counter()-start,'device':'cpu','sampled_peak_RSS_bytes':peak,'process_peak_working_set_bytes':getattr(memory,'peak_wset',None),'GPU_measurement':'not used; no GPU performance/memory claim','finite_guards':True,'resume':resume,'effective_imports':{'update':agent.update.__module__,'checked_step':agent.checked_step.__module__,'environment':env.__class__.__module__,'actor':agent.actor.__class__.__module__,'replay':agent.replay.__class__.__module__},'engineering_only':True,'reward_or_Sharpe_ranking':False};save(dest/'RESULT.json',result);print(json.dumps(result),flush=True)
 except Exception as e:
  memory=psutil.Process().memory_info();save(dest/'FAILURE.json',{'phase':phase,'error_type':type(e).__name__,'error':str(e),'traceback':traceback.format_exc(),'completed_transitions':transitions,'physical_updates':physical,'agent_updates':agent.updates if agent else 0,'setup_seconds':setup,'update_seconds':update_s,'elapsed_seconds':time.perf_counter()-start,'failure_RSS_bytes':memory.rss,'peak_working_set_bytes':getattr(memory,'peak_wset',None)});raise
def sha_bytes(x):return hashlib.sha256(x).hexdigest()
def run():
 assert read(OUT/'TEST_RESULTS.json')['passed'];registry=OUT/'LEARNING_ATTEMPTS.json';rows=read(registry) if registry.exists() else [];total=sum(r.get('wall_seconds',0) for r in rows)
 passed={r['arm'] for r in rows if r['status']=='passed'}
 for arm in ARMS:
  if arm in passed:continue
  # A new invocation after a failure requires a prospectively logged amendment.
  if rows and rows[-1]['status']!='passed' and not list((OUT/'amendments').glob('learning_repair*.json')):raise RuntimeError('Diagnose shared failure and seal repair amendment first')
  if len(rows)>=10 or total>=2700:break
  n=len(rows)+1;row={'attempt':n,'arm':arm,'seed':11,'status':'started','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'code':code_hashes()};rows.append(row);save(registry,rows);t0=time.perf_counter()
  try:
   p=subprocess.run([sys.executable,'-B','-m',__name__,arm,str(n)],cwd=ROOT,capture_output=True,text=True,timeout=2700-total);(OUT/f'learning_{n:02d}_{arm}_stdout.log').write_text(p.stdout,encoding='utf-8');(OUT/f'learning_{n:02d}_{arm}_stderr.log').write_text(p.stderr,encoding='utf-8');row.update(status='passed' if p.returncode==0 else 'failed',exit_code=p.returncode)
  except subprocess.TimeoutExpired as e:row.update(status='timeout',error=str(e))
  row['wall_seconds']=time.perf_counter()-t0;total+=row['wall_seconds'];save(registry,rows);print(json.dumps(row),flush=True)
  if row['status']!='passed':break
 save(OUT/'LEARNING_BUDGET.json',{'attempts':len(rows),'cumulative_seconds':total,'passed_arms':[r['arm'] for r in rows if r['status']=='passed']})
if __name__=='__main__':worker(sys.argv[1],int(sys.argv[2]))
