import copy,time,traceback,os
import torch
import numpy as np,pandas as pd,psutil
from . import common
from .common import *
from .data import Panel
from .agent import Agent,checkpoint,load_checkpoint,atomic_torch,tensor_hash
from .teacher import fit_teacher,actor_diagnostics,clone_inputs
from .evaluate import evaluate,benchmarks
from .prepare import verify_seal
PURPOSE='user_pilot_development'
def make_identity(panel,job,config,purpose,teacher_hash=None):
 return {'schema':SCHEMA,'purpose':purpose,'job_id':job['job_id'],'recipe':job['recipe'],'seed':job['seed'],'arm':job['arm'],'config':config.dictionary(),'data_signature':panel.signature,'estimator':'log Student-t two-state MAP+.5; seed11; support gate passed','model_sha256':sha(MODEL/'model.npz'),'representation':'filtered_high training-normalized; I1 frozen learned objects','fit_cutoff':'2013-12-31','validation':'2014-01-01..2018-12-31','holdings_contract':'current13+risky cash at46:60; composition+exposure critic action','initialization':{'fresh_seed':job['seed'],'teacher_sha256':teacher_hash,'neutral_extra_columns':'17:46 trainable zeros'},'runtime_seal':sha(OUT/'RUNTIME_SEAL.json')}
def transition(agent,env,obs):
 action=agent.act(obs);signal=str(env.signals[env.ptr].date());nxt,reward,term,trunc,info=env.step(action)
 if term:raise RuntimeError('Economic termination preserved as a failed path; no discarded catastrophic sample')
 np.testing.assert_allclose(nxt[46:],env.h,atol=3e-8);agent.replay.add(obs,action,reward,nxt,term,trunc,info['bootstrap_valid']);after=env.reset() if trunc else nxt
 return after,{'signal':signal,'reward':reward,'truncated':trunc,'action':action.copy(),'next_obs':nxt.copy(),'wealth_factor':info['wealth_factor']}
def new_loop():return {'transitions':0,'chunk_resets':0,'date_counts':{},'history':[],'coverage':{},'timing':{'environment':0.,'learning':0.,'checkpoint':0.,'evaluation':0.,'setup':0.},'last_action':None,'last_stats':{},'samples_since_log':[],'eval_done':[]}
def record_transition(loop,rec):
 loop['transitions']+=1;loop['chunk_resets']+=int(rec['truncated']);loop['date_counts'][rec['signal']]=loop['date_counts'].get(rec['signal'],0)+1;loop['last_action']=rec['action'].copy()
def commit_latest(dest,identity,agent,env,obs,loop,purpose):
 dest=pathlib.Path(dest);folder=dest/'states';folder.mkdir(parents=True,exist_ok=True);serial=len(list(folder.glob('*.pt')))+1;file=folder/f'state_{serial:06d}_u{agent.updates:06d}.pt';digest=checkpoint(file,identity,agent,env,obs,loop,purpose);save(dest/'LATEST.json',{'path':str(file.relative_to(dest)).replace('\\','/'),'sha256':digest,'updates':agent.updates,'transitions':loop['transitions'],'identity_hash':object_hash(identity)})
 # Keep the two latest FULL states; discarded bulky states are superseded resume
 # files, never scientific checkpoint actors/diagnostics. Do not recursively move.
 older=sorted(folder.glob('*.pt'))[:-2]
 for p in older:
  append_jsonl(dest/'superseded_resume_states.jsonl',{'path':p.name,'sha256':sha(p),'superseded_utc':utc()});p.unlink()
def load_latest(dest,identity,agent,env,purpose):
 pointer=read(dest/'LATEST.json');file=dest/pointer['path']
 if sha(file)!=pointer['sha256'] or pointer['identity_hash']!=object_hash(identity):raise ValueError('Latest committed state integrity failure')
 return load_checkpoint(file,identity,agent,env,purpose)
def verify_complete(dest):
 meta=read(dest/'COMPLETE.json')
 for file,digest in meta['files'].items():
  if sha(dest/file)!=digest:raise ValueError('Completed job hash mismatch: '+file)
 return meta
def actor_checkpoint(dest,identity,agent,number,purpose=PURPOSE):
 p=dest/f'actor_{number:06d}.pt'
 if p.exists():
  old=torch.load(p,map_location='cpu',weights_only=False)
  if old['identity']!=identity or old['actor_hash']!=tensor_hash(agent.actor.state_dict()):raise ValueError('Existing prespecified actor checkpoint mismatch')
 else:atomic_torch(p,{'schema':SCHEMA,'purpose':purpose,'identity':identity,'updates':number,'actor':copy.deepcopy(agent.actor.state_dict()),'actor_hash':tensor_hash(agent.actor.state_dict()),'engineering_only':purpose!=PURPOSE})
 return p
def evaluate_checkpoint(panel,job,agent,dest,number,loop,budget,purpose=PURPOSE):
 folder=dest/'validation'/f'update_{number:06d}';done=folder/'COMPLETE.json'
 if done.exists():verify_complete(folder);return
 start=time.perf_counter();evaluate(panel,agent.actor.state_dict(),job['arm'],dest=folder,budget=budget,full=purpose==PURPOSE)
 from .verification import verify_daily_metrics
 save(folder/'INDEPENDENT_METRICS.json',verify_daily_metrics(folder/'daily_path.parquet',folder/'METRICS.json',panel.u.index));save(folder/'COMPLETE.json',{'files':{str(p.relative_to(folder)).replace('\\','/'):sha(p) for p in folder.rglob('*') if p.is_file() and p.name!='COMPLETE.json'},'checkpoint_update':number,'fixed_objects':True,'purpose':purpose});loop['timing']['evaluation']+=time.perf_counter()-start
 if number not in loop['eval_done']:loop['eval_done'].append(number)
def job_run(panel,job,config,teacher_state,teacher_hash,budget,resume,*,purpose=PURPOSE,base=None):
 if purpose==PURPOSE and config.dictionary()!=Config().dictionary():raise ValueError('Substantive pilot fixed configuration required')
 if purpose!=PURPOSE and (base is None or config.max_updates>300):raise ValueError('Explicit isolated engineering destination and <=300cycles required')
 dest=(pathlib.Path(base) if base else OUT/'pilot/jobs')/job['job_id'];dest.mkdir(parents=True,exist_ok=True);identity=make_identity(panel,job,config,purpose,teacher_hash);points=CHECKPOINTS if purpose==PURPOSE else (0,config.max_updates)
 if (dest/'COMPLETE.json').exists():
  meta=verify_complete(dest)
  if meta['identity']!=identity:raise ValueError('Completed identity differs')
  print('Verified/skipped completed',job['job_id'],flush=True);return 'complete'
 if (dest/'FAILED.json').exists():raise RuntimeError('Failed job requires diagnosis/amendment; automatic retry forbidden')
 if (dest/'JOB_STATUS.json').exists() and not resume:raise RuntimeError('Incomplete job exists; use resume, never overwrite/restart')
 t0=time.perf_counter();agent=Agent(job['seed'],config,teacher_state);env=panel.environment(job['arm'],job['seed'],config.chunk);obs=env.reset();loop=new_loop();loop['timing']['setup']=time.perf_counter()-t0
 if resume and (dest/'LATEST.json').exists():obs,loop=load_latest(dest,identity,agent,env,purpose)
 elif any(dest.glob('actor_*.pt')):raise ValueError('Orphan job evidence without a committed resume state; manual diagnosis required')
 if resume and (dest/'training_diagnostics.csv').exists():
  archive=dest/'interruption_history';archive.mkdir(exist_ok=True);serial=len(list(archive.glob('*.csv')))+1;atomic_bytes(archive/f'pre_resume_{serial:03d}.csv',(dest/'training_diagnostics.csv').read_bytes())
 save(dest/'IDENTITY.json',identity);save(dest/'JOB_STATUS.json',{'status':'RUNNING','updates':agent.updates,'transitions':loop['transitions'],'identity':identity})
 initial_due=agent.updates==0 and not (dest/'actor_000000.pt').exists()
 try:
  if initial_due:
   actor_checkpoint(dest,identity,agent,0,purpose);commit_latest(dest,identity,agent,env,obs,loop,purpose)
  # Evaluation due at restored checkpoint is completed before any next update.
  if agent.updates in points:evaluate_checkpoint(panel,job,agent,dest,agent.updates,loop,budget,purpose);commit_latest(dest,identity,agent,env,obs,loop,purpose)
  last_commit=time.perf_counter()
  while agent.updates<config.max_updates:
   check_stop();budget.before(transitions=1);start=time.perf_counter();obs,rec=transition(agent,env,obs);loop['timing']['environment']+=time.perf_counter()-start;record_transition(loop,rec)
   if loop['transitions']>config.warmup:
    budget.before(updates=1);start=time.perf_counter();stats=agent.update();loop['timing']['learning']+=time.perf_counter()-start;loop['last_stats']=stats;loop['samples_since_log'].append(stats)
    if agent.updates%100==0:
     group=loop['samples_since_log'];row={k:float(np.mean([s[k] for s in group])) for k in group[0]};row.update(update=agent.updates,transitions=loop['transitions'],unique_signal_dates=len(loop['date_counts']),chunk_resets=loop['chunk_resets'],RSS_bytes=psutil.Process().memory_info().rss);loop['history'].append(row);loop['samples_since_log']=[];pd.DataFrame(loop['history']).to_csv(dest/'training_diagnostics.csv',index=False)
    if agent.updates%1000==0:
     print(f"{job['job_id']} updates {agent.updates:,}/{config.max_updates:,}; transitions {loop['transitions']:,}; alpha {stats['alpha']:.5g}; RSS {psutil.Process().memory_info().rss/1048576:.0f}MiB",flush=True)
    if agent.updates in points:
     actor_checkpoint(dest,identity,agent,agent.updates,purpose);commit_latest(dest,identity,agent,env,obs,loop,purpose);evaluate_checkpoint(panel,job,agent,dest,agent.updates,loop,budget,purpose)
   if (agent.updates and agent.updates%1000==0) or time.perf_counter()-last_commit>=60:
    start=time.perf_counter();commit_latest(dest,identity,agent,env,obs,loop,purpose);loop['timing']['checkpoint']+=time.perf_counter()-start;last_commit=time.perf_counter();save(dest/'JOB_STATUS.json',{'status':'RUNNING','updates':agent.updates,'transitions':loop['transitions'],'logical_update_cap':config.max_updates})
  commit_latest(dest,identity,agent,env,obs,loop,purpose);inputs,dates=clone_inputs(panel);save(dest/'FINAL_ACTION_DIAGNOSTICS.json',actor_diagnostics(agent.actor,inputs[:300],read(OUT/'TEACHER_EXPERT.json')['finite_target_portfolio']));save(dest/'TRAINING_COVERAGE.json',{'unique_signal_dates':len(loop['date_counts']),'repeat_transition_total':loop['transitions'],'date_counts':loop['date_counts'],'eligible_unique_dates':494,'replay_draws':agent.replay.draws,'replay_occupancy':agent.replay.size,'own_holdings':True});save(dest/'TIMING.json',loop['timing']);save(dest/'JOB_STATUS.json',{'status':'COMPLETE','updates':agent.updates,'transitions':loop['transitions']});files={str(p.relative_to(dest)).replace('\\','/'):sha(p) for p in dest.rglob('*') if p.is_file() and p.name!='COMPLETE.json' and not p.name.endswith('.pending')};save(dest/'COMPLETE.json',{'schema':SCHEMA,'identity':identity,'updates':agent.updates,'files':files,'utc':utc()});return 'complete'
 except (Interrupted,BudgetExceeded) as e:
  commit_latest(dest,identity,agent,env,obs,loop,purpose);save(dest/'JOB_STATUS.json',{'status':'INTERRUPTED' if isinstance(e,Interrupted) else 'BUDGET_EXHAUSTED','updates':agent.updates,'transitions':loop['transitions'],'reason':str(e)});raise
 except Exception as e:
  save(dest/'FAILED.json',{'utc':utc(),'identity':identity,'updates':agent.updates,'transitions':loop['transitions'],'error_type':type(e).__name__,'error':str(e),'traceback':traceback.format_exc()});save(dest/'JOB_STATUS.json',{'status':'FAILED','updates':agent.updates,'reason':str(e)});raise
def dry_run():
 verify_seal();m=read(OUT/'PILOT_REGISTRY.json');assert len(m['jobs'])==16;assert sum(r['max_updates'] for r in m['jobs'])==800000;assert {r['seed'] for r in m['jobs']}=={11,23};assert {r['recipe'] for r in m['jobs']}==set(RECIPES);p=Panel();checks=p.verify();result={'passed':True,'dispatch_only_no_agent_or_teacher_constructed':True,'jobs':m['jobs'],'HMM_seed':11,'active_seconds':43200,'per_job_seconds':5400,'training_cutoff':'2013-12-31','validation':'2014–2018 only','data_checks':checks,'substantive_jobs_launched':0};save(OUT/'DRY_RUN_DISPATCH.json',result);print(json.dumps({'dry_run':True,'jobs':16,'logical_updates':800000,'no_training':True}));return result
def run_pilot(resume=False,dry=False):
 if dry:return dry_run()
 verify_seal();pre=read(OUT/'preflight/APPROVAL.json')
 if not pre['passed'] or pre['runtime_seal']!=sha(OUT/'RUNTIME_SEAL.json'):raise RuntimeError('Current-seal preflight approval required')
 install_stop_handler();panel=Panel();config=Config();pilot=OUT/'pilot';pilot.mkdir(exist_ok=True);state_path=pilot/'QUEUE_STATUS.json';status=read(state_path) if state_path.exists() else {'status':'NOT_RUN','jobs':{},'sessions':[]}
 if status['status']=='FAILED':raise RuntimeError('Queue has a scientific/teacher failure: stop for diagnosis; no automatic retry or teacher reseed')
 status['sessions'].append({'utc':utc(),'resume':resume});save(state_path,status)
 with QueueLock(pilot/'RUNNING.lock'):
  current=None;budget=None
  try:
   # References have own accounting and do not mutate agents/streams.
   if not (pilot/'benchmarks/COMPLETE.json').exists():
    budget=Budget(pilot/'BUDGET.json','benchmarks');benchmarks(panel,pilot/'benchmarks',budget)
    from .verification import verify_daily_metrics
    for p in (pilot/'benchmarks').glob('*/METRICS.json'):save(pilot/'benchmark_readback'/f'{p.parent.name}.json',verify_daily_metrics(p.parent/'daily_path.parquet',p,panel.u.index))
    budget.close('complete');budget=None
   else:verify_complete(pilot/'benchmarks')
   teachers={}
   # Fail a poor clone before investing hours in any substantive arm.
   for seed in SEEDS:
    check_stop();current=f'teacher_seed{seed}';td=pilot/'teachers'/f'seed{seed}';budget=Budget(pilot/'BUDGET.json',current);teachers[seed]=fit_teacher(panel,seed,config,td,PURPOSE,budget);budget.close('complete');budget=None
   for job in read(OUT/'PILOT_REGISTRY.json')['jobs']:
    current=job['job_id'];check_stop();teacher=None;teacher_hash=None
    if job['recipe']=='COMMON_TEACHER':
     seed=job['seed'];td=pilot/'teachers'/f'seed{seed}'
     if seed not in teachers:
      budget=Budget(pilot/'BUDGET.json',f'teacher_seed{seed}');teachers[seed]=fit_teacher(panel,seed,config,td,PURPOSE,budget);budget.close('complete');budget=None
     teacher=teachers[seed];teacher_hash=sha(td/'teacher_actor.pt')
    budget=Budget(pilot/'BUDGET.json',current);result=job_run(panel,job,config,teacher,teacher_hash,budget,resume);budget.close(result);budget=None;status['jobs'][current]='COMPLETE';status['status']='RUNNING';save(state_path,status)
   status['status']='COMPLETE'
  except (Interrupted,BudgetExceeded) as e:
   if budget:budget.close('interrupted' if isinstance(e,Interrupted) else 'budget_exhausted');budget=None
   status.update(status='INTERRUPTED' if isinstance(e,Interrupted) else 'BUDGET_EXHAUSTED',current=current,message=str(e));print(str(e),flush=True)
  except Exception as e:
   if budget:budget.close('failed');budget=None
   status.update(status='FAILED',current=current,message=str(e));append_jsonl(pilot/'FAILURES.jsonl',{'utc':utc(),'current':current,'error':str(e),'traceback':traceback.format_exc()});print('Queue stopped:',e,flush=True)
  finally:
   save(state_path,status)
   from .summarize import summarize
   summarize()
 print('Pilot status:',status['status'],'Report:',OUT/'WO-006_PILOT_RESULTS.md',flush=True)
 if status['status']=='FAILED':raise RuntimeError(status['message'])
