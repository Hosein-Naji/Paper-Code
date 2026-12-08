"""Engineering-only bounded coverage; never invokes substantive runner."""
import copy,time,subprocess,sys,traceback,io
import torch
import numpy as np,pandas as pd,psutil
from .common import *
from .data import Panel
from .agent import Agent,Replay,checkpoint,load_checkpoint,atomic_torch,neutral,tensor_hash
from .runner import make_identity,transition,new_loop,record_transition,commit_latest,load_latest,verify_complete
from .teacher import fit_teacher,clone_inputs,actor_diagnostics
from .evaluate import evaluate,weekly_frame,metrics
from .prepare import verify_seal
PURPOSE='engineering_preflight'
def equal(a,b,where='root'):
 if isinstance(a,torch.Tensor):assert torch.equal(a,b),where
 elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b,err_msg=where)
 elif isinstance(a,dict):
  assert a.keys()==b.keys(),where
  for k in a:equal(a[k],b[k],where+'/'+str(k))
 elif isinstance(a,(tuple,list)):
  assert len(a)==len(b),where
  for i,(x,y) in enumerate(zip(a,b)):equal(x,y,where+'/'+str(i))
 else:assert a==b,(where,a,b)
def advance_update(agent,env,obs):
 obs,rec=transition(agent,env,obs);stats=agent.update();return obs,{'transition':rec,'stats':stats,'batch_indices':agent.replay.last_indices.copy(),'update_debug':copy.deepcopy(agent.last_update_debug)}
def continuation_worker(dest):
 dest=pathlib.Path(dest);saved=torch.load(dest/'resume_start.pt',map_location='cpu',weights_only=False);expected=torch.load(dest/'resume_expected.pt',map_location='cpu',weights_only=False);panel=Panel();cfg=engineering_config();job=saved['identity'];agent=Agent(job['seed'],cfg);env=panel.environment(job['arm'],job['seed']);obs,loop=load_checkpoint(dest/'resume_start.pt',job,agent,env,PURPOSE);branch=[];start=time.perf_counter()
 for _ in range(10):obs,rec=advance_update(agent,env,obs);branch.append(rec)
 equal(branch,expected['branch']);equal(agent.state(),expected['agent']);equal(env.state(),expected['env']);equal(obs,expected['obs']);save(dest/'FRESH_PROCESS_CHECK.json',{'passed':True,'cycles':10,'physical_updates':10,'physical_transitions':10,'tolerance':0.,'seconds':time.perf_counter()-start,'all_actions_batches_targets_losses_networks_optimizer_alpha_replay_rng_env_holdings_exact':True})
def worker(recipe,arm,number):
 root=OUT/'preflight';dest=root/f'attempt_{number:02d}_{recipe}_{arm}';dest.mkdir(parents=True,exist_ok=False);start=time.perf_counter();updates=transitions=0;phase='setup';cfg=engineering_config();panel=Panel();teacher=None;teacher_hash=None
 try:
  if recipe=='COMMON_TEACHER':
   td=root/f'teachers_{cfg.teacher_epochs}/seed11';teacher=fit_teacher(panel,11,cfg,td,PURPOSE);teacher_hash=sha(td/'teacher_actor.pt')
  job={'job_id':f'engineering_{recipe}_{arm}','recipe':recipe,'seed':11,'arm':arm};identity=make_identity(panel,job,cfg,PURPOSE,teacher_hash);agent=Agent(11,cfg,teacher);env=panel.environment(arm,11);obs=env.reset();loop=new_loop();initial={n:tensor_hash(getattr(agent,n).state_dict()) for n in ['actor','q1','q2']};initial_obs=obs.copy();phase='training';setup=time.perf_counter()-start;trainingstart=time.perf_counter();stats=[]
  while agent.updates<100:
   if transitions>=1200 or updates>=300:raise RuntimeError('Preflight attempt cap')
   obs,rec=transition(agent,env,obs);transitions+=1;record_transition(loop,rec)
   if agent.replay.size>=cfg.warmup:stats.append(agent.update());updates+=1
  trainseconds=time.perf_counter()-trainingstart;phase='resume_and_evaluation';check={}
  if recipe=='RANDOM' and arm=='B':
   checkpoint(dest/'resume_start.pt',identity,agent,env,obs,loop,PURPOSE);branch=[]
   for _ in range(10):obs,rec=advance_update(agent,env,obs);branch.append(rec);updates+=1;transitions+=1
   expected={'branch':branch,'agent':agent.state(),'env':env.state(),'obs':obs.copy()};atomic_torch(dest/'resume_expected.pt',expected)
   clone=Agent(11,cfg);env2=panel.environment(arm,11);obs2,_=load_checkpoint(dest/'resume_start.pt',identity,clone,env2,PURPOSE);before=copy.deepcopy(clone.state());globalrng=torch.get_rng_state().clone();evstart=time.perf_counter();daily,weekly,m=evaluate(panel,clone.actor.state_dict(),arm,dest=dest/'evaluator20',full=False);evseconds=time.perf_counter()-evstart;equal(before,clone.state());equal(globalrng,torch.get_rng_state());branch2=[]
   for _ in range(10):obs2,rec=advance_update(clone,env2,obs2);branch2.append(rec);updates+=1;transitions+=1
   equal(branch,branch2);equal(expected['agent'],clone.state());equal(expected['env'],env2.state());equal(expected['obs'],obs2)
   p=subprocess.run([sys.executable,'-B','-m','experiments.rl_development_20261024.preflight','continuation',str(dest)],cwd=ROOT,capture_output=True,text=True,timeout=120);(dest/'fresh_stdout.log').write_text(p.stdout,encoding='utf-8');(dest/'fresh_stderr.log').write_text(p.stderr,encoding='utf-8')
   if p.returncode:raise RuntimeError('Fresh-process new-namespace resume failed')
   updates+=10;transitions+=10
   # Configuration/arm/recipe/seed/data/purpose are separate explicit identities.
   rejections={}
   for field in ['arm','recipe','seed','data_signature','config','initialization']:
    bad=copy.deepcopy(identity);bad[field]='deliberately incompatible'
    try:load_checkpoint(dest/'resume_start.pt',bad,clone,env2,PURPOSE)
    except ValueError:rejections[field]=True
    else:raise AssertionError('Wrong identity accepted '+field)
   for purpose in ['user_pilot_development','legacy']:
    try:load_checkpoint(dest/'resume_start.pt',identity,clone,env2,purpose)
    except ValueError:rejections[purpose]=True
    else:raise AssertionError('Engineering migration accepted')
   check={'fresh_process_exact':True,'inserted_evaluation_leaves_training_exact':True,'evaluation_20_dates_seconds':evseconds,'identity_rejections':rejections}
  checkpoint(dest/'final_engineering.pt',identity,agent,env,obs,loop,PURPOSE);save(dest/'RESULT.json',{'passed':True,'recipe':recipe,'arm':arm,'attempt':number,'transitions':transitions,'physical_updates':updates,'main_updates':100,'train_seconds':trainseconds,'setup_seconds_including_short_teacher':setup,'wall_seconds_body':time.perf_counter()-start,'updates_per_second':100/trainseconds,'peak_working_set_bytes':getattr(psutil.Process().memory_info(),'peak_wset',None),'RSS_bytes':psutil.Process().memory_info().rss,'initial_network_hashes':initial,'initial_shared_B_and_holdings':np.r_[initial_obs[:17],initial_obs[46:]],'stats_last':stats[-1],'resume_eval_checks':check,'engineering_only':True,'accepted_MAP05_model_sha256':sha(MODEL/'model.npz')});pd.DataFrame(stats).to_csv(dest/'update_diagnostics.csv',index=False);print('passed',recipe,arm,updates,transitions,flush=True)
 except Exception as e:
  save(dest/'FAILURE.json',{'recipe':recipe,'arm':arm,'phase':phase,'transitions':transitions,'physical_updates':updates,'wall_seconds':time.perf_counter()-start,'error_type':type(e).__name__,'error':str(e),'traceback':traceback.format_exc()});raise
def fixtures(panel):
 d=OUT/'preflight/fixtures';d.mkdir(parents=True,exist_ok=True);checks={}
 # Atomic save failure preserves committed payload; stray pending file ignored.
 p=d/'atomic.pt';atomic_torch(p,{'value':1})
 try:atomic_torch(p,{'value':2},interrupt_before_replace=True)
 except Interrupted:pass
 assert torch.load(p,weights_only=False)['value']==1;checks['interrupted_atomic_torch_preserves_old']=True
 j=d/'atomic.json';save(j,{'value':1})
 try:atomic_bytes(j,b'{"value":2}',interrupt_before_replace=True)
 except Interrupted:pass
 assert read(j)['value']==1;checks['interrupted_atomic_json_preserves_old']=True
 cfg=engineering_config();agent=Agent(11,cfg);env=panel.environment('BXz',11);obs=env.reset();ident=make_identity(panel,{'job_id':'fixture','recipe':'RANDOM','seed':11,'arm':'BXz'},cfg,PURPOSE);loop=new_loop();commit_latest(d/'job',ident,agent,env,obs,loop,PURPOSE);a2=Agent(11,cfg);e2=panel.environment('BXz',11);o2,l2=load_latest(d/'job',ident,a2,e2,PURPOSE);equal(agent.state(),a2.state());equal(obs,o2);checks['latest_pointer_incomplete_job_restore']=True
 atomic_bytes(d/'complete/data.bin',b'completed');save(d/'complete/COMPLETE.json',{'files':{'data.bin':sha(d/'complete/data.bin')}});verify_complete(d/'complete');checks['completed_artifact_verify_before_skip']=True
 # Budget reservations survive reopening; no counter reset via process/session.
 bp=d/'budget.json';bp.unlink(missing_ok=True);b=Budget(bp,'job',total_limit=100,job_limit=50);b.before(updates=1,transitions=1);reserved=read(bp)['jobs']['job'];assert reserved['physical_updates_upper']==100;interrupted_budget=Budget(bp,'job',total_limit=100,job_limit=50);assert interrupted_budget.base==reserved;interrupted_budget.close('fixture');checks['hard_stop_reservations_persist']=True
 small=d/'smallbudget.json';small.unlink(missing_ok=True);b=Budget(small,'job',total_limit=1,job_limit=1)
 try:b.wall(2)
 except BudgetExceeded:checks['wall_limit_no_auto_extension']=True
 else:raise AssertionError('Budget failed')
 # Production-size replay allocation/sample test; synthetic rows are not market
 # observations or environment transitions. No gradient update in this fixture.
 memorybefore=psutil.Process().memory_info().rss;rp=Replay(105000,11);rp.size=105000;rp.ptr=0
 for n,arr in rp.arrays.items():arr[:]=1 if n=='valid' else 0
 rp.arrays['reward'][:,0]=np.arange(105000,dtype=np.float32);sample=rp.sample(256);np.testing.assert_array_equal(sample[2].numpy()[:,0],rp.last_indices.astype(np.float32));checks['production_replay105000_sample_pass']=True;checks['production_replay_array_bytes']=sum(a.nbytes for a in rp.arrays.values());checks['production_replay_RSS_delta_bytes']=psutil.Process().memory_info().rss-memorybefore;del rp
 # Neutral extra feature weights leave B/holdings-conditioned actor AND critics
 # identical, preserving action columns60:74.
 ag=Agent(11,cfg);base=np.tile(obs,(4,1));base[:,:17]=obs[:17];base[:,46:]=obs[46:];base[:,17:46]=np.arange(4)[:,None]*2;action=torch.as_tensor(np.tile(np.r_[np.full(13,1/13),.5],(4,1)),dtype=torch.float32)
 with torch.no_grad():mu=ag.actor.distribution(torch.as_tensor(base))[0];q=ag.q1(torch.as_tensor(base),action)
 equal(mu,mu[0].expand_as(mu));equal(q,q[0].expand_as(q));assert torch.count_nonzero(ag.q1.net[0][0].weight[:,60:])>0;checks['neutral_initial_actor_critic_action_columns_correct']=True
 # Hand metric fixture: two full weeks, one holiday-shortened, plus partial
 # boundary. Cash with identical RF has undefined Sharpe, never0/infinity.
 cal=pd.to_datetime(['2013-12-30','2013-12-31','2014-01-02','2014-01-03','2014-01-06','2014-01-07','2014-01-08','2014-01-09','2014-01-10','2014-01-13','2014-01-14','2014-01-15','2014-01-16','2014-01-17','2014-01-21','2014-01-22','2014-01-23','2014-01-24','2014-01-27'])
 dates=cal[(cal>='2014-01-02')&(cal<='2014-01-24')];daily=pd.DataFrame({'date':dates,'net_return':.001,'RF':.0001});w=weekly_frame(daily,cal);assert not w.complete_primary_week.iloc[0] and bool(w.complete_primary_week.iloc[-1]);assert w.market_dates.iloc[-1]==4
 first=w[w.complete_primary_week].iloc[0];assert abs(first.excess_return-((1.001**5-1)-(1.0001**5-1)))<1e-14;checks['compounded_weekly_RF_and_holiday_boundary_fixture']=True
 checks['no_post2018_evaluation_date_guard']=False
 try:evaluate(panel,ag.actor.state_dict(),'B',start='2019-01-01')
 except ValueError:checks['no_post2018_evaluation_date_guard']=True
 assert checks['no_post2018_evaluation_date_guard'];save(d/'CHECKS.json',checks);return checks
def run():
 if (OUT/'preflight/APPROVAL.json').exists():
  current=read(OUT/'preflight/APPROVAL.json')
  if current['passed'] and current['runtime_seal']==sha(OUT/'RUNTIME_SEAL.json'):
   print('Verified current preflight approval. No additional engineering training.',flush=True);return
 verify_seal();root=OUT/'preflight';root.mkdir(parents=True,exist_ok=True);registry=root/'ATTEMPTS.json';rows=read(registry) if registry.exists() else [];total_t=sum(r.get('transitions',1200) for r in rows);total_u=sum(r.get('physical_updates',300) for r in rows);total_s=sum(r.get('wall_seconds',0) for r in rows);start=time.perf_counter();panel=Panel();data=panel.verify();checks=fixtures(panel);purpose=PURPOSE
 # Short teacher checks only, saved apart from untouched user-run initializers.
 for seed in [11,23]:fit_teacher(panel,seed,engineering_config(),root/f'teachers_{engineering_config().teacher_epochs}/seed{seed}',purpose)
 for recipe in RECIPES:
  for arm in ARMS:
   if any(r['recipe']==recipe and r['arm']==arm and r['status']=='passed' for r in rows):continue
   if rows and rows[-1]['status']!='passed':
    fixes=list((OUT/'amendments').glob('preflight_repair_*.json'))
    if not fixes or sum(r['status']!='passed' for r in rows)>2:raise RuntimeError('Shared preflight failure: diagnose/regression/amend before retry')
   elapsed=total_s+time.perf_counter()-start
   if len(rows)>=10 or total_t+1200>12000 or total_u+300>3000 or elapsed>=1200:raise BudgetExceeded('Code-chat cumulative preflight cap')
   n=len(rows)+1;row={'attempt':n,'recipe':recipe,'arm':arm,'status':'started','reserved_transitions':1200,'reserved_updates':300,'utc':utc(),'runtime_seal':sha(OUT/'RUNTIME_SEAL.json')};rows.append(row);save(registry,rows);t0=time.perf_counter()
   try:
    result=subprocess.run([sys.executable,'-B','-m',__name__,'worker',recipe,arm,str(n)],cwd=ROOT,capture_output=True,text=True,timeout=min(120,1200-elapsed));(root/f'attempt_{n:02d}_stdout.log').write_text(result.stdout,encoding='utf-8');(root/f'attempt_{n:02d}_stderr.log').write_text(result.stderr,encoding='utf-8');dest=root/f'attempt_{n:02d}_{recipe}_{arm}';saved=read(dest/'RESULT.json') if (dest/'RESULT.json').exists() else read(dest/'FAILURE.json');row.update(status='passed' if result.returncode==0 else 'failed',transitions=saved['transitions'],physical_updates=saved['physical_updates'],exit_code=result.returncode)
   except subprocess.TimeoutExpired:row.update(status='timeout',transitions=1200,physical_updates=300)
   row['wall_seconds']=time.perf_counter()-t0;save(registry,rows);total_t+=row['transitions'];total_u+=row['physical_updates'];print(recipe,arm,row['status'],'cumulative:',total_t,'transitions',total_u,'cycles',flush=True)
   if row['status']!='passed':raise RuntimeError('Preflight failed; stop before other arms')
 assert len([r for r in rows if r['status']=='passed'])==8
 records=[read(root/f"attempt_{r['attempt']:02d}_{r['recipe']}_{r['arm']}"/'RESULT.json') for r in rows if r['status']=='passed']
 for recipe in RECIPES:
  same=[r for r in records if r['recipe']==recipe]
  for r in same[1:]:equal(same[0]['initial_network_hashes'],r['initial_network_hashes']);equal(same[0]['initial_shared_B_and_holdings'],r['initial_shared_B_and_holdings'])
 result={'passed':True,'runtime_seal':sha(OUT/'RUNTIME_SEAL.json'),'attempts':len(rows),'transitions':total_t,'physical_updates':total_u,'active_wall_seconds_current_invocation':time.perf_counter()-start,'worker_seconds_total':sum(r['wall_seconds'] for r in rows),'all8_recipe_arm_combinations':True,'both_seed_short_teacher_checks':True,'fixtures':checks,'data':data,'resume_tolerance':0.,'no_substantive_pilot_runs':True,'engineering_config':engineering_config().dictionary()};save(root/'APPROVAL.json',result);print(json.dumps(clean(result)),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='worker':worker(sys.argv[2],sys.argv[3],int(sys.argv[4]))
 elif sys.argv[1]=='continuation':continuation_worker(sys.argv[2])
