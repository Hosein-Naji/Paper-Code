import os,sys,time,pathlib,json,hashlib,traceback
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE';sys.path.append(r'C:/Users/User/AppData/Roaming/Python/Python312/site-packages');started=time.perf_counter()
import torch
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
import numpy as np,pandas as pd
import psutil
from .contracts import LearningConfig,ContractError,ARMS,SCHEMA
from .environment import SignalEnvironment
from .learning import ContinuingSAC
from .prepare import digest

root=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);arm=sys.argv[3];dest=out/'smoke'/arm;dest.mkdir(parents=True,exist_ok=False);updates=[];transitions=0;peak=0;phase='setup'
def rss():return psutil.Process().memory_info().rss
try:
 d=out/'data'/'C2004';fit=out/'hmm'/'C2004_D2_baseline_seed11';path=pd.read_parquet(fit/'filtered_path.parquet');inp=dict(np.load(fit/'inputs.npz'));train=path.training.to_numpy();signals=pd.DatetimeIndex(path.loc[train,'signal_date']);b=inp['B'][train];x=inp['X'][train];z=inp['z'][train];u=pd.read_parquet(d/'daily_risky.parquet').loc[:'2013-12-31'];f=pd.read_parquet(d/'daily_factors.parquet').loc[u.index];config=LearningConfig();env=SignalEnvironment(u.index,u.to_numpy(),f.risk_free_return.to_numpy(),signals,b,x,z,cutoff='2013-12-31',arm=arm,training=True,seed=11,config=config);obs=env.reset();agent=ContinuingSAC(11,config,2048,'cpu');initial=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in agent.actor.state_dict().values())).hexdigest();initial_all=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for net in [agent.actor,agent.q1,agent.q2] for v in net.state_dict().values())).hexdigest()
 identity={'arm':arm,'input_sha256':digest(fit/'inputs.npz'),'model_sha256':digest(fit/'model.npz'),'daily_sha256':digest(d/'daily_risky.parquet'),'code':{n:digest(root/'experiments/foundation_revision_20261024'/n) for n in ['contracts.py','accounting.py','environment.py','learning.py']},'engineering_only':True};(dest/'identity.json').write_text(json.dumps(identity,indent=2),encoding='utf-8')
 setup=time.perf_counter()-started;peak=rss();update_seconds=0.;env_seconds=0.;resumed=False;truncations=0;starts=[];last_state_error=0.;phase='functional_loop'
 while agent.updates<200 and transitions<1000:
  action=agent.act(obs);t=time.perf_counter();nxt,reward,term,trunc,info=env.step(action);env_seconds+=time.perf_counter()-t;transitions+=1
  if term:raise RuntimeError('Unexpected economic termination, preserve attempted run')
  np.testing.assert_allclose(nxt[46:],env.h,atol=3e-8);last_state_error=max(last_state_error,float(abs(nxt[46:]-env.h).max()));agent.replay.add(obs,action,reward,nxt,term,trunc,bootstrap_valid=info['bootstrap_valid'],status=info['status']);last_before_reset=nxt.copy();obs=env.reset() if term or trunc else nxt
  if trunc:truncations+=1;np.testing.assert_array_equal(agent.replay.rows[-1][3],last_before_reset)
  if len(agent.replay.rows)>=512:
   t=time.perf_counter();stat=agent.update();update_seconds+=time.perf_counter()-t;updates.append({'update':agent.updates,**stat})
  peak=max(peak,rss())
  if agent.updates==100 and not resumed:
   saved=agent.checkpoint(env,obs,identity);torch.save(saved,dest/'resume_at100.pt');clone=ContinuingSAC(11,config,2048,'cpu');obs2=clone.restore(torch.load(dest/'resume_at100.pt',map_location='cpu',weights_only=False),env,identity,allow_engineering=True);np.testing.assert_array_equal(obs2,obs)
   oldaction=agent.act(obs);newaction=clone.act(obs2);np.testing.assert_array_equal(oldaction,newaction)
   # Same future replay indices and optimizer values; clone continues this run, not a new attempt.
   np.testing.assert_equal(agent.replay.rng.bit_generator.state,clone.replay.rng.bit_generator.state)
   try:clone.restore({'schema':'legacy'},env,identity,allow_engineering=True)
   except ContractError:legacy_rejected=True
   else:raise AssertionError('Legacy accepted')
   try:clone.restore(saved,env,identity,allow_engineering=False)
   except ContractError:scientific_smoke_rejected=True
   else:raise AssertionError('Engineering checkpoint accepted scientifically')
   agent=clone;obs=obs2;resumed=True
 assert agent.updates==200 and transitions<=1000 and resumed
 torch.save(agent.checkpoint(env,obs,identity),dest/'engineering_final.pt');pd.DataFrame(updates).to_csv(dest/'finite_learning_diagnostics.csv',index=False)
 result={'arm':arm,'seed':11,'status':'completed','schema':SCHEMA,'engineering_only':True,'transitions':transitions,'gradient_updates':agent.updates,'warmup':512,'batch_size':config.batch_size,'replay_capacity':2048,'gamma':config.gamma,'teacher_bypassed':True,'initial_actor_sha256':initial,'initial_actor_and_critics_sha256':initial_all,'stream_seeds':agent.streams,'setup_seconds':setup,'gradient_update_seconds':update_seconds,'environment_seconds':env_seconds,'total_seconds':time.perf_counter()-started,'device':'cpu','torch':torch.__version__,'cpu_rss_peak_sampled_bytes':peak,'process_peak_working_set_bytes':getattr(psutil.Process().memory_info(),'peak_wset',None),'GPU_allocation_bytes':0,'GPU_note':'CPU selected; no CUDA allocation measured/claimed','resume_next_action_exact':True,'legacy_checkpoint_rejected':legacy_rejected,'smoke_checkpoint_scientific_reuse_rejected':scientific_smoke_rejected,'valid_chunk_truncations':truncations,'next_state_holdings_max_error':last_state_error,'finite_loss_gradient_action_probability_checks':True,'data_fit_cutoff':'2013-12-31','data_last_training_signal':str(signals.max().date()),'no_Sharpe_or_performance_comparison':True,'effective_imports':{'update':agent.update.__module__,'environment':env.__class__.__module__,'Actor':agent.actor.__class__.__module__,'replay':agent.replay.__class__.__module__}}
 (dest/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
except Exception as e:
 # Preserve runtime/memory even on failure; this amendment is not rerun in WO004.
 memory=psutil.Process().memory_info()
 (dest/'failure.json').write_text(json.dumps({'status':'failed','phase':phase,'transitions':transitions,'gradient_updates':len(updates),'error_type':type(e).__name__,'error':str(e),'traceback':traceback.format_exc(),'elapsed_seconds':time.perf_counter()-started,'setup_seconds':locals().get('setup'),'gradient_update_seconds':locals().get('update_seconds'),'environment_seconds':locals().get('env_seconds'),'cpu_rss_at_failure_bytes':memory.rss,'process_peak_working_set_bytes':getattr(memory,'peak_wset',None),'device':'cpu','GPU_note':'CPU selected; no GPU measurement inferred'},indent=2),encoding='utf-8');raise
