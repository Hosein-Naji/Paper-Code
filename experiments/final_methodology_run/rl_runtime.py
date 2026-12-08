"""Fresh Q0 training runtime. Import Torch before other native numerical packages."""
from __future__ import annotations
import io,os,time
from pathlib import Path
os.environ.setdefault("KMP_DUPLICATE_LIB_OK","TRUE")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from .common import *
from .panel_env import PortfolioEnv,stream_seeds
from experiments.final_rl_bakeoff.sac_runtime import Actor,SAC,SACSpec
torch.use_deterministic_algorithms(True)

def atomic_torch(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp");torch.save(value,tmp);os.replace(tmp,path)

def capped_gmv(cov):
 caps=np.r_[np.full(12,.2),1.];x=np.minimum(np.full(13,1/13),caps);x/=x.sum();scale=max(float(np.diag(cov).mean()),1e-18)
 r=minimize(lambda w:float(w@(cov/scale)@w),x,method="SLSQP",bounds=list(zip(np.zeros(13),caps)),constraints={"type":"eq","fun":lambda w:w.sum()-1},options={"ftol":1e-12,"maxiter":1500})
 if not r.success:raise RuntimeError(f"teacher GMV failed: {r.message}")
 w=np.clip(r.x,0,caps);return w/w.sum()

def prepare_teacher(panel,resume):
 path=OUT/"teacher/common_training_teacher.pt";meta_path=OUT/"teacher/teacher_complete.json"
 if resume and path.exists() and meta_path.exists():
  meta=read_json(meta_path)
  if meta.get("schema")!="fresh_teacher/v1" or meta.get("old_teacher_loaded") is not False or meta.get("fit_end")!=TRAIN_END or digest(path)!=meta["sha256"] or meta["panel_signature"]!=panel["signature"]:raise RuntimeError("teacher integrity failure")
  return path
 # An interrupted two-file commit is recomputed from training data; it is never loaded.
 ids=panel["partitions"]["training"];last=max(panel["ends"][ids]);first=min(panel["starts"][ids]);cov=LedoitWolf().fit(panel["returns"][first:last]).covariance_;w=capped_gmv(cov);vol=np.sqrt(float(w@cov@w)*252);exposure=float(np.clip(.10/max(vol,1e-12),0,1))
 obs=[]
 for i,row in enumerate(ids):obs.append(np.r_[panel["B"][row],np.zeros(28),0.,np.r_[np.full(13,1/13),0.] if i==0 else np.r_[w,exposure]])
 obs=np.asarray(obs,np.float32);wc=np.clip(w,1e-4,None);wc/=wc.sum();latent=np.r_[np.log(wc[:-1])-np.log(wc[-1]),np.log(np.clip(exposure,1e-4,1-1e-4)/(1-np.clip(exposure,1e-4,1-1e-4)))];targets=np.tile(latent,(len(obs),1)).astype(np.float32)
 device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
 with torch.random.fork_rng(devices=[]):torch.manual_seed(0);actor=Actor(60,13,(128,128)).to(device)
 opt=torch.optim.Adam(actor.parameters(),lr=.001,weight_decay=.0001);cut=int(.82*len(obs));x1=torch.as_tensor(obs[:cut],device=device);y1=torch.as_tensor(targets[:cut],device=device);x2=torch.as_tensor(obs[cut:],device=device);y2=torch.as_tensor(targets[cut:],device=device);best=float("inf");state=None;bad=0;epoch_best=0
 for epoch in range(800):
  mu,_=actor.distribution(x1);loss=nn.functional.mse_loss(mu,y1);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  with torch.no_grad():tail=float(nn.functional.mse_loss(actor.distribution(x2)[0],y2))
  if tail<best-1e-9:best=tail;bad=0;epoch_best=epoch;state={k:v.detach().cpu().clone() for k,v in actor.state_dict().items()}
  else:
   bad+=1
   if bad>=40:break
 if state is None:raise RuntimeError("teacher fit failed")
 first_key=next(k for k in state if k.endswith("0.weight"));state[first_key][:,17:46]=0
 atomic_torch(path,state);atomic_json(meta_path,{"schema":"fresh_teacher/v1","sha256":digest(path),"panel_signature":panel["signature"],"fit_end":TRAIN_END,"training_rows":len(ids),"weights":w.tolist(),"exposure":exposure,"tail_mse":best,"best_epoch":epoch_best,"device":str(device),"torch_version":torch.__version__,"old_teacher_loaded":False})
 return path

def spec(seed):
 s=stream_seeds(seed);return SACSpec(obs_dim=60,seed=seed,model_seed=s["model_initialization"],exploration_seed=s["exploration"],replay_seed=s["replay_sampling"],hidden=(128,128),gamma=1.,tau=.005,actor_lr=.0003,critic_lr=.0003,alpha_lr=.00003,init_alpha=.001,target_entropy=-20.,batch_size=256,replay_capacity=105000,learning_starts=5000,max_gradient_steps=100000)

def agent_state(a):
 b=a.buffer;return {"actor":a.actor.state_dict(),"q1":a.q1.state_dict(),"q2":a.q2.state_dict(),"t1":a.t1.state_dict(),"t2":a.t2.state_dict(),"actor_opt":a.actor_opt.state_dict(),"critic_opt":a.critic_opt.state_dict(),"log_alpha":a.log_alpha.detach(),"alpha_opt":a.alpha_opt.state_dict(),"gradient_steps":a.gradient_steps,"buffer":{k:getattr(b,k) for k in ("obs","act","rew","obs2","terminated","truncated")}|{"ptr":b.ptr,"size":b.size,"rng":b.rng.bit_generator.state},"exploration_rng":a.exploration.get_state()}
def restore_agent(a,s):
 for n in ("actor","q1","q2","t1","t2"):getattr(a,n).load_state_dict(s[n])
 a.actor_opt.load_state_dict(s["actor_opt"]);a.critic_opt.load_state_dict(s["critic_opt"]);a.log_alpha.data.copy_(s["log_alpha"].to(a.device));a.alpha_opt.load_state_dict(s["alpha_opt"]);a.gradient_steps=int(s["gradient_steps"]);b=a.buffer
 for k in ("obs","act","rew","obs2","terminated","truncated"):getattr(b,k)[:]=s["buffer"][k]
 b.ptr,b.size=int(s["buffer"]["ptr"]),int(s["buffer"]["size"]);b.rng.bit_generator.state=s["buffer"]["rng"];a.exploration.set_state(s["exploration_rng"].cpu())

def run_job(panel,arm,seed,teacher,resume):
 run=OUT/"runs"/f"Q0__{arm}__seed{seed}";complete=run/"run_complete.json";latest=run/"latest_training_state.pt";cfg=digest(OUT/"configuration_lock.json");run_hash=__import__('hashlib').sha256((cfg+panel["signature"]+arm+str(seed)).encode()).hexdigest()
 if resume and complete.exists():
  m=read_json(complete)
  if m.get("schema")=="fresh_q0_run_complete/v1" and m.get("status")=="COMPLETE" and m.get("arm")==arm and m.get("seed")==seed and m.get("gradient_steps")==100000 and m.get("run_hash")==run_hash and m.get("old_checkpoint_loaded") is False and all((run/n).is_file() and digest(run/n)==h for n,h in m["files"].items()):return "verified_complete"
  raise RuntimeError(f"completed job integrity failed: {run.name}")
 if run.exists() and any(run.iterdir()) and not resume:raise RuntimeError(f"run exists; use --resume: {run.name}")
 run.mkdir(parents=True,exist_ok=True);sp=spec(seed);agent=SAC(sp);teacher_state=torch.load(teacher,map_location=agent.device,weights_only=True);agent.actor.load_state_dict(teacher_state)
 env=PortfolioEnv(panel,arm,seed,"training",52);obs=env.reset();loop={"env_steps":0,"elapsed_seconds":0.,"interval":{},"history":[]};started=time.perf_counter()
 if resume and latest.exists():
  saved=torch.load(latest,map_location=agent.device,weights_only=False)
  if saved.get("schema")!="fresh_q0_training_state/v1" or saved.get("run_hash")!=run_hash:raise RuntimeError("foreign or mismatched training state")
  restore_agent(agent,saved["agent"]);env.restore(saved["env"]);obs=saved["obs"];loop=saved["loop"]
 atomic_json(run/"run_status.json",{"status":"RUNNING","arm":arm,"seed":seed,"run_hash":run_hash,"named_rng_streams":stream_seeds(seed),"device":str(agent.device),"old_state_loaded":False,"gradient_steps":agent.gradient_steps})
 while agent.gradient_steps<100000:
  action=agent.act(obs);nxt,reward,terminated,truncated,info=env.step(action);agent.buffer.add(obs,action,reward,nxt,terminated,truncated);loop["env_steps"]+=1;obs=env.reset() if terminated or truncated else nxt
  rc=info["components"] or {}
  for k,v in rc.items():loop["interval"][k]=loop["interval"].get(k,0.)+float(v)
  loop["interval"]["environment_transitions"]=loop["interval"].get("environment_transitions",0)+1
  if agent.buffer.size<sp.learning_starts:continue
  stats=agent.update()
  for k,v in stats.items():loop["interval"][k]=loop["interval"].get(k,0.)+float(v)
  loop["interval"]["updates"]=loop["interval"].get("updates",0)+1
  if agent.gradient_steps%10000:continue
  nu=max(loop["interval"].get("updates",1),1);nt=max(loop["interval"].get("environment_transitions",1),1);hist={"step":agent.gradient_steps,**{k:float(v/(nt if k in rc or k=="environment_transitions" else nu)) for k,v in loop["interval"].items()}};loop["history"].append(hist);loop["interval"]={};loop["elapsed_seconds"]+=time.perf_counter()-started
  atomic_torch(run/f"actor_step_{agent.gradient_steps:06d}.pt",{k:v.detach().cpu() for k,v in agent.actor.state_dict().items()});atomic_torch(latest,{"schema":"fresh_q0_training_state/v1","run_hash":run_hash,"agent":agent_state(agent),"env":env.state(),"obs":obs,"loop":loop});started=time.perf_counter();atomic_json(run/"run_status.json",{"status":"RUNNING","arm":arm,"seed":seed,"gradient_steps":agent.gradient_steps})
 loop["elapsed_seconds"]+=time.perf_counter()-started;pd.DataFrame(loop["history"]).to_csv(run/"training_trajectory.csv",index=False)
 names=[f"actor_step_{s:06d}.pt" for s in STEPS]+["training_trajectory.csv"];files={n:digest(run/n) for n in names};atomic_json(complete,{"schema":"fresh_q0_run_complete/v1","status":"COMPLETE","arm":arm,"seed":seed,"gradient_steps":agent.gradient_steps,"environment_steps":loop["env_steps"],"elapsed_seconds":loop["elapsed_seconds"],"run_hash":run_hash,"named_rng_streams":stream_seeds(seed),"device":str(agent.device),"torch_version":torch.__version__,"deterministic_algorithms":torch.are_deterministic_algorithms_enabled(),"files":files,"old_checkpoint_loaded":False})
 atomic_json(run/"run_status.json",{"status":"COMPLETE","arm":arm,"seed":seed,"gradient_steps":agent.gradient_steps});return "complete"
