"""User-only training and learned-policy evaluation runtime. Importing loads Torch."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# On Windows, initialize Torch's DLLs before NumPy/Pandas load native runtimes.
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from experiments.final_rl_bakeoff.core import (BakeoffEnv, OUT, ROOT, action_to_effective,
    atomic_json, digest, effective_to_action, ensemble_actions, named_stream_seeds)
from experiments.final_rl_bakeoff.sac_runtime import Actor, SAC, SACSpec


def atomic_torch(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp); os.replace(tmp, path)


def _gmv(cov):
    caps = np.r_[np.full(12, .20), 1.0]; scale = max(float(np.diag(cov).mean()), 1e-18)
    x0 = np.minimum(np.full(13, 1 / 13), caps); x0 /= x0.sum()
    r = minimize(lambda w: float(w @ (cov / scale) @ w), x0, method="SLSQP",
                 bounds=list(zip(np.zeros(13), caps)), constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                 options={"ftol": 1e-12, "maxiter": 1500})
    if not r.success: raise RuntimeError(r.message)
    w = np.clip(r.x, 0, caps); return w / w.sum()


def prepare_teacher(panel, registry, resume):
    path = OUT / "teacher" / "common_actor.pt"; meta_path = OUT / "teacher" / "common_actor.json"
    if path.exists() or meta_path.exists():
        if not resume or not (path.exists() and meta_path.exists()): raise ValueError("teacher exists/incomplete; use --resume")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("registry_sha256") != digest(OUT / "config_registry.json") or meta.get("actor_sha256") != digest(path):
            raise ValueError("teacher integrity mismatch")
        return path
    train = panel["train_ids"]; last = int(panel["ends"][train[-1]])
    covariance = LedoitWolf().fit(panel["returns"][:last]).covariance_
    weights = _gmv(covariance)
    vol = np.sqrt(float(weights @ covariance @ weights) * 252)
    exposure = float(np.clip(.10 / max(vol, 1e-12), 0, 1))
    observations = []
    for i,row in enumerate(train):
        prior_composition = np.full(13,1/13) if i == 0 else weights
        prior_exposure = 0.0 if i == 0 else exposure
        observations.append(np.r_[panel["B"][row], np.zeros(panel["F"].shape[1]), 0.0, prior_composition, prior_exposure])
    observations = np.asarray(observations, np.float32)
    w = np.clip(weights, 1e-4, None); w /= w.sum()
    latent = np.r_[np.log(w[:-1]) - np.log(w[-1]), np.log(np.clip(exposure,1e-4,1-1e-4)/(1-np.clip(exposure,1e-4,1-1e-4)))]
    targets = np.tile(latent, (len(observations), 1)).astype(np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0); actor = Actor(panel["obs_dim"], 13, (128,128)).to(device)
    opt = torch.optim.Adam(actor.parameters(), lr=.001, weight_decay=.0001)
    cut = int(.82 * len(observations)); x1=torch.as_tensor(observations[:cut],device=device); y1=torch.as_tensor(targets[:cut],device=device)
    x2=torch.as_tensor(observations[cut:],device=device); y2=torch.as_tensor(targets[cut:],device=device)
    best=float("inf"); best_state=None; bad=0; best_epoch=0
    for epoch in range(800):
        mu,_=actor.distribution(x1); loss=nn.functional.mse_loss(mu,y1)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        with torch.no_grad(): tail=float(nn.functional.mse_loss(actor.distribution(x2)[0],y2))
        if tail < best-1e-9:
            best=tail; bad=0; best_epoch=epoch; best_state={k:v.detach().cpu().clone() for k,v in actor.state_dict().items()}
        else:
            bad+=1
            if bad>=40: break
    if best_state is None: raise RuntimeError("teacher fit failed")
    first = next(m for m in actor.trunk if isinstance(m,nn.Linear))
    compact_start, z_stop = 17, 18 + panel["F"].shape[1]
    best_state_key = next(k for k in best_state if k.endswith("0.weight"))
    best_state[best_state_key][:, compact_start:z_stop] = 0
    atomic_torch(path, best_state)
    atomic_json(meta_path, {"schema":"final_bakeoff_teacher/v1","registry_sha256":digest(OUT/"config_registry.json"),
                "actor_sha256":digest(path),"best_epoch":best_epoch,"tail_mse":best,"obs_dim":panel["obs_dim"],
                "compact_and_z_initial_weights_zero":True,"weights":weights.tolist(),"exposure":exposure})
    return path


def make_spec(panel, config_id, seed):
    cfg=panel["registry"]["configurations"][config_id]["sac"]; streams=named_stream_seeds(seed)
    return SACSpec(obs_dim=panel["obs_dim"],seed=seed,model_seed=streams["model_initialization"],
        exploration_seed=streams["exploration"],replay_seed=streams["replay_sampling"],hidden=tuple(cfg["hidden"]),
        gamma=cfg["gamma"],tau=cfg["tau"],actor_lr=cfg["actor_lr"],critic_lr=cfg["critic_lr"],alpha_lr=cfg["alpha_lr"],
        init_alpha=cfg["initial_alpha"],target_entropy=cfg["target_entropy"],batch_size=cfg["batch_size"],
        replay_capacity=cfg["replay_capacity"],learning_starts=cfg["learning_starts"],max_gradient_steps=cfg["max_gradient_steps"])


def agent_state(agent):
    b=agent.buffer
    return {"actor":agent.actor.state_dict(),"q1":agent.q1.state_dict(),"q2":agent.q2.state_dict(),"t1":agent.t1.state_dict(),"t2":agent.t2.state_dict(),
            "actor_opt":agent.actor_opt.state_dict(),"critic_opt":agent.critic_opt.state_dict(),"log_alpha":agent.log_alpha.detach(),
            "alpha_opt":agent.alpha_opt.state_dict(),"gradient_steps":agent.gradient_steps,
            "buffer":{k:getattr(b,k) for k in ("obs","act","rew","obs2","terminated","truncated")}|{"ptr":b.ptr,"size":b.size,"rng":b.rng.bit_generator.state},
            "exploration_rng":agent.exploration.get_state()}


def restore_agent(agent, saved):
    for n in ("actor","q1","q2","t1","t2"): getattr(agent,n).load_state_dict(saved[n])
    agent.actor_opt.load_state_dict(saved["actor_opt"]);agent.critic_opt.load_state_dict(saved["critic_opt"])
    agent.log_alpha.data.copy_(saved["log_alpha"].to(agent.device));agent.alpha_opt.load_state_dict(saved["alpha_opt"])
    agent.gradient_steps=int(saved["gradient_steps"]);b=agent.buffer
    for k in ("obs","act","rew","obs2","terminated","truncated"): getattr(b,k)[:]=saved["buffer"][k]
    b.ptr,b.size=int(saved["buffer"]["ptr"]),int(saved["buffer"]["size"]);b.rng.bit_generator.state=saved["buffer"]["rng"]
    agent.exploration.set_state(saved["exploration_rng"].cpu())


def env_state(env):
    return {"offset":env.offset,"ptr":env.ptr,"steps":env.steps,"composition":env.composition,"exposure":env.exposure,
            "date_rng":env.date_rng.bit_generator.state,"holdings_rng":env.holdings_rng.bit_generator.state}


def restore_env(env,s):
    env.offset,env.ptr,env.steps=int(s["offset"]),int(s["ptr"]),int(s["steps"]);env.composition=np.asarray(s["composition"]);env.exposure=float(s["exposure"])
    env.date_rng.bit_generator.state=s["date_rng"];env.holdings_rng.bit_generator.state=s["holdings_rng"]


def metrics(daily, weekly):
    r=daily.net_return.to_numpy();rf=daily.risk_free_return.to_numpy();ex=r-rf;years=len(r)/252
    wealth=np.exp(np.log1p(r).cumsum());peak=np.maximum.accumulate(np.r_[1.,wealth])[1:];dd=wealth/peak-1;q=np.quantile(ex,.05)
    downside=np.sqrt(np.mean(np.square(np.minimum(ex,0))))*np.sqrt(252); cagr=float(np.exp(np.log1p(r).sum()/years)-1)
    cash=weekly.cash_weight.to_numpy();eff=weekly[[c for c in weekly if c.startswith("effective_weight_")]].to_numpy()
    return {"risk_free_excess_sharpe":float(ex.mean()/ex.std(ddof=1)*np.sqrt(252)),"sortino":float(ex.mean()*252/downside),
            "cagr":cagr,"annualized_mean_excess_return":float(ex.mean()*252),"annualized_volatility":float(r.std(ddof=1)*np.sqrt(252)),
            "cvar95":float(ex[ex<=q].mean()),"maximum_drawdown":float(dd.min()),"calmar":float(cagr/abs(dd.min())),
            "annualized_turnover":float(weekly.turnover.sum()/years),"transaction_costs":float(daily.transaction_cost.sum()),
            "mean_risky_exposure":float((1-cash).mean()),"mean_cash":float(cash.mean()),"cash_above_90pct_week_fraction":float((cash>.9).mean()),
            "weight_hhi":float(np.square(eff).sum(axis=1).mean()),"mean_vustx":float(weekly.effective_weight_VUSTX.mean()),
            "terminal_wealth":float(wealth[-1]),
            "constraint_violations":int(weekly.get("constraint_violation",pd.Series(dtype=int)).sum()),
            "numerical_violations":int(weekly.get("numerical_violation",pd.Series(dtype=int)).sum()),
            "accounting_violations":int(weekly.get("accounting_violation",pd.Series(dtype=int)).sum())}


def evaluate(panel,config_id,treatment,action_fn):
    env=BakeoffEnv(panel,config_id,treatment,0,partition="validation",episode_decisions=10**9);obs=env.reset();daily=[];weekly=[]
    while True:
        action=action_fn(obs,env);nxt,reward,terminated,truncated,info=env.step(action);row=info["row"];eff=info["effective_weights"]
        rc=info["reward_components"]
        if rc is None:
            raise RuntimeError("learned policy produced an insolvency/numerical terminal")
        constraint_violation=int(not (np.isfinite(eff).all() and np.all(eff>=-1e-12) and np.isclose(eff.sum(),1,atol=1e-10)))
        numerical_violation=int(rc is None or not np.isfinite(info["net_returns"]).all())
        accounting_violation=int(not np.isclose((info["gross_returns"]-info["net_returns"]).sum(),info["cost"],atol=1e-12))
        weekly.append({"signal_date":panel["signals"][row],"execution_date":panel["executions"][row],"reward":reward,"turnover":info["turnover"],
                       "cash_weight":eff[-1],"exposure":1-eff[-1],**{f"effective_weight_{s}":eff[j] for j,s in enumerate(panel["sleeves"])},
                       "constraint_violation":constraint_violation,"numerical_violation":numerical_violation,
                       "accounting_violation":accounting_violation,**{f"component_{k}":v for k,v in rc.items()}})
        for j,d in enumerate(panel["dates"][info["start"]:info["end"]]):
            daily.append({"date":d,"decision_row":row,"gross_return":info["gross_returns"][j],"net_return":info["net_returns"][j],
                          "risk_free_return":panel["rf"][info["start"]+j],"transaction_cost":info["cost"] if j==0 else 0.0})
        if terminated: break
        obs=nxt
    return pd.DataFrame(daily),pd.DataFrame(weekly)


def load_actor(panel, state, seed=0):
    actor=Actor(panel["obs_dim"],13,(128,128)).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"));actor.load_state_dict(state);actor.eval()
    generator=torch.Generator(device=next(actor.parameters()).device);generator.manual_seed(seed)
    def act(obs):
        with torch.no_grad():
            x=torch.as_tensor(np.asarray(obs,np.float32),device=next(actor.parameters()).device).unsqueeze(0)
            return actor.sample(x,generator,True)[0][0].cpu().numpy()
    return actor,act


def run_job(panel,config_id,treatment,seed,teacher_path,resume):
    root=OUT/("runs_r0" if treatment=="R0" else "runs_r1");run_dir=root/f"{config_id}__seed{seed}";complete=run_dir/"run_complete.json"
    if complete.exists() and resume:
        meta=json.loads(complete.read_text(encoding="utf-8")); required=meta["files"]
        if meta["status"]=="complete" and all((run_dir/n).is_file() and digest(run_dir/n)==h for n,h in required.items()): return run_dir.name,"skipped_verified_complete"
        raise ValueError(f"completed run failed integrity: {run_dir.name}")
    if run_dir.exists() and any(run_dir.iterdir()) and not resume: raise ValueError(f"refuse overwrite {run_dir}")
    run_dir.mkdir(parents=True,exist_ok=True);spec=make_spec(panel,config_id,seed);agent=SAC(spec);agent.actor.load_state_dict(torch.load(teacher_path,map_location=agent.device,weights_only=True))
    atomic_json(run_dir/"run_status.json",{"status":"running","config_id":config_id,"treatment":treatment,"seed":seed,"resume":resume})
    env=BakeoffEnv(panel,config_id,treatment,seed,partition="training",episode_decisions=52);obs=env.reset();latest=run_dir/"latest_checkpoint.pt"
    run_hash=hashlib.sha256((digest(OUT/"config_registry.json")+panel["signature"]+config_id+treatment+str(seed)).encode()).hexdigest()
    loop={"env_steps":0,"elapsed_seconds":0.,"interval":{},"history":[]};started=time.perf_counter()
    if resume and latest.exists():
        saved=torch.load(latest,map_location=agent.device,weights_only=False)
        if saved.get("run_hash")!=run_hash or saved.get("schema")!="final_bakeoff_training_checkpoint/v1": raise ValueError("foreign/mismatched checkpoint")
        restore_agent(agent,saved["agent"]);restore_env(env,saved["env"]);obs=saved["obs"];loop=saved["loop"]
    while agent.gradient_steps<100000:
        action=agent.act(obs);nxt,reward,terminated,truncated,info=env.step(action)
        agent.buffer.add(obs,action,reward,nxt,terminated,truncated);loop["env_steps"]+=1
        obs=env.reset() if (terminated or truncated) else nxt
        rc=info["reward_components"] or {}
        for k,v in rc.items(): loop["interval"][k]=loop["interval"].get(k,0.)+float(v)
        loop["interval"]["environment_transitions"]=loop["interval"].get("environment_transitions",0)+1
        if agent.buffer.size<spec.learning_starts: continue
        st=agent.update()
        for k,v in st.items(): loop["interval"][k]=loop["interval"].get(k,0.)+float(v)
        loop["interval"]["updates"]=loop["interval"].get("updates",0)+1
        if agent.gradient_steps%10000: continue
        n=max(loop["interval"].get("updates",1),1);m=max(loop["interval"].get("environment_transitions",1),1)
        hist={"step":agent.gradient_steps,**{k:float(v/(m if k in rc or k=="environment_transitions" else n)) for k,v in loop["interval"].items()}}
        loop["history"].append(hist);loop["interval"]={};loop["elapsed_seconds"]+=time.perf_counter()-started
        atomic_torch(run_dir/f"actor_step_{agent.gradient_steps:06d}.pt",{k:v.detach().cpu() for k,v in agent.actor.state_dict().items()})
        atomic_torch(latest,{"schema":"final_bakeoff_training_checkpoint/v1","run_hash":run_hash,"agent":agent_state(agent),"env":env_state(env),"obs":obs,"loop":loop})
        started=time.perf_counter()
    loop["elapsed_seconds"]+=time.perf_counter()-started
    checkpoint_rows=[]
    for step in range(10000,100001,10000):
        state=torch.load(run_dir/f"actor_step_{step:06d}.pt",map_location=agent.device,weights_only=True);_,fn=load_actor(panel,state,seed)
        daily,weekly=evaluate(panel,config_id,treatment,lambda obs,env,fn=fn:fn(obs));mv=metrics(daily,weekly);checkpoint_rows.append({"checkpoint_step":step,**mv})
    pd.DataFrame(checkpoint_rows).to_csv(run_dir/"checkpoint_metrics.csv",index=False)
    actors=[]
    for step in (80000,90000,100000):
        state=torch.load(run_dir/f"actor_step_{step:06d}.pt",map_location=agent.device,weights_only=True);actors.append(load_actor(panel,state,seed+step)[1])
    daily,weekly=evaluate(panel,config_id,treatment,lambda obs,env:ensemble_actions([fn(obs) for fn in actors]))
    daily.to_parquet(run_dir/"ensemble_daily.parquet",index=False);weekly.to_parquet(run_dir/"ensemble_weekly.parquet",index=False)
    metric={"schema":"final_bakeoff_ensemble_metric/v1","config_id":config_id,"treatment":treatment,"seed":seed,"ensemble_steps":[80000,90000,100000],
            "fixed_100000_steps":True,"no_validation_checkpoint_selection":True,"elapsed_seconds":loop["elapsed_seconds"],**metrics(daily,weekly)}
    atomic_json(run_dir/"ensemble_metric.json",metric);pd.DataFrame(loop["history"]).to_csv(run_dir/"training_trajectory.csv",index=False)
    required_names=["ensemble_metric.json","ensemble_daily.parquet","ensemble_weekly.parquet","checkpoint_metrics.csv","training_trajectory.csv"]
    required_names += [f"actor_step_{step:06d}.pt" for step in range(10000,100001,10000)]
    files={n:digest(run_dir/n) for n in required_names}
    atomic_json(complete,{"status":"complete","run_hash":run_hash,"config_id":config_id,"treatment":treatment,"seed":seed,"files":files})
    atomic_json(run_dir/"run_status.json",{"status":"complete","config_id":config_id,"treatment":treatment,"seed":seed,"gradient_steps":100000})
    return run_dir.name,"complete"
