from __future__ import annotations
import os
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from .common import *
from .panel_env import PortfolioEnv,action_to_effective,effective_to_action,ensemble_actions
from .conventional import conventional_targets
from experiments.final_rl_bakeoff.sac_runtime import Actor
torch.use_deterministic_algorithms(True)

def load_actor(path,device):
 a=Actor(60,13,(128,128)).to(device);a.load_state_dict(torch.load(path,map_location=device,weights_only=True));a.eval()
 for p in a.parameters():p.requires_grad_(False)
 return a
def act(actor,obs):
 with torch.inference_mode():
  x=torch.as_tensor(np.asarray(obs,np.float32),device=next(actor.parameters()).device).unsqueeze(0);return actor.sample(x,torch.Generator(device=x.device).manual_seed(0),True)[0][0].cpu().numpy()

def evaluate_actions(panel,partition,arm,name,action_fn):
 env=PortfolioEnv(panel,arm,0,partition);obs=env.reset();daily=[];weekly=[];wealth=1.;decision=0
 while True:
  action=action_fn(obs,decision);nxt,_,terminated,truncated,info=env.step(action);row=info["row"]
  for j,date in enumerate(panel["dates"][info["start"]:info["end"]]):
   wealth*=1+info["net"][j];weights=info["daily_weights"][j];daily.append({"strategy":name,"partition":partition,"date":date,"decision":decision,"gross_return":info["gross"][j],"net_return":info["net"][j],"risk_free_return":panel["rf"][info["start"]+j],"transaction_cost":info["cost"] if j==0 else 0.,"wealth":wealth,"risky_exposure":float(weights[:13].sum()),"cash_weight":weights[-1],**{f"weight_{s}":weights[k] for k,s in enumerate(SLEEVES)}})
  weekly.append({"strategy":name,"partition":partition,"signal_date":panel["signals"][row],"execution_date":panel["executions"][row],"holding_end_date":panel["dates"][info["end"]-1],"gross_return":float(np.prod(1+info["gross"])-1),"net_return":float(np.prod(1+info["net"])-1),"risk_free_return":float(np.prod(1+panel["rf"][info["start"]:info["end"]])-1),"ending_wealth":wealth,"turnover":info["turnover"],"cost_fraction":info["cost"],**{f"pretrade_{s}":info["pretrade"][k] for k,s in enumerate(SLEEVES)},"pretrade_cash":info["pretrade"][-1],**{f"target_{s}":info["target"][k] for k,s in enumerate(SLEEVES)},"target_cash":info["target"][-1],"z_t":panel["z_raw"][row]})
  decision+=1
  if terminated:break
  obs=nxt
 d,w=pd.DataFrame(daily),pd.DataFrame(weekly)
 if d.empty or not np.isfinite(d.select_dtypes("number")).all().all() or not np.isfinite(w.select_dtypes("number")).all().all():raise RuntimeError(f"nonfinite path {name}/{partition}")
 if abs(float(d.transaction_cost.sum()-w.cost_fraction.sum()))>1e-12 or abs(float(d.wealth.iloc[-1]-np.prod(1+d.net_return)))>1e-10:raise RuntimeError(f"accounting failure {name}/{partition}")
 if abs(w.iloc[0].pretrade_cash-1)>1e-12:raise RuntimeError(f"portfolio did not start from cash: {name}/{partition}")
 return d,w

def metrics(d,w):
 r=d.net_return.to_numpy(float);rf=d.risk_free_return.to_numpy(float);ex=r-rf;logex=np.log1p(r)-np.log1p(rf);years=len(r)/252.;wealth=np.cumprod(1+r);peak=np.maximum.accumulate(np.r_[1.,wealth])[1:];dd=wealth/peak-1;sd=ex.std(ddof=1);down=np.sqrt(np.mean(np.minimum(ex,0)**2))*np.sqrt(252);q=np.quantile(ex,.05);var=np.quantile(ex,.05)
 out={"rf_excess_sharpe":float(ex.mean()/sd*np.sqrt(252)) if sd>1e-15 else None,"sortino":float(ex.mean()*252/down) if down>1e-15 else None,"cagr":float(np.exp(np.log1p(r).sum()/years)-1),"annualized_arithmetic_return":float(r.mean()*252),"annualized_arithmetic_excess_return":float(ex.mean()*252),"annualized_log_excess_return":float(logex.mean()*252),"annualized_volatility":float(r.std(ddof=1)*np.sqrt(252)),"daily_var95_excess":float(var),"daily_cvar95_excess":float(ex[ex<=q].mean()),"downside_deviation":down,"maximum_drawdown":float(dd.min()),"calmar":float((np.exp(np.log1p(r).sum()/years)-1)/abs(dd.min())) if dd.min()<0 else None,"terminal_wealth":float(wealth[-1]),"annualized_turnover":float(w.turnover.sum()/years),"total_transaction_cost":float(w.cost_fraction.sum()),"mean_cash":float(d.cash_weight.mean()),"mean_risky_exposure":float(d.risky_exposure.mean()),"mean_vustx":float(d.weight_VUSTX.mean()) if "weight_VUSTX" in d else None,"weight_hhi":float(np.square(d[[f"weight_{s}" for s in SLEEVES]].to_numpy()).sum(axis=1).mean()) if "weight_VUSTX" in d else None,"cash_above_90pct":float((d.cash_weight>.9).mean()),"daily_observations":len(d),"weekly_decisions":len(w)}
 return out

def run_all(panel,stage1,data):
 pathroot=OUT/"paths";pathroot.mkdir(parents=True,exist_ok=True);device=torch.device("cuda" if torch.cuda.is_available() else "cpu");summ=[];checkpoint=[]
 for partition in ("validation","test"):
  for arm in ARMS:
   for seed in SEEDS:
    run=OUT/"runs"/f"Q0__{arm}__seed{seed}";actors={step:load_actor(run/f"actor_step_{step:06d}.pt",device) for step in STEPS}
    for step,a in actors.items():
     name=f"Q0_{arm}_seed{seed}_step{step}";d,w=evaluate_actions(panel,partition,arm,name,lambda obs,i,a=a:act(a,obs));d.to_parquet(pathroot/f"{name}__{partition}__daily.parquet",index=False);w.to_parquet(pathroot/f"{name}__{partition}__weekly.parquet",index=False);checkpoint.append({"strategy":"Q0","arm":arm,"seed":seed,"checkpoint":step,"partition":partition,**metrics(d,w)})
    selected=[actors[x] for x in ENSEMBLE];name=f"Q0_{arm}_seed{seed}_ensemble";d,w=evaluate_actions(panel,partition,arm,name,lambda obs,i,A=selected:ensemble_actions([act(a,obs) for a in A]));d.to_parquet(pathroot/f"{name}__{partition}__daily.parquet",index=False);w.to_parquet(pathroot/f"{name}__{partition}__weekly.parquet",index=False);summ.append({"strategy":"Q0","arm":arm,"seed":seed,"aggregation":"80k_90k_100k_effective_weight_ensemble","partition":partition,**metrics(d,w)})
  for arm in ARMS:
   cross=[load_actor(OUT/"runs"/f"Q0__{arm}__seed{seed}"/f"actor_step_{step:06d}.pt",device) for seed in SEEDS for step in ENSEMBLE];name=f"Q0_{arm}_cross_seed_policy_ensemble";d,w=evaluate_actions(panel,partition,arm,name,lambda obs,i,A=cross:ensemble_actions([act(a,obs) for a in A]));d.to_parquet(pathroot/f"{name}__{partition}__daily.parquet",index=False);w.to_parquet(pathroot/f"{name}__{partition}__weekly.parquet",index=False);summ.append({"strategy":"Q0","arm":arm,"seed":None,"aggregation":"descriptive_cross_seed_policy_ensemble_not_inference_unit","partition":partition,**metrics(d,w)})
  for name,target in conventional_targets(panel,stage1,data,partition).items():
   d,w=evaluate_actions(panel,partition,"R0",name,lambda obs,i,T=target:effective_to_action(T[i]));d.to_parquet(pathroot/f"{name}__{partition}__daily.parquet",index=False);w.to_parquet(pathroot/f"{name}__{partition}__weekly.parquet",index=False);summ.append({"strategy":name,"arm":"CONVENTIONAL","seed":None,"aggregation":"deterministic","partition":partition,**metrics(d,w)})
  # Published frictionless indexes; clearly separated from traded strategies.
  calendar=pd.DatetimeIndex(pd.read_parquet(pathroot/f"Q0_R0_seed11_ensemble__{partition}__daily.parquet").date);rf=data["factors"].risk_free_return.reindex(calendar);market=data["factors"].market_total_return.reindex(calendar)
  for name,r in (("FF_total_market",market),("risk_free_cash",rf)):
   wealth=np.cumprod(1+r.to_numpy());d=pd.DataFrame({"strategy":name,"partition":partition,"date":calendar,"decision":-1,"gross_return":r.to_numpy(),"net_return":r.to_numpy(),"risk_free_return":rf.to_numpy(),"transaction_cost":0.,"wealth":wealth,"risky_exposure":0. if name=="risk_free_cash" else 1.,"cash_weight":1. if name=="risk_free_cash" else 0.})
   iso=d.date.dt.isocalendar();d["week_key"]=list(zip(iso.year,iso.week));wr=[]
   for _,g in d.groupby("week_key",sort=False):wr.append({"strategy":name,"partition":partition,"signal_date":pd.NaT,"execution_date":g.date.iloc[0],"holding_end_date":g.date.iloc[-1],"gross_return":float(np.prod(1+g.gross_return)-1),"net_return":float(np.prod(1+g.net_return)-1),"risk_free_return":float(np.prod(1+g.risk_free_return)-1),"ending_wealth":float(g.wealth.iloc[-1]),"turnover":0.,"cost_fraction":0.})
   d=d.drop(columns="week_key");w=pd.DataFrame(wr);d.to_parquet(pathroot/f"{name}__{partition}__daily.parquet",index=False);w.to_parquet(pathroot/f"{name}__{partition}__weekly.parquet",index=False);summ.append({"strategy":name,"arm":"PUBLISHED_INDEX","seed":None,"aggregation":"frictionless","partition":partition,**metrics(d,w)})
 summary=pd.DataFrame(summ);check=pd.DataFrame(checkpoint);summary.to_csv(OUT/"portfolio_summary.csv",index=False);check.to_csv(OUT/"checkpoint_level_results.csv",index=False);summary[(summary.strategy=="Q0")&summary.seed.notna()].to_csv(OUT/"seed_level_results.csv",index=False)
 expected_checkpoint_rows=2*len(ARMS)*len(SEEDS)*len(STEPS)
 if len(check)!=expected_checkpoint_rows or len(summary[(summary.strategy=="Q0")&summary.seed.notna()])!=2*len(ARMS)*len(SEEDS):raise RuntimeError("evaluation result-count integrity failure")
 atomic_json(OUT/"evaluation_complete.json",{"schema":"final_methodology_evaluation/v1","status":"COMPLETE","device":str(device),"checkpoint_rows":len(check),"seed_rows":int(len(summary[(summary.strategy=="Q0")&summary.seed.notna()])),"paths":len(list(pathroot.glob("*.parquet"))),"validation_completed_before_test":True})
