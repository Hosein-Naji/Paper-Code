from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from .actor_eval import FrozenActor
from .common import ARMS, CONFIGS, DEV_END, OUT, ROOT, SEEDS, SLEEVES, STEPS, TEST_END, TEST_START, atomic_json, digest, rel


def safe_effective(action) -> np.ndarray:
    a=np.asarray(action,float).reshape(-1)
    if len(a)!=14 or not np.isfinite(a).all(): raise RuntimeError("invalid actor action")
    c=np.clip(a[:13],0,None); c=c/c.sum() if c.sum()>1e-12 else np.full(13,1/13)
    e=float(np.clip(a[13],0,1)); w=np.r_[c*e,1-e]
    return w/w.sum()


def effective_to_action(w) -> np.ndarray:
    w=np.clip(np.asarray(w,float),0,None); w/=w.sum(); e=float(w[:13].sum())
    c=w[:13]/e if e>1e-12 else np.full(13,1/13)
    return np.r_[c,e]


def average_actions(actions) -> np.ndarray:
    return effective_to_action(np.mean([safe_effective(x) for x in actions],axis=0))


def load_actor(path: Path, device) -> FrozenActor:
    actor=FrozenActor().to(device)
    state=torch.load(path,map_location=device,weights_only=True)
    actor.load_state_dict(state,strict=True); actor.eval()
    for p in actor.parameters(): p.requires_grad_(False)
    return actor


def actor_actions(actors, B, z_input) -> np.ndarray:
    device=next(actors[0].parameters()).device; prior=np.r_[np.full(13,1/13),0.0]; out=[]
    with torch.inference_mode():
        for i in range(len(B)):
            obs=np.r_[B[i],np.zeros(28),z_input[i],prior].astype(np.float32)
            tensor=torch.as_tensor(obs,device=device).unsqueeze(0)
            actions=[a.deterministic_action(tensor)[0].cpu().numpy() for a in actors]
            action=average_actions(actions); out.append(safe_effective(action)); prior=action
    return np.asarray(out)


def _gmv(cov) -> np.ndarray:
    caps=np.r_[np.full(12,.2),1.]; x0=np.minimum(np.full(13,1/13),caps);x0/=x0.sum()
    scale=max(float(np.diag(cov).mean()),1e-18)
    result=minimize(lambda w:float(w@(cov/scale)@w),x0,method="SLSQP",bounds=list(zip(np.zeros(13),caps)),
                    constraints={"type":"eq","fun":lambda w:w.sum()-1},options={"ftol":1e-12,"maxiter":1500})
    if not result.success: raise RuntimeError(f"GMV failure: {result.message}")
    w=np.clip(result.x,0,caps);w/=w.sum()
    if abs(w.sum()-1)>1e-9 or (w>caps+1e-8).any(): raise RuntimeError("GMV constraint failure")
    return np.r_[w,0.]


def _weekly_returns(frame):
    iso=frame.index.isocalendar();key=pd.Series(list(zip(iso.year,iso.week)),index=frame.index);rows=[]
    for positions in key.groupby(key,sort=False).groups.values():
        ix=pd.DatetimeIndex(positions); row=(1+frame.loc[ix]).prod()-1;row.name=ix[-1];rows.append(row)
    return pd.DataFrame(rows)


def benchmark_targets(data, features, test) -> dict:
    signals=pd.DatetimeIndex(test.signal_date); u1=data["u1"]
    c0=np.asarray([_gmv(LedoitWolf().fit(u1.loc[:t].tail(252)).covariance_) for t in signals])
    weekly=_weekly_returns(u1); train=weekly.index<=pd.Timestamp("2013-12-31")
    p=pd.DataFrame(features["p"],index=pd.DatetimeIndex(features["signals"].signal_date)); common=weekly.index.intersection(p.index[p.index<=pd.Timestamp("2013-12-31")])
    pooled=LedoitWolf().fit(weekly.loc[common]).covariance_; state=[]
    for j in range(2):
        arr=weekly.loc[common].to_numpy();w=p.loc[common,j].to_numpy();w/=w.sum();mu=w@arr
        cov=((arr-mu)*w[:,None]).T@(arr-mu);state.append(.75*cov+.25*pooled)
    state=np.asarray(state); z=pd.Series(features["z"],index=features["signals"].signal_date)
    c1=[]; pair=[]
    for t in signals:
        roll=LedoitWolf().fit(weekly.loc[:t].tail(52)).covariance_
        pair.append(_gmv(roll));c1.append(_gmv(.75*roll+.25*((1-z[t])*state[0]+z[t]*state[1])))
    def band(x):
        out=[];prev=None
        for target in x:
            if prev is not None and np.abs(target-prev).sum()<.02:target=prev.copy()
            out.append(target);prev=target
        return np.asarray(out)
    ew=np.r_[np.full(13,1/13),0.]; sixty=np.r_[np.full(12,.05),.4,0.]
    return {"C0_GMV_U1":c0,"C1_S1_U1":band(c1),"S1_C0_pair":band(pair),
            "U1_equal_weight":np.tile(ew,(len(test),1)),"weekly_60_40":np.tile(sixty,(len(test),1))}


def execute(name, targets, data, test) -> tuple[pd.DataFrame,pd.DataFrame]:
    u1=data["u1"].loc[:TEST_END];rf=data["factors"].risk_free_return.reindex(u1.index)
    positions=pd.Series(np.arange(len(u1)),index=u1.index); risky=np.zeros(13);cash=1.;wealth=1.;daily=[];weekly=[]
    executions=pd.DatetimeIndex(test.execution_date)
    for j,(target,ex) in enumerate(zip(np.asarray(targets,float),executions)):
        if len(target)!=14 or not np.isfinite(target).all() or (target< -1e-12).any() or abs(target.sum()-1)>1e-9: raise RuntimeError(f"constraint violation {name}")
        start=int(positions.loc[ex]); end=int(positions.loc[executions[j+1]]) if j+1<len(executions) else int(positions.index.searchsorted(pd.Timestamp(TEST_END),side="right"))
        pre=np.r_[risky,cash];turnover=float(np.abs(target[:13]-risky).sum());cost=.001*turnover;wealth_before=wealth;wealth*=1-cost
        row={"strategy":name,"signal_date":test.signal_date.iloc[j],"execution_date":ex,"turnover":turnover,"cost_fraction":cost,"wealth_before_trade":wealth_before,"wealth_after_cost":wealth,
             "pretrade_cash":cash,"target_cash":target[-1],"z_t":test.z_t.iloc[j]}
        for k,s in enumerate(SLEEVES):row[f"pretrade_{s}"]=risky[k];row[f"target_{s}"]=target[k]
        risky=target[:13].copy();cash=float(target[-1])
        for q in range(start,end):
            date=u1.index[q];ar=u1.iloc[q].to_numpy(float);cr=float(rf.iloc[q]);prior=wealth;rb=risky.copy();cb=cash
            gross=float(rb@ar+cb*cr);wealth*=1+gross;net=wealth/prior-1
            denom=1+gross
            if denom<=0:raise RuntimeError(f"insolvency {name} {date}")
            risky=risky*(1+ar)/denom;cash=cash*(1+cr)/denom
            daily.append({"strategy":name,"date":date,"decision":j,"gross_return":gross,"net_return":net,"risk_free_return":cr,
                          "transaction_cost":cost if q==start else 0.,"wealth":wealth,"risky_exposure":float(rb.sum()),"cash_weight":cb,
                          **{f"weight_{s}":rb[k] for k,s in enumerate(SLEEVES)}})
        weekly.append(row)
    d,w=pd.DataFrame(daily),pd.DataFrame(weekly)
    if d.empty or pd.to_datetime(d.date).min()<pd.Timestamp(TEST_START) or pd.to_datetime(d.date).max()>pd.Timestamp(TEST_END):raise RuntimeError(f"date violation {name}")
    if not np.isfinite(d.select_dtypes("number")).all().all() or not np.isfinite(w.select_dtypes("number")).all().all():raise RuntimeError(f"nonfinite path {name}")
    if abs(float(d.wealth.iloc[-1])-wealth)>1e-12 or abs(float(d.transaction_cost.sum()-w.cost_fraction.sum()))>1e-12:raise RuntimeError(f"accounting violation {name}")
    return d,w


def execute_index(name, series, rf, calendar) -> tuple[pd.DataFrame,pd.DataFrame]:
    # Descriptive factor/cash benchmarks are frictionless published return series, not U1 trading strategies.
    r=series.reindex(calendar).to_numpy(float);f=rf.reindex(calendar).to_numpy(float);wealth=np.cumprod(1+r)
    d=pd.DataFrame({"strategy":name,"date":calendar,"decision":-1,"gross_return":r,"net_return":r,"risk_free_return":f,"transaction_cost":0.,"wealth":wealth,
                    "risky_exposure":0. if name=="risk_free_cash" else 1.,"cash_weight":1. if name=="risk_free_cash" else 0.})
    return d,pd.DataFrame([{"strategy":name,"signal_date":pd.NaT,"execution_date":calendar[0],"turnover":0.,"cost_fraction":0.}])


def metrics(d,w) -> dict:
    r=d.net_return.to_numpy(float);rf=d.risk_free_return.to_numpy(float);ex=r-rf;logex=np.log1p(r)-np.log1p(rf);years=len(r)/252
    wealth=np.cumprod(1+r);peak=np.maximum.accumulate(np.r_[1.,wealth])[1:];dd=wealth/peak-1;sd=ex.std(ddof=1);down=np.sqrt(np.mean(np.minimum(ex,0)**2))*np.sqrt(252);q=np.quantile(ex,.05)
    target_cols=[f"target_{s}" for s in SLEEVES if f"target_{s}" in w]; risky_cols=[f"weight_{s}" for s in SLEEVES if f"weight_{s}" in d]
    result={"risk_free_excess_sharpe":float(ex.mean()/sd*np.sqrt(252)) if sd>1e-15 else None,"sortino":float(ex.mean()*252/down) if down>1e-15 else None,
      "cagr":float(np.exp(np.log1p(r).sum()/years)-1),"annualized_arithmetic_excess_return":float(ex.mean()*252),"annualized_log_excess_return":float(logex.mean()*252),
      "annualized_volatility":float(r.std(ddof=1)*np.sqrt(252)),"daily_empirical_cvar95_excess":float(ex[ex<=q].mean()),"maximum_drawdown":float(dd.min()),
      "calmar":float((np.exp(np.log1p(r).sum()/years)-1)/abs(dd.min())) if dd.min()<0 else None,"terminal_wealth":float(wealth[-1]),
      "annualized_turnover":float(w.turnover.sum()/years),"total_transaction_cost":float(w.cost_fraction.sum()),"mean_risky_exposure":float(d.risky_exposure.mean()),
      "mean_cash":float(d.cash_weight.mean()),"mean_vustx":float(d.get("weight_VUSTX",pd.Series([np.nan])).mean()),
      "weight_hhi":float(np.square(d[risky_cols].to_numpy()).sum(axis=1).mean()) if risky_cols else None,"cash_above_90pct_frequency":float((d.cash_weight>.9).mean()),
      "daily_observations":len(d),"weekly_decisions":len(w)}
    for sleeve in SLEEVES:
        result[f"mean_{sleeve}"]=float(d[f"weight_{sleeve}"].mean()) if f"weight_{sleeve}" in d else None
    return result


def _save_path(key,d,w):
    path=OUT/"paths";path.mkdir(parents=True,exist_ok=True);d.to_parquet(path/f"{key}__daily.parquet",index=False);w.to_parquet(path/f"{key}__weekly.parquet",index=False)


def run_evaluation(data,features,checkpoint_manifest):
    test=features["signals"].loc[(features["signals"].execution_date>=TEST_START)&(features["signals"].execution_date<=TEST_END)].reset_index(drop=True)
    ids=features["signals"].index[(features["signals"].execution_date>=TEST_START)&(features["signals"].execution_date<=TEST_END)].to_numpy()
    B=features["B"][ids];z=features["zstd"][ids];device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cp_lookup={(r["config_id"],r["arm"],r["seed"],r["step"]):ROOT/r["path"] for r in checkpoint_manifest["checkpoints"]}
    summary=[];seed_rows=[];checkpoint_rows=[];paths={};weeklies={}
    for config in CONFIGS:
      for arm in ARMS:
       zin=np.zeros_like(z) if arm=="R0" else z
       for seed in SEEDS:
        actors=[load_actor(cp_lookup[(config,arm,seed,step)],device) for step in STEPS]
        targets=actor_actions(actors,B,zin);key=f"{config}__{arm}__seed{seed}__ensemble"
        d,w=execute(key,targets,data,test);_save_path(key,d,w);paths[(config,arm,seed)]=d;weeklies[(config,arm,seed)]=w
        row={"strategy":config,"arm":arm,"seed":seed,"aggregation":"checkpoint_effective_weight_mean",**metrics(d,w)};summary.append(row);seed_rows.append(row)
        for actor,step in zip(actors,STEPS):
            ct=actor_actions([actor],B,zin);ck=f"{config}__{arm}__seed{seed}__step{step}"
            cd,cw=execute(ck,ct,data,test);_save_path(ck,cd,cw)
            checkpoint_rows.append({"strategy":config,"arm":arm,"seed":seed,"checkpoint_step":step,**metrics(cd,cw)})
    benchmarks=benchmark_targets(data,features,test);benchmark_rows=[]
    for name,target in benchmarks.items():
        d,w=execute(name,target,data,test);_save_path(name,d,w);row={"strategy":name,"arm":"BENCHMARK","seed":None,"aggregation":"deterministic",**metrics(d,w)};summary.append(row);benchmark_rows.append(row);paths[(name,"BENCHMARK",0)]=d;weeklies[(name,"BENCHMARK",0)]=w
    cal=paths[(CONFIGS[0],"R0",SEEDS[0])].date
    for name,series in (("FF_total_market",data["factors"].market_total_return),("risk_free_cash",data["factors"].risk_free_return)):
        d,w=execute_index(name,series,data["factors"].risk_free_return,pd.DatetimeIndex(cal));_save_path(name,d,w);row={"strategy":name,"arm":"BENCHMARK","seed":None,"aggregation":"published_index_frictionless",**metrics(d,w)};summary.append(row);benchmark_rows.append(row)
    return {"test":test,"summary":pd.DataFrame(summary),"seeds":pd.DataFrame(seed_rows),"checkpoints":pd.DataFrame(checkpoint_rows),
            "benchmarks":pd.DataFrame(benchmark_rows),"paths":paths,"weeklies":weeklies,"device":str(device)}
