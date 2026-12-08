from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .common import CONFIGS, OUT, ROOT, SEEDS, SLEEVES, STEPS, atomic_json, digest, read_json
from .evaluate_runtime import _save_path, actor_actions, execute, load_actor, metrics, safe_effective


def _weekly_excess(d):
    x=d.copy();x["date"]=pd.to_datetime(x.date);iso=x.date.dt.isocalendar();x["week_key"]=list(zip(iso.year,iso.week))
    return x.groupby("week_key",sort=False).apply(lambda g:(1+g.net_return).prod()-(1+g.risk_free_return).prod(),include_groups=False).to_numpy(float)


def _sharpe(x):
    x=np.asarray(x,float);return np.mean(x,axis=-1)/np.std(x,axis=-1,ddof=1)*np.sqrt(52)


def _stationary(n,draws,mean_block,seed):
    rng=np.random.default_rng(seed);idx=np.empty((draws,n),np.int32);idx[:,0]=rng.integers(0,n,draws);p=1/mean_block
    for t in range(1,n):
        restart=rng.random(draws)<p;idx[:,t]=np.where(restart,rng.integers(0,n,draws),(idx[:,t-1]+1)%n)
    return idx


def inference(paths, plan):
    draws=plan["bootstrap"]["draws"];block=plan["bootstrap"]["expected_block_weeks"];seed=plan["bootstrap"]["rng_seed"]
    first=_weekly_excess(paths[(CONFIGS[0],"R0",SEEDS[0])]);idx=_stationary(len(first),draws,block,seed)
    tests={};contrast=[]
    for config in CONFIGS:
        arrays=[];points=[]
        for s in SEEDS:
            r1=_weekly_excess(paths[(config,"R1",s)]);r0=_weekly_excess(paths[(config,"R0",s)])
            if len(r1)!=len(first) or len(r0)!=len(first):raise RuntimeError("incomplete paired seed return vector")
            point=float(_sharpe(r1)-_sharpe(r0));points.append(point);arrays.append((_sharpe(r1[idx])-_sharpe(r0[idx])))
            contrast.append({"strategy":config,"seed":s,"r1_minus_r0_sharpe":point})
        boot=np.column_stack(arrays).mean(axis=1);point=float(np.mean(points));centered=boot-point
        p=float((1+np.sum(np.abs(centered)>=abs(point)))/(len(centered)+1))
        favorable=int(np.sum(np.asarray(points)>0));lo,hi=np.quantile(boot,[.025,.975])
        label=("SUPPORTED" if point>0 and lo>0 else "SUGGESTIVE BUT INCONCLUSIVE" if point>0 and favorable>=2 and lo<=0<=hi else
               "ADVERSE" if point<0 and favorable<=1 else "NO EVIDENCE")
        tests[config]={"role":"primary" if config==CONFIGS[0] else "predeclared_reward_robustness","paired_seed_differences":points,
          "mean_paired_difference":point,"favorable_seed_count":favorable,"percentile_ci95":[float(lo),float(hi)],"two_sided_centered_null_p":p,
          "interpretation":label,"draws":draws,"expected_block_weeks":block,"rng_seed":seed,
          "p_value_definition":"plus-one fraction of centered bootstrap deviations with absolute magnitude at least the observed absolute estimate"}
    return tests,pd.DataFrame(contrast)


def _targets_from_weekly(w):
    return w[[f"target_{s}" for s in SLEEVES]+["target_cash"]].to_numpy(float)


def mechanism(result,data,features,checkpoint_manifest):
    test=result["test"];paths=result["paths"];weeklies=result["weeklies"];summary=result["summary"]
    regime=[];decomp=[];ablations=[];matched=[];cross=[]
    train_z=features["signals"].loc[features["signals"].signal_date<="2013-12-31","z_t"];cuts=np.quantile(train_z,[1/3,2/3])
    z=test.z_t.to_numpy();bins=np.where(z<=cuts[0],"training_low",np.where(z<=cuts[1],"training_middle","training_high"))
    for config in CONFIGS:
      for s in SEEDS:
        for arm in ("R0","R1"):
          w=weeklies[(config,arm,s)];d=paths[(config,arm,s)];we=_weekly_excess(d)
          for b in ("training_low","training_middle","training_high"):
            m=bins==b
            row={"strategy":config,"arm":arm,"seed":s,"z_bucket":b,"training_z_lower":float(cuts[0]),"training_z_upper":float(cuts[1]),"weeks":int(m.sum()),
                 "mean_weekly_excess_return":float(we[m].mean()),"mean_cash":float(w.loc[m,"target_cash"].mean()),"mean_risky_exposure":float(1-w.loc[m,"target_cash"].mean()),
                 "mean_vustx":float(w.loc[m,"target_VUSTX"].mean()),"mean_turnover":float(w.loc[m,"turnover"].mean())}
            for sleeve in SLEEVES[:-1]:row[f"mean_{sleeve}"]=float(w.loc[m,f"target_{sleeve}"].mean())
            regime.append(row)
        r0=_targets_from_weekly(weeklies[(config,"R0",s)]);r1=_targets_from_weekly(weeklies[(config,"R1",s)])
        e0=1-r0[:,-1];e1=1-r1[:,-1];c0=r0[:,:13]/np.maximum(e0[:,None],1e-12);c1=r1[:,:13]/np.maximum(e1[:,None],1e-12)
        hybrids={"R1_exposure_R0_composition":np.c_[c0*e1[:,None],1-e1],"R0_exposure_R1_composition":np.c_[c1*e0[:,None],1-e0]}
        v0=c0[:,12];v1=c1[:,12];ind0=c0[:,:12]/np.maximum(c0[:,:12].sum(axis=1)[:,None],1e-12);ind1=c1[:,:12]/np.maximum(c1[:,:12].sum(axis=1)[:,None],1e-12)
        hybrids["R0_exposure_R1_vustx_R0_industries"]=np.c_[ind0*(1-v1)[:,None]*e0[:,None],v1*e0,1-e0]
        hybrids["R0_exposure_R0_vustx_R1_industries"]=np.c_[ind1*(1-v0)[:,None]*e0[:,None],v0*e0,1-e0]
        for name,target in hybrids.items():
            key=f"{config}__seed{s}__{name}";d,w=execute(key,target,data,test);_save_path(key,d,w);decomp.append({"strategy":config,"seed":s,"hybrid":name,**metrics(d,w)})
        m0=metrics(paths[(config,"R0",s)],weeklies[(config,"R0",s)]);m1=metrics(paths[(config,"R1",s)],weeklies[(config,"R1",s)])
        for name,factor in (("exposure_matched",m1["mean_risky_exposure"]/max(m0["mean_risky_exposure"],1e-12)),("volatility_matched",m1["annualized_volatility"]/max(m0["annualized_volatility"],1e-12))):
            d=paths[(config,"R0",s)].copy();d["net_return"]=d.risk_free_return+factor*(d.net_return-d.risk_free_return)
            matched.append({"strategy":config,"seed":s,"diagnostic":name,"scale_factor":factor,"not_tradable_portfolio":True,**metrics(d,weeklies[(config,"R0",s)].assign(turnover=0,cost_fraction=0))})

    device=torch.device(result["device"]);lookup={(r["config_id"],r["arm"],r["seed"],r["step"]):ROOT/r["path"] for r in checkpoint_manifest["checkpoints"]}
    ids=features["signals"].index[(features["signals"].execution_date>="2019-01-01")&(features["signals"].execution_date<="2025-12-31")].to_numpy();B=features["B"][ids];actual=features["zstd"][ids]
    lag=np.r_[0.,actual[:-1]];rng=np.random.default_rng(20260906);blocks=[actual[i:i+8] for i in range(0,len(actual),8)];shuf=np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
    for config in CONFIGS:
      for s in SEEDS:
        actors=[load_actor(lookup[(config,"R1",s,step)],device) for step in STEPS];base=_targets_from_weekly(weeklies[(config,"R1",s)])
        for variant,zinput in (("actual",actual),("training_mean",np.zeros_like(actual)),("one_week_lagged",lag),("eight_week_block_shuffled",shuf)):
            target=actor_actions(actors,B,zinput);key=f"{config}__R1__seed{s}__ablation_{variant}";d,w=execute(key,target,data,test);_save_path(key,d,w)
            ablations.append({"strategy":config,"seed":s,"variant":variant,"inference_time_distribution_shift":variant!="actual","mean_l1_target_difference_vs_actual":float(np.abs(target-base).sum(axis=1).mean()),**metrics(d,w)})
      for arm in ("R0","R1"):
        all_actors=[load_actor(lookup[(config,arm,s,step)],device) for s in SEEDS for step in STEPS];zin=np.zeros_like(actual) if arm=="R0" else actual
        target=actor_actions(all_actors,B,zin);key=f"{config}__{arm}__cross_seed_policy_ensemble";d,w=execute(key,target,data,test);_save_path(key,d,w)
        cross.append({"strategy":config,"arm":arm,"descriptive_only":True,"not_an_inferential_seed":True,**metrics(d,w)})
    return {"regime":pd.DataFrame(regime),"decomposition":pd.DataFrame(decomp),"ablations":pd.DataFrame(ablations),"matched":pd.DataFrame(matched),"cross_seed":pd.DataFrame(cross)}


def year_checkpoint_table():
    rows=[]
    for path in sorted((OUT/"paths").glob("Q*__daily.parquet")):
        key=path.name.removesuffix("__daily.parquet");parts=key.split("__")
        if len(parts)<4 or not (parts[2].startswith("seed") and (parts[3]=="ensemble" or parts[3].startswith("step"))):continue
        d=pd.read_parquet(path);d["date"]=pd.to_datetime(d.date)
        for year,g in d.groupby(d.date.dt.year):
            dummy=pd.DataFrame({"turnover":[0.],"cost_fraction":[0.]});m=metrics(g,dummy)
            rows.append({"strategy":parts[0],"arm":parts[1],"seed":int(parts[2][4:]),"checkpoint":parts[3],"year":int(year),**m})
    return pd.DataFrame(rows)
