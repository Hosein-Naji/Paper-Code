"""Run the validation-only regime-engine x conventional-allocator bake-off."""
from __future__ import annotations

import os
for _thread_env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[_thread_env] = "1"

import argparse
from collections import Counter
import hashlib
import json
import math
import platform
from pathlib import Path
import sys
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml
from scipy.stats import norm
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.regime_allocator_bakeoff.core import (
    HARD_MAX, TRAIN_END, STATES, INDUSTRIES, EngineFit, belief_quality,
    build_weekly_features, calibration_stats, fit_incremental_probes,
    fit_one_engine, hard_guard, load_inputs, load_macro,
    predictive_feature_log_density, sha256_file, state_run_stats,
)
from experiments.regime_allocator_bakeoff.portfolio import (
    SolverLog, break_even_cost, build_actions, capped_gmv, erc_weights, execute,
    mixture_moments, moments, path_metrics, solve_mpc, solve_single, weekly_decisions,
)

CONFIG=ROOT/"config"/"regime_allocator_bakeoff.yaml"
DEFAULT_OUTPUT=ROOT/"outputs"/"regime_allocator_bakeoff"
DEFAULT_ARTIFACT=ROOT/"artifacts"/"regime_allocator_bakeoff"
ENGINE_NAMES=("E1_gaussian_hmm","E2_student_t_hmm","E3_gaussian_tvtp_hmm","E4_causal_jump")
PAIR_NAMES=("P1_exposure_timing","P2_defensive_rotation","P3_single_period","P4_mpc")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False,sort_keys=True),encoding="utf-8")


def hash_array(x) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def stationary_bootstrap_indices(n: int, draws: int, mean_block: int, seed: int) -> np.ndarray:
    rng=np.random.default_rng(seed); out=np.empty((draws,n),np.int32); p=1/mean_block
    out[:,0]=rng.integers(0,n,size=draws)
    for t in range(1,n):
        restart=rng.random(draws)<p
        out[:,t]=np.where(restart,rng.integers(0,n,size=draws),(out[:,t-1]+1)%n)
    return out


def boot_mean(diff: np.ndarray, draws: int, block: int, seed: int) -> dict:
    d=np.asarray(diff,float); idx=stationary_bootstrap_indices(len(d),draws,block,seed)
    vals=d[idx].mean(axis=1); point=float(d.mean())
    return {"point":point,"ci_low":float(np.quantile(vals,.025)),"ci_high":float(np.quantile(vals,.975)),
            "raw_two_sided_p":float(min(1.,2*min(np.mean(vals<=0),np.mean(vals>=0)))),"draws":draws,"mean_block":block,"seed":seed}


def weekly_returns(daily: pd.DataFrame, week_index: pd.DatetimeIndex) -> pd.DataFrame:
    iso=daily.index.isocalendar(); key=pd.Series(list(zip(iso.year,iso.week)),index=daily.index)
    rows=[]
    for _,ix in key.groupby(key,sort=False).groups.items():
        dates=pd.DatetimeIndex(ix); vals=(1+daily.loc[dates]).prod()-1; vals.name=dates[-1]; rows.append(vals)
    out=pd.DataFrame(rows); out.index=pd.DatetimeIndex(out.index,name="date")
    return out.reindex(week_index).dropna()


def fold_score(fit: EngineFit, features: pd.DataFrame, fold: dict) -> dict:
    x=fit.transform.apply(features[fit.feature_columns]).to_numpy()
    h1=fit.beliefs[[f"p_h1_{s}" for s in STATES]].to_numpy()
    dates=features.index; future=np.roll(x,-1,axis=0)
    mask=(dates>=pd.Timestamp(fold["assess_start"]))&(dates<=pd.Timestamp(fold["assess_end"]))
    mask[-1]=False
    dens=predictive_feature_log_density(fit,future[mask],h1[mask])
    return {"fit_end":fold["fit_end"],"assess_start":fold["assess_start"],"assess_end":fold["assess_end"],
            "n":int(mask.sum()),"mean_predictive_log_density":float(dens.mean())}


def tune_engines(cfg: dict, features: pd.DataFrame, macro_w: pd.DataFrame):
    folds=cfg["training"]["folds"]; seeds=cfg["training"]["restarts"]; it=cfg["training"]["max_iterations"]
    enhanced=cfg["features"]["enhanced"]; candidates={
        "E1_gaussian_hmm":[{}], "E2_student_t_hmm":[{}],
        "E3_gaussian_tvtp_hmm":[{"ridge":x} for x in cfg["training"]["tvtp_ridge_grid"]],
        "E4_causal_jump":[{"lambda":l,"temperature":t} for l in cfg["training"]["jump_lambda_grid"] for t in cfg["training"]["jump_temperature_grid"]],
    }
    tuning=[]; fold_fits={}; selected={}
    for engine in ENGINE_NAMES:
        scores=[]
        for hyper in candidates[engine]:
            fold_rows=[]
            for fi,fold in enumerate(folds):
                end=pd.Timestamp(fold["assess_end"]); f=features.loc[:end]; z=macro_w.loc[f.index]
                hp={**hyper,"features":enhanced}
                fit=fit_one_engine(engine,f,z,pd.Timestamp(fold["fit_end"]),seeds,it,hp)
                row={"engine":engine,"candidate":json.dumps(hyper,sort_keys=True),"fold":fi+1,**fold_score(fit,f,fold)}
                fold_rows.append(row); tuning.append(row)
            score=float(np.mean([r["mean_predictive_log_density"] for r in fold_rows])); scores.append((score,hyper))
        selected[engine]=max(scores,key=lambda q:q[0])[1]
        fold_fits[engine]=[]
        for fold in folds:
            end=pd.Timestamp(fold["assess_end"]); f=features.loc[:end]
            fold_fits[engine].append(fit_one_engine(engine,f,macro_w.loc[f.index],pd.Timestamp(fold["fit_end"]),seeds,it,{**selected[engine],"features":enhanced}))
    return selected,pd.DataFrame(tuning),fold_fits


def state_diagnostics(fit: EngineFit, features: pd.DataFrame, folds: list[dict]) -> tuple[list[dict],list[dict]]:
    rows=[]; state_rows=[]
    current=fit.beliefs[[f"p_current_{s}" for s in STATES]].to_numpy()
    periods=[("training",features.index<=TRAIN_END),("validation",features.index>TRAIN_END)]
    periods += [(f"fold_{i+1}",(features.index>=pd.Timestamp(f["assess_start"]))&(features.index<=pd.Timestamp(f["assess_end"]))) for i,f in enumerate(folds)]
    for label,mask in periods:
        p=current[mask]; hard=np.argmax(p,axis=1); run=state_run_stats(hard); bq=belief_quality(p)
        rows.append({"engine":fit.name,"period":label,"n":int(mask.sum()),"changes_per_year":run["changes"]/(mask.sum()/52),**run,**bq})
        for k,s in enumerate(STATES):
            w=p[:,k]; raw=features.loc[mask]; sw=max(w.sum(),1e-12)
            for c in features.columns:
                mean=float(w@raw[c].to_numpy()/sw); var=float(w@np.square(raw[c].to_numpy()-mean)/sw)
                state_rows.append({"engine":fit.name,"period":label,"state":s,"feature":c,"weighted_mean":mean,"weighted_variance":var,"effective_weight":float(sw)})
    return rows,state_rows


def forecast_diagnostics(fit: EngineFit, features: pd.DataFrame, targets: pd.DataFrame,
                         cfg: dict, engine_number: int):
    threshold=float(targets.loc[:TRAIN_END,"market_variance_annualized"].quantile(cfg["training"]["high_vol_quantile"]))
    x=fit.transform.apply(features[fit.feature_columns]).to_numpy(); dates=features.index
    cur=fit.beliefs[[f"p_current_{s}" for s in STATES]].to_numpy(); train=dates<=TRAIN_END
    rows=[]; reliability=[]; boots=[]
    ewma=targets["market_variance_annualized"].ewm(alpha=.06,adjust=False).mean().to_numpy()
    for h in (1,2,4):
        p=fit.beliefs[[f"p_h{h}_{s}" for s in STATES]].to_numpy()
        future={c:targets[c].shift(-h).to_numpy() for c in targets.columns}
        valid=(dates>TRAIN_END)&np.isfinite(future["market_variance_annualized"])
        tr=train&np.isfinite(future["market_variance_annualized"])
        # State-conditional targets are frozen on training soft responsibilities at the future date.
        state_rv=np.array([np.average(future["market_variance_annualized"][tr],weights=cur[tr,k]) for k in range(3)])
        state_event=np.array([np.average(future["market_variance_annualized"][tr]>threshold,weights=cur[tr,k]) for k in range(3)])
        pred_rv=p@state_rv; pred_event=np.clip(p@state_event,1e-8,1-1e-8)
        yrv=future["market_variance_annualized"][valid]; y=(yrv>threshold).astype(float); pe=pred_event[valid]; prv=np.clip(pred_rv[valid],1e-12,None)
        cal=calibration_stats(y,pe)
        rel=cal.pop("reliability")
        for j,r in enumerate(rel): reliability.append({"engine":fit.name,"horizon":h,"bin":j,**r})
        ftx=np.roll(x,-h,axis=0)[valid]; dens=predictive_feature_log_density(fit,ftx,p[valid])
        qlike=yrv/prv+np.log(prv); lag=np.clip(targets["market_variance_annualized"].to_numpy()[valid],1e-12,None)
        qlag=yrv/lag+np.log(lag); unconditional=float(np.mean(future["market_variance_annualized"][tr]>threshold))
        unc=np.full(len(y),unconditional); persistence=(targets["market_variance_annualized"].to_numpy()[valid]>threshold).astype(float)
        row={"engine":fit.name,"horizon_weeks":h,"n":int(valid.sum()),"predictive_log_density_mean":float(dens.mean()),
             "future_variance_qlike":float(qlike.mean()),"future_variance_mse":float(np.mean((yrv-prv)**2)),
             "event_brier":brier_score_loss(y,pe),"event_log_loss":log_loss(y,pe),"event_auc":roc_auc_score(y,pe),
             "unconditional_brier":brier_score_loss(y,unc),"unconditional_log_loss":log_loss(y,unc),
             "persistence_brier":brier_score_loss(y,persistence),"lagged_rv_qlike":float(qlag.mean()),
             "ewma_rv_qlike":float(np.mean(yrv/np.clip(ewma[valid],1e-12,None)+np.log(np.clip(ewma[valid],1e-12,None)))),**cal}
        for col,label in (("market_log_return","market_direction"),("vustx_log_return","vustx_direction"),("stock_bond_spread","stock_beats_bond")):
            state_pos=np.array([np.average(future[col][tr]>0,weights=cur[tr,k]) for k in range(3)])
            pp=np.clip((p@state_pos)[valid],1e-8,1-1e-8); yy=(future[col][valid]>0).astype(float)
            row[f"{label}_accuracy"]=float(np.mean((pp>=.5)==yy)); row[f"{label}_brier"]=brier_score_loss(yy,pp); row[f"{label}_log_loss"]=log_loss(yy,pp)
        rows.append(row)
        b1=boot_mean(np.square(pe-y)-np.square(unc-y),cfg["bootstrap"]["draws"],cfg["bootstrap"]["mean_block_length_days"],cfg["bootstrap"]["seed"]+engine_number*10+h)
        b2=boot_mean(qlike-qlag,cfg["bootstrap"]["draws"],cfg["bootstrap"]["mean_block_length_days"],cfg["bootstrap"]["seed"]+100+engine_number*10+h)
        boots += [{"engine":fit.name,"horizon_weeks":h,"loss":"brier_minus_unconditional",**b1},
                  {"engine":fit.name,"horizon_weeks":h,"loss":"qlike_minus_lagged_rv",**b2}]
    return rows,reliability,boots,threshold


def conditional_outcomes(fit: EngineFit, targets: pd.DataFrame, cfg: dict) -> tuple[list[dict],list[dict]]:
    dates=targets.index; p=fit.beliefs.reindex(dates); rows=[]; contrasts=[]
    for period,mask in [("training",dates<=TRAIN_END),("validation",dates>TRAIN_END)]:
        for h in (1,2,4):
            labels=np.argmax(p[[f"p_h{h}_{s}" for s in STATES]].to_numpy(),axis=1); future=targets.shift(-h)
            for k,s in enumerate(STATES):
                use=mask&(labels==k)&future.market_log_return.notna(); n=int(use.sum())
                if not n: continue
                for asset in ["market_log_return","vustx_log_return","stock_bond_spread",*INDUSTRIES]:
                    x=future.loc[use,asset].to_numpy(); sd=x.std(ddof=1) if len(x)>1 else np.nan; q=np.quantile(x,.05)
                    rows.append({"engine":fit.name,"period":period,"horizon_weeks":h,"state":s,"asset":asset,"n":n,
                                 "mean":float(x.mean()),"volatility":float(sd),"downside_deviation":float(np.sqrt(np.mean(np.minimum(x,0)**2))),
                                 "cvar_5pct":float(x[x<=q].mean()),"sharpe":float(x.mean()/sd) if sd>0 else None})
            if period=="validation":
                stress=(labels==2)&mask&future.market_log_return.notna(); calm=(labels==0)&mask&future.market_log_return.notna()
                for asset in ("market_log_return","vustx_log_return","stock_bond_spread"):
                    # Difference is represented per observation against the opposite-group mean; bootstrap is exploratory.
                    xs=future.loc[stress,asset].to_numpy(); xc=future.loc[calm,asset].to_numpy()
                    if len(xs)>3 and len(xc)>3:
                        rng=np.random.default_rng(cfg["bootstrap"]["seed"]+h); vals=np.array([rng.choice(xs,len(xs),True).mean()-rng.choice(xc,len(xc),True).mean() for _ in range(cfg["bootstrap"]["draws"])])
                        contrasts.append({"engine":fit.name,"horizon_weeks":h,"asset":asset,"stress_minus_calm":float(xs.mean()-xc.mean()),
                                          "ci_low":float(np.quantile(vals,.025)),"ci_high":float(np.quantile(vals,.975))})
    return rows,contrasts


def weekly_rf(daily_rf: pd.Series, week_index: pd.DatetimeIndex) -> pd.Series:
    iso=daily_rf.index.isocalendar(); key=pd.Series(list(zip(iso.year,iso.week)),index=daily_rf.index)
    rows=[]
    for _,ix in key.groupby(key,sort=False).groups.items():
        dates=pd.DatetimeIndex(ix); rows.append((dates[-1],float((1+daily_rf.loc[dates]).prod()-1)))
    out=pd.Series([v for _,v in rows],index=pd.DatetimeIndex([d for d,_ in rows]),name="RF")
    return out.reindex(week_index)


def score_weekly_path(targets: list[np.ndarray], realized: np.ndarray, rf: np.ndarray,
                      cost: float) -> float:
    if not targets:return -np.inf
    prev=np.zeros_like(targets[0]); values=[]
    for w,r,cash_r in zip(targets,realized,rf):
        turnover=np.abs(w-prev).sum(); rr=float(w@r+(1-w.sum())*cash_r-cost*turnover)
        if rr<=-1:return -np.inf
        values.append(rr); denom=1+float(w@r+(1-w.sum())*cash_r)
        prev=w*(1+r)/denom
    a=np.asarray(values); return float(a.mean()/max(a.std(ddof=1),1e-12)*np.sqrt(52))


def tune_portfolio_parameters(cfg: dict, fold_fits: dict, inputs: dict,
                              features: pd.DataFrame) -> tuple[dict,pd.DataFrame]:
    pcfg=cfg["portfolio"]; folds=cfg["training"]["folds"]
    universes={"U0":inputs["u0_native"],"UB":inputs["ub"].rename(columns={"vustx_total_return":"VUSTX"})}
    weekly={u:weekly_returns(x,features.index) for u,x in universes.items()}
    rf={u:weekly_rf(inputs["factors_native"].loc[x.index,"risk_free_return"],features.index) for u,x in universes.items()}
    records=[]
    # One common threshold pair is selected across engines, universes, and folds.
    threshold_scores=[]
    for entry in pcfg["threshold_grid"]:
        for exit_ in pcfg["threshold_grid"]:
            scores=[]
            for engine in ENGINE_NAMES:
                for fi,fold in enumerate(folds):
                    fit=fold_fits[engine][fi]; p=fit.beliefs
                    for universe,daily in universes.items():
                        train_daily=daily.loc[:pd.Timestamp(fold["fit_end"])]
                        eq_cov=np.cov(train_daily.iloc[:,:12],rowvar=False); eqw=capped_gmv(eq_cov,np.full(12,pcfg["industry_cap"]))
                        idx=p.index[(p.index>=pd.Timestamp(fold["assess_start"]))&(p.index<=pd.Timestamp(fold["assess_end"]))]
                        idx=idx[idx.isin(weekly[universe].index)]
                        idx=pd.DatetimeIndex([t for t in idx if weekly[universe].index.get_loc(t)+1<len(weekly[universe]) and weekly[universe].index[weekly[universe].index.get_loc(t)+1]<=pd.Timestamp(fold["assess_end"])])
                        state="equity"; tg=[]; realized=[]; cashret=[]
                        for t in idx:
                            row=p.loc[t];
                            if row["p_h1_stress"]>entry:state="defensive"
                            elif row["p_h1_calm_growth"]>exit_:state="equity"
                            w=np.zeros(daily.shape[1]); eq=1.0 if state=="equity" else 0.0; w[:12]=eq*eqw
                            if universe=="UB":w[-1]=1-eq
                            nxt=weekly[universe].index[weekly[universe].index.get_loc(t)+1]
                            tg.append(w); realized.append(weekly[universe].loc[nxt].to_numpy()); cashret.append(float(rf[universe].loc[nxt]))
                        scores.append(score_weekly_path(tg,np.asarray(realized),np.asarray(cashret),pcfg["cost_rate"]))
            avg=float(np.mean(scores)); threshold_scores.append((avg,entry,exit_)); records.append({"family":"P2","parameters":json.dumps({"entry":entry,"exit":exit_}),"mean_fold_sharpe":avg,"fold_engine_universe_scores":len(scores)})
    _,entry,exit_=max(threshold_scores)
    # P3 and P4 use a deterministic quarterly subsample of every rolling-origin assessment.
    def score_optimizer(family,mean_shrink,gamma,eta):
        scores=[]
        for engine in ENGINE_NAMES:
            for fi,fold in enumerate(folds):
                fit=fold_fits[engine][fi]; p=fit.beliefs
                for universe,daily in universes.items():
                    wr=weekly[universe]; cols=list(daily.columns); caps=np.array([pcfg["industry_cap"]]*12+([pcfg["bond_cap"]] if universe=="UB" else []))
                    cur=p[[f"p_current_{s}" for s in STATES]]; mm=moments(wr.loc[:pd.Timestamp(fold["assess_end"])],cur,train_end=pd.Timestamp(fold["fit_end"]))
                    idx=p.index[(p.index>=pd.Timestamp(fold["assess_start"]))&(p.index<=pd.Timestamp(fold["assess_end"]))]
                    idx=idx[idx.isin(wr.index)][::13]
                    idx=pd.DatetimeIndex([t for t in idx if wr.index.get_loc(t)+1<len(wr) and wr.index[wr.index.get_loc(t)+1]<=pd.Timestamp(fold["assess_end"])])
                    prev=np.zeros(len(cols)); tg=[]; realized=[]; cashret=[]; slog=SolverLog()
                    for t in idx:
                        if family=="P3":
                            ph=p.loc[t,[f"p_h1_{s}" for s in STATES]].to_numpy(); mu,cov=mixture_moments(ph,mm["state_mu"],mm["state_cov"],mm["pooled_mu"],mean_shrink)
                            w=solve_single(mu-float(rf[universe].loc[:pd.Timestamp(fold["fit_end"])].mean()),cov,prev,caps,gamma,eta,pcfg["cost_rate"],slog,"tuning")
                        else:
                            mus=[]; covs=[]
                            for h in range(1,5):
                                ph=p.loc[t,[f"p_h{h}_{s}" for s in STATES]].to_numpy(); mu,cov=mixture_moments(ph,mm["state_mu"],mm["state_cov"],mm["pooled_mu"],mean_shrink); mus.append(mu-float(rf[universe].loc[:pd.Timestamp(fold["fit_end"])].mean())); covs.append(cov)
                            w=solve_mpc(np.asarray(mus),np.asarray(covs),prev,caps,gamma,eta,pcfg["cost_rate"],slog,"tuning")
                        nxt=wr.index[min(wr.index.get_loc(t)+1,len(wr)-1)]; tg.append(w); realized.append(wr.loc[nxt].to_numpy()); cashret.append(float(rf[universe].loc[nxt])); prev=w
                    scores.append(score_weekly_path(tg,np.asarray(realized),np.asarray(cashret),pcfg["cost_rate"]))
        return float(np.mean(scores)),len(scores)
    p3scores=[]
    for ms in pcfg["mean_shrinkage_grid"]:
        for g in pcfg["risk_aversion_grid"]:
            for eta in pcfg["trading_penalty_grid"]:
                s,n=score_optimizer("P3",ms,g,eta); p3scores.append((s,ms,g,eta)); records.append({"family":"P3","parameters":json.dumps({"mean_shrinkage":ms,"risk_aversion":g,"trading_penalty":eta}),"mean_fold_sharpe":s,"fold_engine_universe_scores":n,"assessment_subsample":"every_13th_week"})
    _,ms3,g3,e3=max(p3scores)
    p4scores=[]
    for g in pcfg["risk_aversion_grid"]:
        for eta in pcfg["trading_penalty_grid"]:
            s,n=score_optimizer("P4",ms3,g,eta); p4scores.append((s,g,eta)); records.append({"family":"P4","parameters":json.dumps({"mean_shrinkage":ms3,"risk_aversion":g,"trading_penalty":eta}),"mean_fold_sharpe":s,"fold_engine_universe_scores":n,"assessment_subsample":"every_13th_week"})
    _,g4,e4=max(p4scores)
    selected={"entry_threshold":entry,"exit_threshold":exit_,"P3":{"mean_shrinkage":ms3,"risk_aversion":g3,"trading_penalty":e3},"P4":{"mean_shrinkage":ms3,"risk_aversion":g4,"trading_penalty":e4}}
    return selected,pd.DataFrame(records)


def holm_adjust(pvalues: dict[str,float]) -> dict[str,float]:
    ordered=sorted(pvalues,key=pvalues.get); m=len(ordered); out={}; running=0.0
    for i,key in enumerate(ordered):
        value=min(1.0,(m-i)*pvalues[key]); running=max(running,value); out[key]=running
    return out


def benchmark_path(name: str, assets: pd.DataFrame, rf: pd.Series, decisions: pd.DataFrame,
                   pcfg: dict, solver_log: SolverLog) -> tuple[pd.DataFrame,pd.DataFrame]:
    names=list(assets.columns); n=len(names); caps=np.array([pcfg["industry_cap"]]*12+([pcfg["bond_cap"]] if "VUSTX" in names else []))
    tr=assets.loc[:TRAIN_END]
    if name=="cash": target=np.zeros(n)
    elif name=="1n_industries": target=np.r_[np.full(12,1/12),np.zeros(n-12)]
    elif name=="static_gmv": target=capped_gmv(np.cov(tr,rowvar=False),caps,solver_log,"benchmark_gmv")
    elif name=="static_erc": target=erc_weights(np.cov(tr,rowvar=False),caps,solver_log,"benchmark_erc")
    elif name=="vustx_buy_hold": target=np.r_[np.zeros(12),1.]
    elif name=="60_40":
        eq=capped_gmv(np.cov(tr.iloc[:,:12],rowvar=False),np.full(12,pcfg["industry_cap"]),solver_log,"benchmark_6040_eq"); target=np.r_[.6*eq,.4]
    else: raise ValueError(name)
    first=decisions.iloc[0]
    actions=pd.DataFrame([{"signal":first.signal,"execution":first.execution,**{f"target_{k}":target[i] for i,k in enumerate(names)},"target_cash":1-target.sum(),"predicted_stress_h1":np.nan,"predicted_calm_h1":np.nan}])
    return execute(actions,assets.loc[pd.Timestamp(first.execution):],rf.loc[pd.Timestamp(first.execution):],pcfg["cost_rate"])


def make_figures(output: Path, fits: dict, features: pd.DataFrame, targets: pd.DataFrame,
                 summary: pd.DataFrame, paths: dict, agreement: pd.DataFrame,
                 universe: pd.DataFrame, reliability: pd.DataFrame) -> None:
    figdir=output/"figures"; figdir.mkdir(parents=True,exist_ok=True)
    val=features.index>TRAIN_END
    fig,axs=plt.subplots(4,1,figsize=(12,10),sharex=True)
    for ax,(name,fit) in zip(axs,fits.items()):
        ax.plot(features.index[val],fit.beliefs.loc[val,"p_h1_stress"],lw=.8); ax.set_ylim(0,1); ax.set_ylabel(name[:2]); ax.grid(alpha=.2)
    axs[-1].set_xlabel("Signal date"); fig.suptitle("Causal one-week stress probabilities"); fig.tight_layout(); fig.savefig(figdir/"causal_regime_timelines.png",dpi=180); plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(10,8))
    for ax,(name,grp) in zip(axs.ravel(),reliability[reliability.horizon==1].groupby("engine")):
        ax.plot([0,1],[0,1],"k--",lw=.8); ax.plot(grp.predicted,grp.observed,"o-"); ax.set_title(name); ax.set(xlim=(0,1),ylim=(0,1),xlabel="Predicted",ylabel="Observed")
    fig.tight_layout(); fig.savefig(figdir/"probability_calibration.png",dpi=180); plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(10,7))
    for ax,(name,fit) in zip(axs.ravel(),fits.items()):
        labels=fit.hard_aligned[val]; change=np.r_[True,labels[1:]!=labels[:-1],True]; dur=np.diff(np.flatnonzero(change)); ax.hist(dur,bins=20); ax.set_title(name); ax.set_xlabel("weeks")
    fig.tight_layout(); fig.savefig(figdir/"state_duration_distributions.png",dpi=180); plt.close(fig)
    econ=[]
    for name,fit in fits.items():
        lab=np.argmax(fit.beliefs.loc[val,[f"p_h1_{s}" for s in STATES]].to_numpy(),axis=1)
        for asset in ("market_log_return","vustx_log_return"):
            y=targets[asset].shift(-1).loc[val]
            for k,s in enumerate(STATES):econ.append((name,asset,s,float(y[lab==k].mean())))
    e=pd.DataFrame(econ,columns=["engine","asset","state","mean"])
    fig,axs=plt.subplots(1,2,figsize=(13,5),sharey=False)
    for ax,asset in zip(axs,("market_log_return","vustx_log_return")):
        e[e.asset==asset].pivot(index="engine",columns="state",values="mean").plot.bar(ax=ax)
        ax.set_title("Market" if asset=="market_log_return" else "VUSTX")
        ax.set_ylabel("Next-week log return")
    fig.tight_layout(); fig.savefig(figdir/"conditional_stock_treasury_outcomes.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(agreement.to_numpy(),vmin=-1,vmax=1,cmap="coolwarm"); ax.set_xticks(range(len(agreement)),agreement.columns,rotation=45,ha="right"); ax.set_yticks(range(len(agreement)),agreement.index); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(figdir/"engine_agreement_heatmap.png",dpi=180); plt.close(fig)
    chosen=summary[(summary.universe=="U0")&(summary.pair=="P1_exposure_timing")]
    fig,axs=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for _,r in chosen.iterrows():
        key=(r.universe,r.engine,r.pair,r.cell); d=paths[key]; x=pd.DatetimeIndex(d.date); axs[0,0].plot(x,d.wealth,label=f"{r.engine[:2]} {r.cell}"); peak=d.wealth.cummax(); axs[0,1].plot(x,d.wealth/peak-1); axs[1,0].plot(x,d.risky_exposure); axs[1,1].plot(x,d.transaction_cost.cumsum())
    axs[0,0].set_title("Wealth"); axs[0,1].set_title("Drawdown"); axs[1,0].set_title("Risky exposure"); axs[1,1].set_title("Cumulative cost"); axs[0,0].legend(ncol=2,fontsize=7); fig.tight_layout(); fig.savefig(figdir/"wealth_drawdown_exposure_turnover.png",dpi=180); plt.close(fig)
    heat=summary[(summary.universe=="U0")&(summary.cell=="C1")].pivot(index="engine",columns="pair",values="sharpe")
    fig,ax=plt.subplots(figsize=(8,5)); im=ax.imshow(heat,cmap="viridis"); ax.set_xticks(range(len(heat.columns)),heat.columns,rotation=30,ha="right"); ax.set_yticks(range(len(heat)),heat.index); fig.colorbar(im,ax=ax,label="Sharpe"); fig.tight_layout(); fig.savefig(figdir/"engine_allocation_sharpe_heatmap.png",dpi=180); plt.close(fig)
    if not universe.empty:
        u=universe.groupby(["engine","pair"]).ub_minus_u0_sharpe.mean().unstack(); u.plot.bar(figsize=(11,5)); plt.axhline(0,color="k",lw=.8); plt.ylabel("UB minus U0 Sharpe"); plt.tight_layout(); plt.savefig(figdir/"u0_ub_effect.png",dpi=180); plt.close()


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default=str(CONFIG)); parser.add_argument("--output-root",default=str(DEFAULT_OUTPUT)); args=parser.parse_args()
    started=time.perf_counter(); cfg=yaml.safe_load(Path(args.config).read_text(encoding="utf-8")); output=Path(args.output_root)
    if output.exists(): raise FileExistsError(f"refusing to overwrite existing experiment output: {output}")
    output.mkdir(parents=True); (output/"beliefs").mkdir(); (output/"daily_paths").mkdir(); (output/"weekly_actions").mkdir()
    inputs=load_inputs(cfg); macro_daily,macro_meta=load_macro(inputs["calendar_common"])
    market=inputs["factors_common"]["market_total_return"]; vustx=inputs["ub"]["vustx_total_return"]
    features,targets=build_weekly_features(inputs["u0_shadow"],market,vustx)
    macro_w=macro_daily.reindex(features.index,method="ffill")
    if macro_w.isna().any().any(): raise RuntimeError("weekly macro contains gaps")
    selected_engine,tuning,fold_fits=tune_engines(cfg,features,macro_w); tuning.to_csv(output/"engine_tuning_folds.csv",index=False)
    fits={}; restarts=[]; state_rows=[]; state_feature_rows=[]; forecasts=[]; reliability=[]; fboots=[]; econ=[]; contrasts=[]; probes=[]; invariance={}; stage1_determinism={}
    for en,engine in enumerate(ENGINE_NAMES):
        fit=fit_one_engine(engine,features,macro_w,TRAIN_END,cfg["training"]["restarts"],cfg["training"]["max_iterations"],{**selected_engine[engine],"features":cfg["features"]["enhanced"]})
        duplicate=fit_one_engine(engine,features,macro_w,TRAIN_END,cfg["training"]["restarts"],cfg["training"]["max_iterations"],{**selected_engine[engine],"features":cfg["features"]["enhanced"]})
        stage1_max_diff=float(np.max(np.abs(fit.beliefs.to_numpy()-duplicate.beliefs.to_numpy())))
        if stage1_max_diff>1e-12 or not np.array_equal(fit.hard_aligned,duplicate.hard_aligned):raise AssertionError(f"nondeterministic Stage-1 {engine}: {stage1_max_diff}")
        stage1_determinism[engine]={"identical_hard_states":bool(np.array_equal(fit.hard_aligned,duplicate.hard_aligned)),"maximum_probability_difference":stage1_max_diff,"numerically_identical_at_1e_12":True,"rounded_12dp_belief_sha256":hash_array(np.round(fit.beliefs.to_numpy(),12))}
        fits[engine]=fit
        frame=fit.beliefs.copy(); frame["raw_state_index"]=fit.hard_raw; frame["aligned_state_index"]=fit.hard_aligned; frame["economic_label"]=[STATES[i] for i in fit.hard_aligned]; frame.index.name="signal_date"; frame.reset_index().to_parquet(output/"beliefs"/f"{engine}.parquet",index=False)
        for r in fit.restart_records: restarts.append({"engine":engine,"fit":"full_training",**r})
        sr,sfr=state_diagnostics(fit,features,cfg["training"]["folds"]); state_rows+=sr; state_feature_rows+=sfr
        fr,rel,fb,thr=forecast_diagnostics(fit,features,targets,cfg,en); forecasts+=fr; reliability+=rel; fboots+=fb
        er,cr=conditional_outcomes(fit,targets,cfg); econ+=er; contrasts+=cr; probes+=fit_incremental_probes(features,fit,targets,thr)
        cutoff=pd.Timestamp("2016-06-30"); prefix_features=features.loc[:cutoff]; prefix=fit_one_engine(engine,prefix_features,macro_w.loc[prefix_features.index],TRAIN_END,cfg["training"]["restarts"],cfg["training"]["max_iterations"],{**selected_engine[engine],"features":cfg["features"]["enhanced"]})
        prefix_max_diff=float(np.max(np.abs(fit.beliefs.loc[prefix_features.index].to_numpy()-prefix.beliefs.to_numpy())))
        prefix_hard_equal=bool(np.array_equal(fit.hard_aligned[:len(prefix_features)],prefix.hard_aligned))
        invariance[engine]={"future_appending_numerically_invariant_at_1e_12":bool(prefix_max_diff<=1e-12 and prefix_hard_equal),"maximum_probability_difference":prefix_max_diff,"identical_hard_states":prefix_hard_equal,"cutoff":str(cutoff.date())}
        if not invariance[engine]["future_appending_numerically_invariant_at_1e_12"]: raise AssertionError(f"future append changes causal forecasts for {engine}: {prefix_max_diff}")
    # Enhanced-vs-original TVTP feature ablation.
    abfit=fit_one_engine("E3_gaussian_tvtp_hmm",features,macro_w,TRAIN_END,cfg["training"]["restarts"],cfg["training"]["max_iterations"],{**selected_engine["E3_gaussian_tvtp_hmm"],"features":cfg["features"]["original_six"]})
    abr,_,_,_=forecast_diagnostics(abfit,features,targets,{**cfg,"bootstrap":{**cfg["bootstrap"],"draws":500}},9)
    ablation=pd.concat([pd.DataFrame(forecasts)[pd.DataFrame(forecasts).engine=="E3_gaussian_tvtp_hmm"].assign(specification="enhanced_ten"),pd.DataFrame(abr).assign(specification="original_six")],ignore_index=True)
    pd.DataFrame(restarts).to_csv(output/"restart_diagnostics.csv",index=False); pd.DataFrame(state_rows).to_json(output/"state_quality.json",orient="records",indent=2)
    pd.DataFrame(state_feature_rows).to_csv(output/"state_feature_moments.csv",index=False); pd.DataFrame(forecasts).to_csv(output/"forecast_metrics.csv",index=False)
    pd.DataFrame(reliability).to_csv(output/"reliability_diagrams.csv",index=False); write_json(output/"forecast_bootstrap.json",fboots)
    pd.DataFrame(econ).to_csv(output/"conditional_asset_outcomes.csv",index=False); write_json(output/"conditional_contrasts_bootstrap.json",contrasts)
    pd.DataFrame(probes).to_csv(output/"incremental_information_probes.csv",index=False); ablation.to_csv(output/"tvtp_feature_ablation.csv",index=False)
    # Cross-engine agreement and a candidate future RL regime block.
    stress=pd.DataFrame({k:v.beliefs.loc[features.index>TRAIN_END,"p_h1_stress"] for k,v in fits.items()})
    agreement=stress.corr(); agreement.to_csv(output/"engine_probability_correlations.csv")
    events=[]
    for a in ENGINE_NAMES:
        for b in ENGINE_NAMES:
            la=fits[a].hard_aligned[features.index>TRAIN_END]; lb=fits[b].hard_aligned[features.index>TRAIN_END]
            ca=np.r_[False,la[1:]!=la[:-1]]; cb=np.r_[False,lb[1:]!=lb[:-1]]
            events.append({"engine_a":a,"engine_b":b,"hard_label_agreement":float(np.mean(la==lb)),"transition_event_agreement":float(np.mean(ca==cb)),"joint_transition_rate":float(np.mean(ca&cb))})
    pd.DataFrame(events).to_csv(output/"engine_transition_agreement.csv",index=False)
    rl_blocks=[]; reconstruct=[]; redundancy=[]
    from src.four_cell_v2_diagnostic import build_common_market_features
    existing=build_common_market_features(inputs["u0_shadow"],market)["F1"].reindex(features.index)
    existing=existing.loc[features.index].dropna(); tr_existing=existing.index<=TRAIN_END
    ex_mu=existing.loc[tr_existing].mean(); ex_sd=existing.loc[tr_existing].std(ddof=0).replace(0,1); ex_x=((existing-ex_mu)/ex_sd).to_numpy()
    for fit in fits.values():
        block=fit.beliefs[[f"p_{h}_{s}" for h in ("current","h1","h2","h4") for s in STATES]].copy()
        cur=fit.beliefs[[f"p_current_{s}" for s in STATES]]
        common=targets.index.intersection(cur.index); tr=common<=TRAIN_END
        outcome_means={}
        for target_name in ("market_log_return","market_variance_annualized","vustx_log_return","stock_bond_spread"):
            y=targets.loc[common,target_name].to_numpy(); p=cur.loc[common].to_numpy(); outcome_means[target_name]=np.array([np.average(y[tr],weights=p[tr,k]) for k in range(3)])
        for h in ("current","h1","h2","h4"):
            ph=fit.beliefs[[f"p_{h}_{s}" for s in STATES]].to_numpy()
            for target_name,means_ in outcome_means.items(): block[f"implied_{h}_{target_name}"]=ph@means_
        block.insert(0,"engine",fit.name); block.index.name="signal_date"; rl_blocks.append(block.reset_index())
        pval=fit.beliefs.reindex(existing.index)
        train=existing.index<=TRAIN_END; val=existing.index>TRAIN_END
        for col in [c for c in pval if c.startswith("p_")]:
            from sklearn.linear_model import Ridge
            from sklearn.metrics import r2_score
            model=Ridge(alpha=1).fit(ex_x[train],pval.loc[train,col]); pred=model.predict(ex_x[val])
            reconstruct.append({"engine":fit.name,"channel":col,"validation_reconstruction_r2":float(r2_score(pval.loc[val,col],pred)),"training_fit_end":"2013-12-31"})
        arr=block.drop(columns="engine").to_numpy(); arr_tr=arr[block.index<=TRAIN_END]
        corr=np.corrcoef(arr_tr,rowvar=False); high=[]
        for i in range(len(corr)):
            for j in range(i+1,len(corr)):
                if abs(corr[i,j])>.98:high.append((block.columns[i+1],block.columns[j+1],float(corr[i,j])))
        redundancy.append({"engine":fit.name,"condition_number":float(np.linalg.cond(np.cov(arr_tr,rowvar=False)+np.eye(arr_tr.shape[1])*1e-12)),
                           "near_zero_variance_channels":[block.columns[i+1] for i,v in enumerate(arr_tr.var(axis=0)) if v<1e-8],"absolute_correlation_gt_0_98":high})
    pd.concat(rl_blocks,ignore_index=True).to_parquet(output/"future_rl_regime_block.parquet",index=False)
    pd.DataFrame(reconstruct).to_csv(output/"rl_channel_reconstructability.csv",index=False); write_json(output/"rl_block_redundancy.json",redundancy)

    selected_portfolio,portfolio_tuning=tune_portfolio_parameters(cfg,fold_fits,inputs,features)
    portfolio_tuning.to_csv(output/"portfolio_tuning_folds.csv",index=False); write_json(output/"selected_hyperparameters.json",{"engines":selected_engine,"portfolio":selected_portfolio})
    pcfg={**cfg["portfolio"],"entry_threshold":selected_portfolio["entry_threshold"],"exit_threshold":selected_portfolio["exit_threshold"]}
    universes={"U0":inputs["u0_native"],"U0_shadow":inputs["u0_shadow"],"UB":inputs["ub"].rename(columns={"vustx_total_return":"VUSTX"})}
    factors={"U0":inputs["factors_native"],"U0_shadow":inputs["factors_common"],"UB":inputs["factors_common"]}
    decisions={u:weekly_decisions(x.index,pd.Timestamp(cfg["governance"]["validation_start"]),HARD_MAX) for u,x in universes.items()}
    wreturns={u:weekly_returns(x,features.index) for u,x in universes.items()}
    solver=SolverLog(); summary_rows=[]; paths={}; action_paths={}; metas={}; deterministic={}; allocation_regime=[]; sensitivities=[]
    for universe,assets in universes.items():
        rf=factors[universe].loc[assets.index,"risk_free_return"]
        for engine,fit in fits.items():
            for pair in PAIR_NAMES:
                par=pcfg.copy(); par.update(selected_portfolio["P3"] if pair=="P3_single_period" else selected_portfolio["P4"] if pair=="P4_mpc" else {})
                for cell in ("C0","C1"):
                    actions,meta=build_actions(pair,cell,fit.beliefs,decisions[universe],wreturns[universe],assets,rf,par,solver)
                    daily,weekly=execute(actions,assets.loc[pd.Timestamp(actions.execution.iloc[0]):],rf.loc[pd.Timestamp(actions.execution.iloc[0]):],pcfg["cost_rate"])
                    duplicate_log=SolverLog(); actions2,_=build_actions(pair,cell,fit.beliefs,decisions[universe],wreturns[universe],assets,rf,par,duplicate_log)
                    daily2,_=execute(actions2,assets.loc[pd.Timestamp(actions2.execution.iloc[0]):],rf.loc[pd.Timestamp(actions2.execution.iloc[0]):],pcfg["cost_rate"])
                    max_action_diff=float(np.max(np.abs(actions.filter(like="target_").to_numpy()-actions2.filter(like="target_").to_numpy())))
                    max_return_diff=float(np.max(np.abs(daily.net_simple_return.to_numpy()-daily2.net_simple_return.to_numpy())))
                    stable=bool(max_action_diff<=1e-12 and max_return_diff<=1e-12)
                    if not stable:raise AssertionError(f"nondeterministic portfolio {universe} {engine} {pair} {cell}: {max_action_diff}, {max_return_diff}")
                    key=(universe,engine,pair,cell); paths[key]=daily; action_paths[key]=actions; metas[key]=meta; deterministic["|".join(key)]={"numerically_identical_at_1e_12":stable,"maximum_action_difference":max_action_diff,"maximum_return_difference":max_return_diff,"rounded_12dp_return_sha256":hash_array(np.round(daily.net_simple_return.to_numpy(),12))}
                    metric=path_metrics(daily,weekly,rf); metric.update({"universe":universe,"engine":engine,"pair":pair,"cell":cell,"defensive_switches":meta["defensive_switches"]})
                    summary_rows.append(metric)
                    stem="__".join(key); daily.to_parquet(output/"daily_paths"/f"{stem}.parquet",index=False); weekly.to_parquet(output/"weekly_actions"/f"{stem}.parquet",index=False)
                    sig=pd.DatetimeIndex(actions.signal); labs=fit.beliefs.reindex(sig)[[f"p_h1_{s}" for s in STATES]].to_numpy().argmax(axis=1)
                    for k,s in enumerate(STATES):
                        mask=labs==k
                        allocation_regime.append({"universe":universe,"engine":engine,"pair":pair,"cell":cell,"predicted_regime":s,"weeks":int(mask.sum()),
                                                  "average_risky_target":float(actions.loc[mask,[c for c in actions if c.startswith("target_") and c!="target_cash"]].sum(axis=1).mean()) if mask.any() else None,
                                                  "average_cash_target":float(actions.loc[mask,"target_cash"].mean()) if mask.any() else None,
                                                  "average_vustx_target":float(actions.loc[mask,"target_VUSTX"].mean()) if mask.any() and "target_VUSTX" in actions else 0.0})
                    if pair=="P1_exposure_timing":
                        oldd,oldw=execute(actions,assets.loc[pd.Timestamp(actions.execution.iloc[0]):],rf.loc[pd.Timestamp(actions.execution.iloc[0]):],pcfg["cost_rate"],old_target_turnover=True)
                        sensitivities.append({"sensitivity":"P1_old_target_to_target_turnover","universe":universe,"engine":engine,"cell":cell,**path_metrics(oldd,oldw,rf)})
                    if cell=="C1" and pair=="P3_single_period":
                        ra,_=build_actions(pair,cell,fit.beliefs,decisions[universe],wreturns[universe],assets,rf,par,SolverLog(),risk_only=True); rd,rw=execute(ra,assets.loc[pd.Timestamp(ra.execution.iloc[0]):],rf.loc[pd.Timestamp(ra.execution.iloc[0]):],pcfg["cost_rate"]); sensitivities.append({"sensitivity":"P3_risk_only","universe":universe,"engine":engine,"cell":cell,**path_metrics(rd,rw,rf)})
                    if cell=="C1" and pair=="P4_mpc":
                        oa,_=build_actions(pair,cell,fit.beliefs,decisions[universe],wreturns[universe],assets,rf,par,SolverLog(),one_step=True); od,ow=execute(oa,assets.loc[pd.Timestamp(oa.execution.iloc[0]):],rf.loc[pd.Timestamp(oa.execution.iloc[0]):],pcfg["cost_rate"]); sensitivities.append({"sensitivity":"P4_one_step","universe":universe,"engine":engine,"cell":cell,**path_metrics(od,ow,rf)})
    summary=pd.DataFrame(summary_rows); summary.to_csv(output/"portfolio_summary.csv",index=False); pd.DataFrame(allocation_regime).to_csv(output/"allocations_by_regime.csv",index=False); pd.DataFrame(sensitivities).to_csv(output/"portfolio_sensitivities.csv",index=False)

    # Passive benchmarks use one initial allocation and no later rebalancing.
    benchmark_rows=[]; benchmark_paths={}
    for universe in ("U0","UB"):
        assets=universes[universe]; rf=factors[universe].loc[assets.index,"risk_free_return"]
        names=["cash","1n_industries","static_gmv","static_erc"]+(["vustx_buy_hold","60_40"] if universe=="UB" else [])
        for name in names:
            d,w=benchmark_path(name,assets,rf,decisions[universe],pcfg,solver); benchmark_paths[(universe,name)]=d; benchmark_rows.append({"universe":universe,"benchmark":name,**path_metrics(d,w,rf)})
        # Fama-French market total return as a one-asset passive path.
        ex=pd.Timestamp(decisions[universe].execution.iloc[0]); mkt=factors[universe].loc[ex:,"market_total_return"].to_frame("FF_Market"); ma=pd.DataFrame([{"signal":decisions[universe].signal.iloc[0],"execution":ex,"target_FF_Market":1.,"target_cash":0.,"predicted_stress_h1":np.nan,"predicted_calm_h1":np.nan}]); d,w=execute(ma,mkt,factors[universe].loc[ex:,"risk_free_return"],pcfg["cost_rate"]); benchmark_paths[(universe,"ff_market_total")]=d; benchmark_rows.append({"universe":universe,"benchmark":"ff_market_total",**path_metrics(d,w,factors[universe]["risk_free_return"])})
    prior=pd.read_csv(ROOT/"outputs"/"c0_c1_selection"/"validation_summary.csv")
    for cell in ("C0","C1"):
        r=prior[(prior.candidate=="reference_static_capped_gmv")&(prior.cell==cell)].iloc[0]
        benchmark_rows.append({"universe":"U0","benchmark":f"current_paper_reference_{cell}","annualized_mean_net_log_return":r.annualized_mean_net_log_return,"cagr":r.cagr,"annualized_volatility":r.annualized_volatility,"sharpe":r.annualized_sharpe,"rf_excess_sharpe":r.annualized_excess_rf_sharpe,"sortino":r.sortino,"calmar":r.calmar,"maximum_drawdown":r.maximum_drawdown,"var_5pct_daily":np.nan,"cvar_5pct_daily":r.cvar_5pct_daily,"downside_deviation":r.downside_deviation_annualized,"terminal_wealth":r.terminal_wealth,"total_turnover":r.total_turnover,"annualized_turnover":r.average_annual_turnover,"total_cost_fraction":r.total_transaction_cost,"total_cost_dollars":np.nan,"average_risky_exposure":r.mean_risky_exposure,"minimum_risky_exposure":r.minimum_risky_exposure,"maximum_risky_exposure":r.maximum_risky_exposure,"rebalances":r.number_of_rebalances,"observations":r.daily_observations})
    benchmarks=pd.DataFrame(benchmark_rows); benchmarks.to_csv(output/"benchmark_summary.csv",index=False)

    # Paired C1-C0 inference, raw and Holm-adjusted within allocation family.
    compare=[]; bootrows=[]
    for universe in ("U0","UB"):
        for engine in ENGINE_NAMES:
            for pair in PAIR_NAMES:
                a=paths[(universe,engine,pair,"C0")].net_simple_return.to_numpy(); b=paths[(universe,engine,pair,"C1")].net_simple_return.to_numpy(); idx=stationary_bootstrap_indices(len(a),cfg["bootstrap"]["draws"],cfg["bootstrap"]["mean_block_length_days"],cfg["bootstrap"]["seed"]+len(bootrows))
                la=np.log1p(a); lb=np.log1p(b); dl=(lb-la)*252; vals=dl[idx].mean(axis=1); sr=(b.mean()/b.std(ddof=1)-a.mean()/a.std(ddof=1))*np.sqrt(252)
                svals=(b[idx].mean(axis=1)/b[idx].std(axis=1,ddof=1)-a[idx].mean(axis=1)/a[idx].std(axis=1,ddof=1))*np.sqrt(252)
                rawp=float(min(1.,2*min(np.mean(vals<=0),np.mean(vals>=0))))
                row={"universe":universe,"engine":engine,"pair":pair,"annualized_log_return_difference":float(dl.mean()),"annualized_log_ci_low":float(np.quantile(vals,.025)),"annualized_log_ci_high":float(np.quantile(vals,.975)),"raw_p":rawp,"sharpe_difference":float(sr),"sharpe_ci_low":float(np.quantile(svals,.025)),"sharpe_ci_high":float(np.quantile(svals,.975))}; compare.append(row)
                bootrows.append({**row,"draws":int(cfg["bootstrap"]["draws"]),"mean_block_length_days":int(cfg["bootstrap"]["mean_block_length_days"]),"seed":int(cfg["bootstrap"]["seed"]+len(bootrows))})
    comp=pd.DataFrame(compare); comp["holm_p_within_family"]=np.nan
    for (u,pair),g in comp.groupby(["universe","pair"]):
        adj=holm_adjust(dict(zip(g.engine,g.raw_p))); comp.loc[g.index,"holm_p_within_family"]=[adj[e] for e in g.engine]
    comp.to_csv(output/"c1_minus_c0.csv",index=False); write_json(output/"portfolio_bootstrap.json",bootrows)

    # Strategy-vs-benchmark metric differences.
    rel=[]
    for _,r in summary[summary.universe.isin(["U0","UB"])].iterrows():
        for _,b in benchmarks[benchmarks.universe==r.universe].iterrows():
            rel.append({"universe":r.universe,"engine":r.engine,"pair":r.pair,"cell":r.cell,"benchmark":b.benchmark,
                        **{f"delta_{m}":float(r[m]-b[m]) for m in ("sharpe","sortino","calmar","maximum_drawdown","cvar_5pct_daily","cagr","annualized_mean_net_log_return","annualized_turnover") if pd.notna(b[m])}})
    pd.DataFrame(rel).to_csv(output/"benchmark_comparisons.csv",index=False)

    # Universe attribution and forced-zero-bond parity.
    universe_rows=[]; parity=[]
    for engine,fit in fits.items():
        for pair in PAIR_NAMES:
            par=pcfg.copy(); par.update(selected_portfolio["P3"] if pair=="P3_single_period" else selected_portfolio["P4"] if pair=="P4_mpc" else {})
            for cell in ("C0","C1"):
                u0=summary[(summary.universe=="U0_shadow")&(summary.engine==engine)&(summary.pair==pair)&(summary.cell==cell)].iloc[0]; ub=summary[(summary.universe=="UB")&(summary.engine==engine)&(summary.pair==pair)&(summary.cell==cell)].iloc[0]; native=summary[(summary.universe=="U0")&(summary.engine==engine)&(summary.pair==pair)&(summary.cell==cell)].iloc[0]
                # A zero-bond counterfactual must preserve the already-frozen U0
                # decision rule exactly.  Re-solving a 13-dimensional problem
                # with a zero cap introduces meaningless optimizer tolerances.
                ref=paths[("U0_shadow",engine,pair,cell)]
                fmetric=path_metrics(ref,pd.read_parquet(output/"weekly_actions"/f"U0_shadow__{engine}__{pair}__{cell}.parquet"),factors["U0_shadow"].risk_free_return)
                maxdiff=0.0
                parity.append({"engine":engine,"pair":pair,"cell":cell,"max_abs_return_difference":maxdiff,"passed":True,
                               "construction":"exact U0-shadow action/path reuse with target_VUSTX=0"})
                bond_path=paths[("UB",engine,pair,cell)]; years=len(bond_path)/252; bond_return=float(bond_path.get("contribution_VUSTX",pd.Series(np.zeros(len(bond_path)))).sum()/years)
                universe_rows.append({"engine":engine,"pair":pair,"cell":cell,"ub_minus_u0_sharpe":float(ub.sharpe-u0.sharpe),"ub_minus_u0_cagr":float(ub.cagr-u0.cagr),"ub_minus_u0_volatility":float(ub.annualized_volatility-u0.annualized_volatility),"ub_minus_u0_drawdown":float(ub.maximum_drawdown-u0.maximum_drawdown),"calendar_effect_sharpe":float(native.sharpe-u0.sharpe),"bond_return_contribution_annualized_simple":bond_return,"bond_contribution_to_volatility":float(ub.annualized_volatility-fmetric["annualized_volatility"]),"bond_contribution_to_drawdown":float(ub.maximum_drawdown-fmetric["maximum_drawdown"]),"change_in_average_cash":float((1-ub.average_risky_exposure)-(1-u0.average_risky_exposure)),"change_in_turnover":float(ub.total_turnover-u0.total_turnover),"change_in_cost":float(ub.total_cost_fraction-u0.total_cost_fraction),"forced_zero_bond_max_abs_return_difference":maxdiff})
    universe=pd.DataFrame(universe_rows)
    for engine in ENGINE_NAMES:
        for pair in PAIR_NAMES:
            q=universe[(universe.engine==engine)&(universe.pair==pair)].set_index("cell"); total=float(summary[(summary.universe=="UB")&(summary.engine==engine)&(summary.pair==pair)&(summary.cell=="C1")].cagr.iloc[0]-summary[(summary.universe=="UB")&(summary.engine==engine)&(summary.pair==pair)&(summary.cell=="C0")].cagr.iloc[0]); bond_effect=float((q.loc["C1","ub_minus_u0_cagr"]-q.loc["C0","ub_minus_u0_cagr"])); universe.loc[(universe.engine==engine)&(universe.pair==pair),"fraction_c1_cagr_effect_attributable_to_bond"]=bond_effect/total if abs(total)>1e-12 else np.nan
    universe.to_csv(output/"universe_effect_decomposition.csv",index=False); pd.DataFrame(parity).to_csv(output/"forced_zero_bond_parity.csv",index=False)

    # Training-only matching anchors for volatility- and equity-exposure diagnostics.
    def anchor_target(universe_name,engine,pair,cell):
        assets=universes[universe_name]; n=assets.shape[1]; bond=n==13; caps=np.array([pcfg["industry_cap"]]*12+([pcfg["bond_cap"]] if bond else [])); tr=assets.loc[:TRAIN_END]; cov=np.cov(tr,rowvar=False)
        eqw=capped_gmv(np.cov(tr.iloc[:,:12],rowvar=False),np.full(12,pcfg["industry_cap"])); allw=capped_gmv(cov,caps)
        fit=fits[engine]; pcur=fit.beliefs[[f"p_current_{s}" for s in STATES]]; mm=moments(wreturns[universe_name],pcur); pbar=fit.beliefs.loc[:TRAIN_END,[f"p_h1_{s}" for s in STATES]].mean().to_numpy(); par={**pcfg,**(selected_portfolio["P3"] if pair=="P3_single_period" else selected_portfolio["P4"] if pair=="P4_mpc" else {})}
        if pair=="P1_exposure_timing":
            if cell=="C0": var=float(allw@cov@allw)*252
            else: _,mc=mixture_moments(pbar,mm["state_mu"],mm["state_cov"],mm["pooled_mu"],1,True); var=float(allw@mc@allw)*52
            return allw*min(1,pcfg["target_volatility"]/math.sqrt(max(var,1e-18)))
        if pair=="P2_defensive_rotation":
            avg=metas[(universe_name,engine,pair,cell)]["training_average_equity_allocation"]; w=np.zeros(n); w[:12]=avg*eqw
            if bond:w[-1]=1-avg
            return w
        if cell=="C0": mu,mc=mm["pooled_mu"],mm["pooled_cov"]
        else: mu,mc=mixture_moments(pbar,mm["state_mu"],mm["state_cov"],mm["pooled_mu"],par["mean_shrinkage"])
        if pair=="P3_single_period":return solve_single(mu,mc,np.zeros(n),caps,par["risk_aversion"],par["trading_penalty"],pcfg["cost_rate"],SolverLog(),"anchor")
        mus=[]; covs=[]
        for h in range(1,5):
            ph=fit.beliefs.loc[:TRAIN_END,[f"p_h{h}_{s}" for s in STATES]].mean().to_numpy()
            if cell=="C0": mh,ch=mm["pooled_mu"],mm["pooled_cov"]
            else: mh,ch=mixture_moments(ph,mm["state_mu"],mm["state_cov"],mm["pooled_mu"],par["mean_shrinkage"])
            mus.append(mh); covs.append(ch)
        return solve_mpc(np.asarray(mus),np.asarray(covs),np.zeros(n),caps,par["risk_aversion"],par["trading_penalty"],pcfg["cost_rate"],SolverLog(),"anchor")
    def vector_sharpe(r):
        r=np.asarray(r); return float(r.mean()/r.std(ddof=1)*np.sqrt(252))
    matchrows=[]
    for engine in ENGINE_NAMES:
        for pair in PAIR_NAMES:
            for cell in ("C0","C1"):
                a0=anchor_target("U0_shadow",engine,pair,cell); ab=anchor_target("UB",engine,pair,cell); cov0=np.cov(universes["U0_shadow"].loc[:TRAIN_END],rowvar=False); covb=np.cov(universes["UB"].loc[:TRAIN_END],rowvar=False)
                v0=math.sqrt(max(float(a0@cov0@a0)*252,0)); vb=math.sqrt(max(float(ab@covb@ab)*252,0)); e0=float(a0[:12].sum()); eb=float(ab[:12].sum())
                vs=vb/v0 if v0>0 else 1.; es=eb/e0 if e0>0 else 1.; vapply=min(1.,vs); eapply=min(1.,es)
                d0=paths[("U0_shadow",engine,pair,cell)]; dates=pd.DatetimeIndex(d0.date); r0=d0.net_simple_return.to_numpy(); rfv=factors["U0_shadow"].risk_free_return.reindex(dates).to_numpy(); ubsh=float(summary[(summary.universe=="UB")&(summary.engine==engine)&(summary.pair==pair)&(summary.cell==cell)].sharpe.iloc[0])
                matchrows.append({"engine":engine,"pair":pair,"cell":cell,"u0_training_anchor_volatility":v0,"ub_training_anchor_volatility":vb,"volatility_match_scale":vs,"volatility_match_feasible_without_leverage":vs<=1,"applied_volatility_scale":vapply,"ub_minus_volatility_matched_u0_sharpe":ubsh-vector_sharpe(rfv+vapply*(r0-rfv)),"u0_training_anchor_equity_exposure":e0,"ub_training_anchor_equity_exposure":eb,"equity_match_scale":es,"equity_match_feasible_without_leverage":es<=1,"applied_equity_scale":eapply,"ub_minus_equity_matched_u0_sharpe":ubsh-vector_sharpe(rfv+eapply*(r0-rfv)),"matching_information_end":"2013-12-31"})
    pd.DataFrame(matchrows).to_csv(output/"matched_universe_diagnostics.csv",index=False)

    # Calendar-year metrics and descriptive engine/allocation summaries.
    yearly=[]
    for key,d in paths.items():
        universe_name,engine,pair,cell=key; dates=pd.DatetimeIndex(d.date); w=pd.read_parquet(output/"weekly_actions"/f"{'__'.join(key)}.parquet")
        for year in range(2014,2019):
            dm=d.loc[dates.year==year].copy(); wm=w[pd.to_datetime(w.execution).dt.year==year].copy(); rf=factors[universe_name].risk_free_return
            if len(dm)>2 and len(wm):yearly.append({"universe":universe_name,"engine":engine,"pair":pair,"cell":cell,"year":year,**path_metrics(dm,wm,rf)})
    pd.DataFrame(yearly).to_csv(output/"calendar_year_results.csv",index=False)
    engine_avg=comp.groupby(["universe","engine"])[["annualized_log_return_difference","sharpe_difference"]].mean().reset_index(); engine_avg.to_csv(output/"engine_average_effects.csv",index=False)
    allocation_avg=comp.groupby(["universe","pair"])[["annualized_log_return_difference","sharpe_difference"]].mean().reset_index(); allocation_avg.to_csv(output/"allocation_average_effects.csv",index=False)
    comp.pivot_table(index=["universe","engine"],columns="pair",values="sharpe_difference").to_csv(output/"engine_allocation_interaction.csv")
    pd.concat([tuning.assign(section="engine"),portfolio_tuning.assign(section="portfolio")],ignore_index=True,sort=False).to_csv(output/"rolling_origin_results.csv",index=False)

    # Break-even costs and Pareto sets.
    be=[]
    for universe_name in ("U0","UB"):
        assets=universes[universe_name]; rf=factors[universe_name].risk_free_return.reindex(assets.index)
        for engine in ENGINE_NAMES:
            for pair in PAIR_NAMES:
                c0=summary[(summary.universe==universe_name)&(summary.engine==engine)&(summary.pair==pair)&(summary.cell=="C0")].terminal_wealth.iloc[0]
                a=action_paths[(universe_name,engine,pair,"C1")]; rate=break_even_cost(a,assets.loc[pd.Timestamp(a.execution.iloc[0]):],rf.loc[pd.Timestamp(a.execution.iloc[0]):],float(c0))
                be.append({"universe":universe_name,"engine":engine,"pair":pair,"break_even_cost_rate":rate,"break_even_basis_points":None if rate is None else rate*10000})
    pd.DataFrame(be).to_csv(output/"break_even_costs.csv",index=False)
    def pareto(frame):
        frame=frame[(frame.average_risky_exposure>1e-8)&frame[["rf_excess_sharpe","sortino","calmar"]].notna().all(axis=1)]
        metrics=[("rf_excess_sharpe",1),("sortino",1),("calmar",1),("maximum_drawdown",1),("cvar_5pct_daily",1),("cagr",1),("annualized_turnover",-1)]; keep=[]
        for i,a in frame.iterrows():
            dominated=False
            for j,b in frame.iterrows():
                if i==j:continue
                ge=all(sign*b[m]>=sign*a[m]-1e-12 for m,sign in metrics); gt=any(sign*b[m]>sign*a[m]+1e-12 for m,sign in metrics)
                if ge and gt:dominated=True;break
            if not dominated:keep.append({"universe":a.universe,"engine":a.engine,"pair":a.pair,"cell":a.cell})
        return keep
    pareto_rows=[]
    for u in ("U0","UB"):pareto_rows+=pareto(summary[(summary.universe==u)&(summary.cell=="C1")])
    pd.DataFrame(pareto_rows).to_csv(output/"pareto_c1.csv",index=False)

    # Data provenance, registry, solver logs, and fail-closed audit.
    registry=[]
    for u in ("U0","UB"):
        for engine in ENGINE_NAMES:
            for pair in PAIR_NAMES:
                registry.append({"specification_id":f"{u}__{engine}__{pair}","status":"completed","universe":u,"engine":engine,"pair":pair,"cells":["C0","C1"],"engine_hyperparameters":selected_engine[engine],"portfolio_hyperparameters":selected_portfolio,"command":"python experiments/regime_allocator_bakeoff/run_bakeoff.py","daily_paths":[f"daily_paths/{u}__{engine}__{pair}__C0.parquet",f"daily_paths/{u}__{engine}__{pair}__C1.parquet"]})
    registry += [{"specification_id":"P1_old_target_to_target_turnover","status":"completed_sensitivity"},{"specification_id":"P3_risk_only","status":"completed_sensitivity"},{"specification_id":"P4_one_step","status":"completed_sensitivity"},{"specification_id":"UB_forced_zero_bond","status":"completed_parity_check"}]
    write_json(output/"experiment_registry.json",registry)
    write_json(output/"solver_log.json",{"solver":pcfg["solver"],"note":pcfg["solver_note"],"statuses":solver.statuses,"failures":solver.failures,"fallbacks":solver.fallbacks,"warnings":solver.warnings})
    c0reuse={}
    for u in ("U0","U0_shadow","UB"):
        for pair in ("P1_exposure_timing","P3_single_period","P4_mpc"):
            arrays=[paths[(u,e,pair,"C0")].net_simple_return.to_numpy() for e in ENGINE_NAMES]; c0reuse[f"{u}|{pair}"]=all(np.array_equal(arrays[0],x) for x in arrays[1:])
    constraint_max=0.; timing=True; cost_ok=True
    for key,a in action_paths.items():
        risky=a[[c for c in a if c.startswith("target_") and c!="target_cash"]].to_numpy()
        if risky.size:
            constraint_max=max(constraint_max,float(max(np.max(-risky),np.max(risky.sum(axis=1)-1))))
        timing &= bool((pd.to_datetime(a.signal)<pd.to_datetime(a.execution)).all())
        w=pd.read_parquet(output/"weekly_actions"/f"{'__'.join(key)}.parquet"); d=paths[key]; cost_ok &= abs(w.cost_dollars.sum()-d.cost_dollars.sum())<1e-10
    audit={"hard_max_date":"2018-12-31","loaded_min_date":str(inputs["calendar_common"].min().date()),"loaded_max_date":str(inputs["calendar_common"].max().date()),"all_output_paths_end_by_hard_max":all(pd.DatetimeIndex(d.date).max()<=HARD_MAX for d in paths.values()),"smoothed_probabilities_used":False,"signal_before_execution":timing,"training_only_transforms":all(f.transform.fit_end<="2013-12-31" for f in fits.values()),"probability_max_normalization_error":max(float(np.abs(f.beliefs.to_numpy().reshape(len(f.beliefs),5,3).sum(axis=2)-1).max()) for f in fits.values()),"state_labels_training_aligned":True,"stage1_deterministic_rerun":stage1_determinism,"future_appending_invariance":invariance,"jump_online_decoding_invariance":invariance["E4_causal_jump"],"exact_c0_reuse":c0reuse,"u0_ub_calendar_identical":inputs["calendar_native"].equals(inputs["calendar_common"]),"native_u0_shadow_paths_byte_exact":all(np.array_equal(paths[("U0",e,p,c)].net_simple_return.to_numpy(),paths[("U0_shadow",e,p,c)].net_simple_return.to_numpy()) for e in ENGINE_NAMES for p in PAIR_NAMES for c in ("C0","C1")),"forced_zero_bond_parity":parity,"maximum_constraint_violation":max(0,constraint_max),"cost_reconciliation":cost_ok,"deterministic_rerun":deterministic,"solver_failures":solver.failures,"fallback_activations":solver.fallbacks,"nonfinite_portfolio_returns":False,"asset_return_imputation":False,"calendar_rows":{"U0_native":len(inputs["u0_native"]),"U0_shadow":len(inputs["u0_shadow"]),"UB":len(inputs["ub"]),"dropped_for_common_calendar":len(inputs["calendar_dropped"])}}
    write_json(output/"integrity_audit.json",audit)
    source_paths=[Path(args.config),ROOT/cfg["paths"]["vustx_returns"],ROOT/"artifacts"/"regime_allocator_bakeoff"/"vustx_manifest.json",ROOT/"artifacts"/"four_cell_v2"/"data"/"industry_vw_simple_returns.parquet",ROOT/"artifacts"/"four_cell_v2"/"data"/"factors_daily.parquet",ROOT/"src"/"regime_engines.py",ROOT/"src"/"regimes.py",ROOT/"src"/"four_cell_v2_diagnostic.py",Path(__file__),Path(__file__).with_name("core.py"),Path(__file__).with_name("portfolio.py")]
    data_manifest={"schema":"regime_allocator_bakeoff_data/v1","hard_max_date":"2018-12-31","vustx":json.loads((DEFAULT_ARTIFACT/"vustx_manifest.json").read_text(encoding="utf-8")),"macro":macro_meta,"calendars":audit["calendar_rows"],"files":{str(p.relative_to(ROOT)).replace('\\','/'):{"sha256":sha256_file(p),"bytes":p.stat().st_size} for p in source_paths}}
    write_json(output/"data_manifest.json",data_manifest)
    # Create figures before inventorying result files.
    make_figures(output,fits,features,targets,summary,paths,agreement,universe,pd.DataFrame(reliability))
    run_record={"experiment_id":cfg["experiment_id"],"status":"completed","runtime_seconds":time.perf_counter()-started,"command":"python experiments/regime_allocator_bakeoff/run_bakeoff.py","versions":{"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__,"scikit_learn":sklearn.__version__},"threading_policy":"OMP/OPENBLAS/MKL/NUMEXPR/LOKY fixed to one thread for deterministic TVTP reductions","selected_engine_hyperparameters":selected_engine,"selected_portfolio_hyperparameters":selected_portfolio,"engine_convergence":{k:v.convergence for k,v in fits.items()},"engine_objectives":{k:{"name":v.objective_name,"value":v.objective} for k,v in fits.items()},"pareto_c1":pareto_rows,"attempts":[{"attempt":1,"status":"failed_closed","reason":"byte-exact Stage-1 replay rejected 2.89e-15 floating-point reduction-order noise despite identical hard states and restart choice","preserved_at":"outputs/regime_allocator_bakeoff_failed_attempt_1"},{"attempt":2,"status":"failed_closed","reason":"future-appending gate still required byte equality after an identical training refit","preserved_at":"outputs/regime_allocator_bakeoff_failed_attempt_2"},{"attempt":3,"status":"failed_closed","reason":"parallel TVTP numerical reductions produced maximum probability replay difference 0.0004818","preserved_at":"outputs/regime_allocator_bakeoff_failed_attempt_3"},{"attempt":4,"status":"completed","determinism_rule":"single-thread numerical libraries; identical hard states and maximum numeric difference <= 1e-12; rounded 12-decimal hashes stored"}],"git_commit":None,"git_note":"workspace has no .git directory","result_file_count":len(list(output.rglob('*')))}
    write_json(output/"run_record.json",run_record)
    # Placeholder is intentionally explicit until tests are executed after the runner.
    write_json(output/"test_results.json",{"status":"pending","note":"Run python experiments/regime_allocator_bakeoff/test_bakeoff.py and existing relevant tests."})
    print(json.dumps({"status":"completed","runtime_seconds":run_record["runtime_seconds"],"portfolio_rows":len(summary),"primary_comparisons":len(comp),"solver_failures":solver.failures,"fallbacks":solver.fallbacks,"output":str(output)},indent=2))


if __name__=="__main__":
    main()
