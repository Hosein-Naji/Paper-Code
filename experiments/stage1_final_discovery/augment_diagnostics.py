"""Add supervised JM forecasts, saved beliefs, reliability data, and required figures."""
from __future__ import annotations
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT=Path(__file__).resolve().parents[2]; HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(HERE/"_vendor"))
from jumpmodels.jump import JumpModel
from experiments.stage1_final_discovery.run_discovery import (
    HARD_MAX, TRAIN_END, VALID_START, build_features, fit_transform, guard, load_inputs,
    train_final_detector, weekly_frame, weekly_targets,
)


def stats(y,p):
    p=np.clip(np.asarray(p,float),1e-8,1-1e-8); y=np.asarray(y,int)
    return {"brier":float(brier_score_loss(y,p)),"log_loss":float(log_loss(y,p)),
            "auc":float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None}


def supervised_jump(daily_x,target,folds,selections,seed):
    rows=[]; columns=list(daily_x.columns)
    for model_name,continuous in (("DiscreteJM",False),("CJM",True)):
        penalty=float(selections[model_name]["statistical_penalty"])
        for fi,fold in enumerate(folds,1):
            fit_end,start,end=map(pd.Timestamp,(fold["fit_end"],fold["assess_start"],fold["assess_end"]))
            use=daily_x.index<=end; train=daily_x.index<=fit_end
            xtr,xall,_=fit_transform(daily_x.loc[train],daily_x.loc[use])
            tr_frame=pd.DataFrame(xtr,index=daily_x.index[train],columns=columns)
            all_frame=pd.DataFrame(xall,index=daily_x.index[use],columns=columns)
            model=JumpModel(n_components=2,jump_penalty=penalty,cont=continuous,grid_size=.05,
                            random_state=seed,max_iter=100,n_init=3).fit(
                                tr_frame,ret_ser=target.loc[train,"spread"],sort_by="ret")
            online=np.asarray(model.predict_proba_online(all_frame),float)
            labels=np.asarray(model.labels_,int)
            # At t, forecast the JM/CJM state at t+1 from information available at t.
            train_classifier=np.arange(len(xtr)-1)
            y_train=labels[1:]
            empirical=np.ones((2,2))
            for t in range(1,len(labels)): empirical[labels[t-1],labels[t]]+=1
            empirical/=empirical.sum(axis=1,keepdims=True)
            valid=(all_frame.index>=start)&(all_frame.index<end)
            pos=np.flatnonzero(valid); pos=pos[pos+1<len(all_frame)]
            y_state=online[pos+1].argmax(axis=1)
            # Training-only state to next-day spread-direction mapping.
            next_spread=target.loc[tr_frame.index,"spread"].shift(-1)
            rate=np.array([np.mean(next_spread.iloc[:-1][labels[:-1]==j]>0) for j in range(2)])
            methods={
                "Markov":online[pos]@empirical,
                "Logistic":LogisticRegression(C=.1,max_iter=2000,random_state=seed).fit(xtr[train_classifier],y_train).predict_proba(xall[pos]),
                "GradientBoosting":GradientBoostingClassifier(n_estimators=100,max_depth=2,learning_rate=.03,random_state=seed).fit(xtr[train_classifier],y_train).predict_proba(xall[pos]),
            }
            realized_spread=(target.loc[all_frame.index[pos+1],"spread"].to_numpy()>0).astype(int)
            for method,p in methods.items():
                state_probability=p[:,1]; state_score=stats(y_state,state_probability)
                spread_probability=p@rate; spread_score=stats(realized_spread,spread_probability)
                rows.append({"model":model_name,"penalty":penalty,"fold":fi,"method":method,"n":len(pos),
                             "state_brier":state_score["brier"],"state_log_loss":state_score["log_loss"],"state_auc":state_score["auc"],
                             "spread_direction_brier":spread_score["brier"],"spread_direction_log_loss":spread_score["log_loss"],"spread_direction_auc":spread_score["auc"]})
    return pd.DataFrame(rows)


def reliability(name,dates,p,y,bins=8):
    rows=[]
    q=pd.qcut(pd.Series(p),q=bins,duplicates="drop")
    for interval in q.cat.categories:
        use=(q==interval).to_numpy()
        rows.append({"series":name,"bin":str(interval),"n":int(use.sum()),"mean_probability":float(np.mean(p[use])),"observed_frequency":float(np.mean(y[use]))})
    return rows


def main():
    cfg=yaml.safe_load((ROOT/"config/stage1_final_discovery.yaml").read_text())
    out=ROOT/"outputs/stage1_final_discovery"; figs=out/"figures"; figs.mkdir(exist_ok=True)
    data=load_inputs(cfg); daily_x,daily_target,families=build_features(data)
    weekly_x=weekly_frame(daily_x); wt=weekly_targets(daily_target,weekly_x.index)
    selected=json.loads((out/"selected_hyperparameters.json").read_text())
    jump=supervised_jump(daily_x[families["F_OPPORTUNITY_TARGETED"]],daily_target,cfg["training"]["folds"],selected["jump_models"],cfg["governance"]["seed"])
    jump.to_csv(out/"supervised_regime_forecast.csv",index=False)

    fits={}
    for role in ("risk","opportunity"):
        spec=selected[role]; engine=spec["engine"]; family=spec["family"]; k=int(spec["states"])
        z=weekly_x[["vix","credit","term"]] if engine=="TVTPHMM" else None
        fit=train_final_detector(engine,k,weekly_x[families[family]],wt,cfg["training"]["restarts"],z)
        fit["engine"]=engine; fit["family"]=family; fits[role]=fit
        frame=pd.DataFrame(fit["p"],index=weekly_x.index,columns=[f"p_current_state_{j}" for j in range(k)])
        forecast=fit["p"]@fit["a"]
        for j in range(k): frame[f"p_h1_state_{j}"]=forecast[:,j]
        frame.to_parquet(out/f"beliefs_{role}.parquet")

    # Reliability for validation H1 risk and opportunity events.
    rel=[]; valid=(weekly_x.index>=VALID_START)&wt.variance.shift(-1).notna(); train=(weekly_x.index<=TRAIN_END-pd.Timedelta(days=7))
    for role,fit in fits.items():
        p=fit["p"]@fit["a"]; k=p.shape[1]
        if role=="risk":
            future=wt.variance.shift(-1); threshold=float(future.loc[train].quantile(.8));
            state_rate=np.array([np.average(future.loc[train]>threshold,weights=fit["p"][train,j]) for j in range(k)])
            pred=p[valid]@state_rate; y=(future.loc[valid]>threshold).to_numpy()
        else:
            future=wt.spread.shift(-1); state_rate=np.array([np.average(future.loc[train]>0,weights=fit["p"][train,j]) for j in range(k)])
            pred=p[valid]@state_rate; y=(future.loc[valid]>0).to_numpy()
        rel+=reliability(role,pd.DatetimeIndex(weekly_x.index[valid]),pred,y)
    rel_df=pd.DataFrame(rel); rel_df.to_csv(out/"reliability_diagrams.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,(name,g) in zip(axes,rel_df.groupby("series")):
        ax.plot([0,1],[0,1],ls='--',color='gray'); ax.plot(g.mean_probability,g.observed_frequency,marker='o'); ax.set_title(name); ax.set_xlabel('forecast'); ax.set_ylabel('observed')
    fig.tight_layout(); fig.savefig(figs/"reliability_diagrams.png",dpi=150); plt.close(fig)

    # Timelines around training crises and validation.
    periods=[("dotcom_2000_2002",pd.Timestamp("1999-01-01"),pd.Timestamp("2003-12-31")),
             ("gfc_2008",pd.Timestamp("2007-01-01"),pd.Timestamp("2009-12-31")),
             ("validation_2014_2018",VALID_START,HARD_MAX)]
    for label,start,end in periods:
        mask=(weekly_x.index>=start)&(weekly_x.index<=end); fig,axes=plt.subplots(2,1,figsize=(12,6),sharex=True)
        for ax,(role,fit) in zip(axes,fits.items()):
            ax.stackplot(weekly_x.index[mask],fit["p"][mask].T,labels=[f"state {j}" for j in range(fit["p"].shape[1])]); ax.set_title(f"{role}: filtered current beliefs"); ax.legend(loc='upper left',ncol=3,fontsize=7)
        fig.tight_layout(); fig.savefig(figs/f"state_timeline_{label}.png",dpi=150); plt.close(fig)

    # Sparse-model feature weights at its statistical penalty, averaged across folds.
    jm=pd.read_csv(out/"jump_model_ablation.csv"); pen=selected["jump_models"]["SparseJM"]["statistical_penalty"]
    subset=jm[(jm.model=="SparseJM")&(jm.penalty==pen)&jm.failure.isna()]
    values=[]
    for item in subset.feature_weights: values.append(json.loads(item))
    mean=pd.Series({c:np.mean([v[c] for v in values]) for c in values[0]}).sort_values()
    fig,ax=plt.subplots(figsize=(8,5)); mean.plot(kind='barh',ax=ax); ax.set_title('Sparse JM feature weights (training folds)'); fig.tight_layout(); fig.savefig(figs/"sparse_feature_weights.png",dpi=150); plt.close(fig)

    # Supervised comparison plot.
    avg=jump.groupby(["model","method"])["spread_direction_brier"].mean().unstack()
    fig,ax=plt.subplots(figsize=(7,4)); avg.plot(kind='bar',ax=ax); ax.set_ylabel('spread-direction Brier (lower better)'); fig.tight_layout(); fig.savefig(figs/"supervised_vs_markov.png",dpi=150); plt.close(fig)
    print(json.dumps({"supervised_rows":len(jump),"beliefs_saved":list(fits),"figures":len(list(figs.glob('*.png')))},indent=2))


if __name__=="__main__": main()
