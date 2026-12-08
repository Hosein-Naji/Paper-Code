"""Validation-only C0/C1 mechanics check for all detector/action cadences."""
from __future__ import annotations
import json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.four_cell_v2_diagnostic import *

def metrics(r):
    r=np.asarray(r,float); wealth=np.cumprod(1+r); peak=np.maximum.accumulate(wealth); downside=r[r<0]
    return {"observations":len(r),"net_wealth":float(wealth[-1]),"annualized_mean":float(r.mean()*252),
      "annualized_volatility":float(r.std(ddof=1)*np.sqrt(252)),"sharpe":float(r.mean()/r.std(ddof=1)*np.sqrt(252)),
      "sortino":float(r.mean()/downside.std(ddof=1)*np.sqrt(252)) if len(downside)>1 else None,
      "maximum_drawdown":float(np.min(wealth/peak-1)),"cvar_05":float(np.mean(r[r<=np.quantile(r,.05)]))}

def run_pair(detector,action,vw,rf,posterior,cfg):
    train=vw.index<=pd.Timestamp("2013-12-31"); val=~train
    current=posterior.iloc[:,:3].reindex(vw.index,method="ffill"); h1=posterior.iloc[:,3:6].reindex(vw.index,method="ffill"); h2=posterior.iloc[:,6:9].reindex(vw.index,method="ffill")
    responsibilities=current.loc[train].dropna(); ret_train=vw.loc[responsibilities.index]
    covs=[]; cov_meta=[]
    for k in range(3):
        c,m=shrinkage_covariance(ret_train.to_numpy(),responsibilities.iloc[:,k].to_numpy()); covs.append(c); cov_meta.append(m)
    stationary=responsibilities.mean().to_numpy(); stationary/=stationary.sum()
    market=vw.mean(axis=1); recent=np.sqrt(market.pow(2).rolling(21).mean()*252); ref=float(recent.loc[train].dropna().mean())
    decisions=set(decision_calendar(vw.index,action)); last_w={"C0":np.full(12,1/12),"C1":np.full(12,1/12)}; last_e={"C0":0.,"C1":0.}
    out={c:[] for c in ("C0","C1")}; costs={c:[] for c in out}; exposures={c:[] for c in out}; weights={c:[] for c in out}
    for i,date in enumerate(vw.index):
        if date in decisions and i>0:
            signal=vw.index[i-1]
            probs={"C0":stationary,"C1":(h1.loc[signal].to_numpy() if action=="weekly" else .5*(h1.loc[signal].to_numpy()+h2.loc[signal].to_numpy()))}
            for cell,p in probs.items():
                if np.isfinite(p).all() and np.isfinite(recent.loc[signal]):
                    p=np.clip(p,0,None); p/=p.sum(); scale=(float(recent.loc[signal])/ref)**2
                    cov=sum(float(p[k])*covs[k] for k in range(3))*scale
                    w=long_only_gmv(cov); annual=float(np.sqrt(252*w@cov@w)); e=float(np.clip(cfg["portfolio"]["annual_volatility_target"]/max(annual,1e-12),0,1))
                    cost=cfg["portfolio"]["transaction_cost_rate"]*float(np.abs(e*w-last_e[cell]*last_w[cell]).sum())
                    last_w[cell],last_e[cell]=w,e
                else: cost=0.
                costs[cell].append((date,cost))
        for cell in out:
            gross=last_e[cell]*float(last_w[cell]@vw.loc[date].to_numpy())+(1-last_e[cell])*float(rf.loc[date])
            todays_cost=next((c for d,c in reversed(costs[cell]) if d==date),0.)
            out[cell].append(gross-todays_cost); exposures[cell].append(last_e[cell]); weights[cell].append(last_w[cell].copy())
    result={"detector":detector,"action":action,"covariance_metadata":cov_meta,"stationary_probabilities":stationary.tolist(),"cells":{}}
    for cell in out:
        series=pd.Series(out[cell],index=vw.index).loc[val]; cc=sum(c for d,c in costs[cell] if d>=pd.Timestamp("2014-01-01")); ex=np.asarray(exposures[cell])[val]; ww=np.asarray(weights[cell])[val]
        result["cells"][cell]={"metrics":metrics(series),"transaction_cost_total":float(cc),"exposure_percentiles":np.quantile(ex,[0,.01,.5,.99,1]).tolist(),"max_sleeve_weight_percentiles":np.quantile(ww.max(axis=1),[.5,.95,.99,1]).tolist()}
        result["cells"][cell]["daily_returns"]=series
    assert result["cells"]["C0"]["daily_returns"].index.equals(result["cells"]["C1"]["daily_returns"].index)
    return result

def main():
    started=time.perf_counter(); cfg=load_diagnostic_config(); root=ROOT/cfg["paths"]["artifact_root"]
    d=load_development_data(); vw=pd.concat([d["vw_train"],d["vw_validation"]]); factors=pd.concat([d["factors_train"],d["factors_validation"]]); payload={"schema":"four_cell_v2_conventional_diagnostic/v1","hard_max_date":"2018-12-31","combinations":{},"failures":[]}
    for detector in ("daily","weekly"):
      posterior=pd.read_parquet(root/f"ff_market__{detector}_posterior_term_structure.parquet"); assert_development_dates(posterior)
      for action in ("weekly","biweekly"):
        key=f"{detector}__{action}"
        try:
          r=run_pair(detector,action,vw,factors["risk_free_return"],posterior,cfg)
          for cell in ("C0","C1"): r["cells"][cell].pop("daily_returns").to_frame("net_simple_return").to_parquet(root/f"{key}__{cell}_validation_returns.parquet")
          payload["combinations"][key]=r
        except Exception as exc: payload["failures"].append({"combination":key,"error":f"{type(exc).__name__}: {exc}"})
    payload["runtime_seconds"]=time.perf_counter()-started; path=root/"conventional_results.json"; path.write_text(json.dumps(payload,indent=2),encoding="utf-8"); print(json.dumps({"path":str(path),"failures":payload["failures"],"runtime_seconds":payload["runtime_seconds"]},indent=2))
if __name__=="__main__": main()
