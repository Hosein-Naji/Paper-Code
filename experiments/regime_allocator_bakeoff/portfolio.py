"""Allocation rules and drift-aware self-financing execution for the bake-off."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from .core import HARD_MAX, TRAIN_END, hard_guard


@dataclass
class SolverLog:
    statuses: list[dict] = field(default_factory=list)
    failures: int = 0
    fallbacks: int = 0
    warnings: list[str] = field(default_factory=list)


def weekly_decisions(calendar: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    hard_guard(calendar, "decision calendar")
    iso = calendar.isocalendar(); keys = list(zip(iso.year, iso.week))
    starts = [i for i in range(1, len(calendar)) if keys[i] != keys[i-1]]
    rows=[]
    for j, i in enumerate(starts):
        execution, signal = calendar[i], calendar[i-1]
        if execution < start or execution > end: continue
        next_i = starts[j+1] if j+1 < len(starts) else len(calendar)
        rows.append({"signal":signal,"execution":execution,"start":i,"end":next_i})
    out=pd.DataFrame(rows)
    if not out.empty:
        hard_guard(out["signal"], "decision signals"); hard_guard(out["execution"], "decision executions")
    return out


def capped_gmv(cov: np.ndarray, caps: np.ndarray, log: SolverLog | None=None,
               context="gmv") -> np.ndarray:
    n=len(cov); scale=max(float(np.mean(np.diag(cov))),1e-18); c=cov/scale
    x0=np.minimum(np.full(n,1/n),caps); x0=x0/x0.sum()
    res=minimize(lambda w:float(w@c@w),x0,method="SLSQP",bounds=list(zip(np.zeros(n),caps)),
                 constraints={"type":"eq","fun":lambda w:w.sum()-1},
                 options={"ftol":1e-12,"maxiter":1500})
    residual=max(abs(res.x.sum()-1),max(0,float(np.max(res.x-caps))),max(0,float(-np.min(res.x))))
    if log is not None: log.statuses.append({"context":context,"success":bool(res.success),"status":int(res.status),"message":str(res.message),"residual":residual})
    if not res.success or residual>1e-7:
        if log is not None: log.failures+=1
        raise RuntimeError(f"{context} failed: {res.message}; residual={residual}")
    w=np.clip(res.x,0,caps); return w/w.sum()


def erc_weights(cov: np.ndarray, caps: np.ndarray, log: SolverLog | None=None,
                context="erc") -> np.ndarray:
    n=len(cov); iv=1/np.sqrt(np.maximum(np.diag(cov),1e-18)); x0=iv/iv.sum()
    def obj(w):
        v=float(w@cov@w); rc=w*(cov@w); return float(np.sum((rc-v/n)**2))/max(v*v,1e-24)
    res=minimize(obj,x0,method="SLSQP",bounds=list(zip(np.zeros(n),caps)),
                 constraints={"type":"eq","fun":lambda w:w.sum()-1},options={"ftol":1e-12,"maxiter":2000})
    residual=max(abs(res.x.sum()-1),max(0,float(np.max(res.x-caps))),max(0,float(-np.min(res.x))))
    if log is not None: log.statuses.append({"context":context,"success":bool(res.success),"status":int(res.status),"message":str(res.message),"residual":residual})
    if not res.success or residual>1e-7:
        if log is not None: log.failures+=1; log.fallbacks+=1; log.warnings.append(f"{context}: inverse-volatility fallback")
        x0=np.minimum(x0,caps); return x0/x0.sum()
    return np.clip(res.x,0,caps)/np.clip(res.x,0,caps).sum()


def moments(weekly_returns: pd.DataFrame, beliefs_current: pd.DataFrame,
            train_end=TRAIN_END) -> dict:
    common=weekly_returns.index.intersection(beliefs_current.index)
    r=weekly_returns.loc[common]; p=beliefs_current.loc[common]
    tr=common<=train_end; r=r.loc[tr]; p=p.loc[tr]
    pooled_mu=r.mean().to_numpy(); pooled_cov=LedoitWolf().fit(r).covariance_
    state_mu=[]; state_cov=[]; ess=[]
    a=r.to_numpy()
    for k in range(3):
        w=p.iloc[:,k].to_numpy(); w=w/w.sum(); ess.append(float(1/np.sum(w*w)))
        mu=np.sum(w[:,None]*a,axis=0); x=a-mu
        # Weighted covariance followed by conservative diagonal shrinkage.
        cov=(x*w[:,None]).T@x; alpha=min(0.35,12/max(ess[-1],1)); cov=(1-alpha)*cov+alpha*np.diag(np.diag(cov))
        cov=(cov+cov.T)/2+np.eye(len(mu))*1e-10
        state_mu.append(mu); state_cov.append(cov)
    return {"pooled_mu":pooled_mu,"pooled_cov":pooled_cov,"state_mu":np.asarray(state_mu),
            "state_cov":np.asarray(state_cov),"state_ess":ess,"rows":int(len(r))}


def mixture_moments(p: np.ndarray, state_mu: np.ndarray, state_cov: np.ndarray,
                    pooled_mu: np.ndarray, mean_shrinkage: float,
                    risk_only=False) -> tuple[np.ndarray,np.ndarray]:
    sm=(1-mean_shrinkage)*state_mu+mean_shrinkage*pooled_mu[None]
    if risk_only: sm=np.tile(pooled_mu,(3,1))
    mu=p@sm
    second=sum(float(p[k])*(state_cov[k]+np.outer(sm[k],sm[k])) for k in range(3))
    cov=(second-np.outer(mu,mu)); cov=(cov+cov.T)/2
    eig=np.linalg.eigvalsh(cov)
    if eig.min()<1e-10: cov+=np.eye(len(mu))*(1e-10-eig.min())
    return mu,cov


def solve_single(mu_excess: np.ndarray, cov: np.ndarray, prev: np.ndarray,
                 caps: np.ndarray, gamma: float, trading_penalty: float,
                 cost_rate: float, log: SolverLog, context: str) -> np.ndarray:
    n=len(mu_excess); x0=np.minimum(np.maximum(prev,0),caps)
    if x0.sum()>1: x0/=x0.sum()
    def obj(w):
        d=w-prev
        return float(-mu_excess@w+.5*gamma*w@cov@w+(trading_penalty+cost_rate)*np.abs(d).sum())
    res=minimize(obj,x0,method="SLSQP",bounds=list(zip(np.zeros(n),caps)),
                 constraints={"type":"ineq","fun":lambda w:1-w.sum()},options={"ftol":1e-10,"maxiter":800})
    residual=max(max(0,float(res.x.sum()-1)),max(0,float(np.max(res.x-caps))),max(0,float(-np.min(res.x))))
    log.statuses.append({"context":context,"success":bool(res.success),"status":int(res.status),"message":str(res.message),"residual":residual})
    if not res.success or residual>1e-7:
        log.failures+=1; log.fallbacks+=1; log.warnings.append(f"{context}: previous feasible allocation fallback")
        return x0
    return np.clip(res.x,0,caps)


def solve_mpc(mus_excess: np.ndarray, covs: np.ndarray, prev: np.ndarray,
              caps: np.ndarray, gamma: float, trading_aversion: float,
              cost_rate: float, log: SolverLog, context: str) -> np.ndarray:
    h,n=mus_excess.shape; x0=np.tile(prev,(h,1)); x0=np.minimum(np.maximum(x0,0),caps)
    def obj(flat):
        w=flat.reshape(h,n); total=0.0; prior=prev
        for j in range(h):
            d=w[j]-prior
            total += -mus_excess[j]@w[j]+.5*gamma*w[j]@covs[j]@w[j]
            total += cost_rate*np.abs(d).sum()+trading_aversion*np.square(d).sum()
            prior=w[j]
        return float(total)
    constraints=[{"type":"ineq","fun":lambda z,j=j:1-z.reshape(h,n)[j].sum()} for j in range(h)]
    res=minimize(obj,x0.ravel(),method="SLSQP",bounds=list(zip(np.zeros(h*n),np.tile(caps,h))),
                 constraints=constraints,options={"ftol":1e-10,"maxiter":1200})
    w=res.x.reshape(h,n); residual=max(max(0,float(np.max(w.sum(axis=1)-1))),
        max(0,float(np.max(w-caps))),max(0,float(-np.min(w))))
    log.statuses.append({"context":context,"success":bool(res.success),"status":int(res.status),"message":str(res.message),"residual":residual,"horizon":h})
    if not res.success or residual>1e-7:
        log.failures+=1; log.fallbacks+=1; log.warnings.append(f"{context}: previous feasible allocation fallback")
        return prev.copy()
    return np.clip(w[0],0,caps)


def build_actions(pair: str, cell: str, engine_beliefs: pd.DataFrame,
                  decisions: pd.DataFrame, weekly_returns: pd.DataFrame,
                  daily_assets: pd.DataFrame, daily_rf: pd.Series, params: dict,
                  solver_log: SolverLog, risk_only=False, one_step=False) -> tuple[pd.DataFrame, dict]:
    names=list(daily_assets.columns); n=len(names); bond=("VUSTX" in names); eq_n=12
    caps=np.array([params["industry_cap"]]*eq_n+([params["bond_cap"]] if bond else []),float)
    tr_daily=daily_assets.loc[:TRAIN_END]
    cov_daily=LedoitWolf().fit(tr_daily).covariance_
    eq_cov=LedoitWolf().fit(tr_daily.iloc[:,:eq_n]).covariance_
    eq_w=capped_gmv(eq_cov,np.full(eq_n,params["industry_cap"]),solver_log,"equity_sleeve_gmv")
    all_w=capped_gmv(cov_daily,caps,solver_log,"all_asset_gmv")
    pcur=engine_beliefs[[c for c in engine_beliefs if c.startswith("p_current_")]]
    mm=moments(weekly_returns,pcur)
    rf_week=(1+daily_rf).groupby([daily_rf.index.isocalendar().year,daily_rf.index.isocalendar().week]).prod()-1
    rf_week.index=weekly_returns.index[:len(rf_week)] if len(rf_week)==len(weekly_returns) else rf_week.index
    avg_rf=float(daily_rf.loc[:TRAIN_END].mean()*5)
    targets=[]; state="equity"; switches=0
    prev=np.zeros(n)
    # Training-average C1 defensive allocation for P2 C0.
    train_p=engine_beliefs.loc[:TRAIN_END]
    entry=float(params.get("entry_threshold",.6)); exit_=float(params.get("exit_threshold",.6))
    if pair=="P2_defensive_rotation":
        flags=[]; st="equity"
        for _,row in train_p.iterrows():
            if row["p_h1_stress"]>entry: st="defensive"
            elif row["p_h1_calm_growth"]>exit_: st="equity"
            flags.append(st=="equity")
        train_equity_average=float(np.mean(flags))
    else: train_equity_average=None
    for j,d in decisions.iterrows():
        sig=pd.Timestamp(d.signal); p1=engine_beliefs.loc[:sig,[f"p_h1_{s}" for s in ("calm_growth","intermediate_transition","stress")]].iloc[-1].to_numpy()
        if pair=="P1_exposure_timing":
            if cell=="C0":
                var=float(all_w@cov_daily@all_w)*252; e=min(1,params["target_volatility"]/math.sqrt(max(var,1e-18)))
            else:
                _,cov=mixture_moments(p1,mm["state_mu"],mm["state_cov"],mm["pooled_mu"],1.0,True)
                var=float(all_w@cov@all_w)*52; e=min(1,params["target_volatility"]/math.sqrt(max(var,1e-18)))
            target=e*all_w
        elif pair=="P2_defensive_rotation":
            if cell=="C0": eq=float(train_equity_average)
            else:
                old=state
                if p1[2]>entry: state="defensive"
                elif p1[0]>exit_: state="equity"
                if state!=old: switches+=1
                eq=1.0 if state=="equity" else 0.0
            target=np.zeros(n); target[:eq_n]=eq*eq_w
            if bond and params["bond_cap"] > 0: target[-1]=1-eq
        else:
            if cell=="C0": mu,cov=mm["pooled_mu"],mm["pooled_cov"]
            else:
                mu,cov=mixture_moments(p1,mm["state_mu"],mm["state_cov"],mm["pooled_mu"],params["mean_shrinkage"],risk_only)
            mu_excess=mu-avg_rf
            if pair=="P3_single_period":
                target=solve_single(mu_excess,cov,prev,caps,params["risk_aversion"],params["trading_penalty"],params["cost_rate"],solver_log,f"{pair}_{cell}_{sig.date()}")
            elif pair=="P4_mpc":
                if one_step:
                    target=solve_single(mu_excess,cov,prev,caps,params["risk_aversion"],params["trading_penalty"],params["cost_rate"],solver_log,f"{pair}_one_step_{cell}_{sig.date()}")
                else:
                    mus=[]; covs=[]
                    for h in range(1,5):
                        if cell=="C0": mh,ch=mm["pooled_mu"],mm["pooled_cov"]
                        else:
                            ph=engine_beliefs.loc[:sig,[f"p_h{h}_{s}" for s in ("calm_growth","intermediate_transition","stress")]].iloc[-1].to_numpy()
                            mh,ch=mixture_moments(ph,mm["state_mu"],mm["state_cov"],mm["pooled_mu"],params["mean_shrinkage"],risk_only)
                        mus.append(mh-avg_rf); covs.append(ch)
                    target=solve_mpc(np.asarray(mus),np.asarray(covs),prev,caps,params["risk_aversion"],params["trading_penalty"],params["cost_rate"],solver_log,f"{pair}_{cell}_{sig.date()}")
            else: raise ValueError(pair)
        target=np.asarray(target,float); prev=target.copy()
        targets.append({"signal":sig,"execution":pd.Timestamp(d.execution),**{f"target_{k}":target[i] for i,k in enumerate(names)},
                        "target_cash":1-target.sum(),"predicted_stress_h1":p1[2],"predicted_calm_h1":p1[0]})
    return pd.DataFrame(targets), {"training_average_equity_allocation":train_equity_average,"defensive_switches":switches,
                                  "state_moments":{"state_ess":mm["state_ess"],"rows":mm["rows"]}}


def execute(actions: pd.DataFrame, daily_assets: pd.DataFrame, daily_rf: pd.Series,
            cost_rate: float, old_target_turnover=False) -> tuple[pd.DataFrame,pd.DataFrame]:
    hard_guard(actions["execution"],"execution actions"); hard_guard(daily_assets,"execution assets")
    names=list(daily_assets.columns); idx=daily_assets.index; position={d:i for i,d in enumerate(idx)}
    risky=np.zeros(len(names)); cash=1.0; wealth=1.0; previous_target=np.zeros(len(names))
    daily_rows=[]; weekly_rows=[]
    for j,a in actions.iterrows():
        ex=pd.Timestamp(a.execution); start=position[ex]
        end=position[pd.Timestamp(actions.iloc[j+1].execution)] if j+1<len(actions) else len(idx)
        target=np.array([a[f"target_{k}"] for k in names],float); target_cash=1-target.sum()
        pretrade=risky.copy(); pretrade_cash=cash
        turnover=float(np.abs(target-(previous_target if old_target_turnover else pretrade)).sum())
        cost_fraction=cost_rate*turnover; cost_dollars=wealth*cost_fraction
        wealth_after_cost=wealth-cost_dollars
        weekly={"signal":a.signal,"execution":ex,"turnover":turnover,"cost_fraction":cost_fraction,
                "cost_dollars":cost_dollars,"wealth_before_trade":wealth,"wealth_after_cost":wealth_after_cost,
                "previous_target_cash":1-previous_target.sum(),"pretrade_cash":pretrade_cash,"posttrade_cash":target_cash,
                "predicted_stress_h1":a.predicted_stress_h1,"predicted_calm_h1":a.predicted_calm_h1}
        for i,k in enumerate(names):
            weekly[f"previous_target_{k}"]=previous_target[i]; weekly[f"pretrade_{k}"]=pretrade[i]; weekly[f"posttrade_{k}"]=target[i]
        risky=target.copy(); cash=target_cash; previous_target=target.copy(); wealth=wealth_after_cost
        for q in range(start,end):
            date=idx[q]; r=daily_assets.iloc[q].to_numpy(float); rf=float(daily_rf.iloc[q])
            risky_before=risky.copy(); cash_before=cash
            gross=float(risky_before@r+cash_before*rf); before=wealth
            wealth*=1+gross
            net=wealth/(weekly["wealth_before_trade"] if q==start else before)-1 if q==start else gross
            denom=1+gross
            risky=risky*(1+r)/denom; cash=cash*(1+rf)/denom
            row={"date":date,"gross_simple_return":gross,"net_simple_return":net,
                               "transaction_cost":cost_fraction if q==start else 0.0,
                               "cost_dollars":cost_dollars if q==start else 0.0,"wealth":wealth,
                               "risky_exposure":risky.sum(),"cash_weight":cash,
                               "cash_contribution":cash_before*rf}
            for ii,name in enumerate(names):
                row[f"weight_before_return_{name}"]=risky_before[ii]
                row[f"contribution_{name}"]=risky_before[ii]*r[ii]
            daily_rows.append(row)
        weekly_rows.append(weekly)
    daily=pd.DataFrame(daily_rows); weekly=pd.DataFrame(weekly_rows)
    if daily.empty or not np.isfinite(daily.select_dtypes("number")).all().all() or np.any(1+daily.net_simple_return<=0):
        raise RuntimeError("nonfinite or ruined portfolio path")
    if abs(weekly.cost_dollars.sum()-daily.cost_dollars.sum())>1e-10:
        raise RuntimeError("cost reconciliation failed")
    hard_guard(daily["date"],"daily portfolio output")
    return daily,weekly


def path_metrics(daily: pd.DataFrame, weekly: pd.DataFrame, rf: pd.Series) -> dict:
    r=daily.net_simple_return.to_numpy(); dates=pd.DatetimeIndex(daily.date); rf_a=rf.reindex(dates).to_numpy()
    log=np.log1p(r); years=len(r)/252; wealth=np.exp(np.cumsum(log)); peak=np.maximum.accumulate(np.r_[1.,wealth])[1:]; dd=wealth/peak-1
    sd=r.std(ddof=1); ex=r-rf_a; downside=np.minimum(r,0); ddev=np.sqrt(np.mean(downside**2))*np.sqrt(252); q=np.quantile(r,.05)
    cagr=np.exp(log.sum()/years)-1
    sharpe=float(r.mean()/sd*np.sqrt(252)) if sd>1e-14 else np.nan
    ex_sd=ex.std(ddof=1); rf_sharpe=float(ex.mean()/ex_sd*np.sqrt(252)) if ex_sd>1e-14 else np.nan
    sortino=float(r.mean()*252/ddev) if ddev>1e-14 else np.nan
    calmar=float(cagr/abs(dd.min())) if abs(dd.min())>1e-14 else np.nan
    return {"annualized_mean_net_log_return":float(log.mean()*252),"cagr":float(cagr),"annualized_volatility":float(sd*np.sqrt(252)),
            "sharpe":sharpe,"rf_excess_sharpe":rf_sharpe,
            "sortino":sortino,"calmar":calmar,"maximum_drawdown":float(dd.min()),
            "var_5pct_daily":float(q),"cvar_5pct_daily":float(r[r<=q].mean()),"downside_deviation":float(ddev),
            "terminal_wealth":float(wealth[-1]),"total_turnover":float(weekly.turnover.sum()),
            "annualized_turnover":float(weekly.turnover.sum()/years),"total_cost_fraction":float(weekly.cost_fraction.sum()),
            "total_cost_dollars":float(weekly.cost_dollars.sum()),"average_risky_exposure":float(daily.risky_exposure.mean()),
            "minimum_risky_exposure":float(daily.risky_exposure.min()),"maximum_risky_exposure":float(daily.risky_exposure.max()),
            "rebalances":int(len(weekly)),"observations":int(len(daily))}


def break_even_cost(actions: pd.DataFrame, assets: pd.DataFrame, rf: pd.Series,
                    baseline_terminal: float, upper=0.05) -> float | None:
    lo,hi=0.,upper
    d,_=execute(actions,assets,rf,hi)
    if d.wealth.iloc[-1]>baseline_terminal:return None
    for _ in range(32):
        mid=(lo+hi)/2; d,_=execute(actions,assets,rf,mid)
        if d.wealth.iloc[-1]>=baseline_terminal:lo=mid
        else:hi=mid
    return float((lo+hi)/2)
