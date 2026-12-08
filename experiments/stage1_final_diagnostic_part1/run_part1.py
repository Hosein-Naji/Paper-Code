"""Final Stage-1 Part-1 conventional/statistical diagnostic (no RL imports).

Every return loader is predicate- or artifact-bounded at 2018-12-31.  The
experiment registry must pre-exist and is hashed before validation results are
computed.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             mean_squared_error, r2_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.stage1_final_discovery import run_discovery as rd
from experiments.regime_rl_screening.conventional import capped_gmv, execute, metrics, stationary_indices
from src.four_cell_v2_diagnostic import build_common_market_features

OUT = ROOT / "outputs" / "stage1_final_diagnostic_part1"
CFG_PATH = ROOT / "config" / "stage1_final_diagnostic_part1.yaml"
TRAIN_END = pd.Timestamp("2013-12-31")
VALID_START = pd.Timestamp("2014-01-01")
HARD_MAX = pd.Timestamp("2018-12-31")
INDUSTRIES = rd.INDUSTRIES


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def guard(x, name: str) -> None:
    idx = pd.DatetimeIndex(x.index if hasattr(x, "index") else x)
    if len(idx) and idx.max() > HARD_MAX:
        raise RuntimeError(f"{name} crossed sealed boundary: {idx.max()}")


def load_data(cfg: dict):
    old_cfg = yaml.safe_load((ROOT / "config" / "stage1_final_discovery.yaml").read_text(encoding="utf-8"))
    old = rd.load_inputs(old_cfg)
    nav = pd.read_parquet(ROOT / "artifacts" / "stage1_final_diagnostic_part1" / "multiasset_adjusted_nav_pre2019.parquet")
    nav.index = pd.DatetimeIndex(nav.index, name="date")
    nav = nav.loc[(nav.index >= pd.Timestamp(cfg["governance"]["train_start"])) & (nav.index <= HARD_MAX)]
    acquired = nav.pct_change(fill_method=None)
    common = old["industry"].index.intersection(acquired.dropna().index)
    acquired = acquired.loc[common]
    factors = old["factors"].loc[common]
    industry = old["industry"].loc[common]
    vustx = old["ub"].loc[common, "VUSTX"]
    u0 = industry.copy()
    u1 = industry.assign(VUSTX=vustx)
    u2 = pd.DataFrame({
        "US_EQ": factors.market_total_return,
        "LONG_TSY": vustx,
        "IG_CREDIT": acquired.VWESX,
        "EM_EQ": acquired.FEMKX,
        "GOLD_MINERS": acquired.FSAGX,
    }).dropna()
    u3 = acquired[["VFINX", "NAESX", "FEMKX", "VBMFX", "VUSTX", "VWEHX", "VWESX", "FSAGX"]].copy()
    # Prefer the independently frozen VUSTX construction in all portfolio work.
    u3["VUSTX"] = vustx.reindex(u3.index)
    u3 = u3.dropna()
    universes = {
        "U0": u0, "U1": u1,
        "U2_equity_only": u2[["US_EQ"]],
        "U2_plus_treasury": u2[["US_EQ","LONG_TSY"]],
        "U2_plus_credit": u2[["US_EQ","LONG_TSY","IG_CREDIT"]],
        "U2_plus_international": u2[["US_EQ","LONG_TSY","IG_CREDIT","EM_EQ"]],
        "U2": u2, "U3_feasible": u3,
    }
    for name, frame in universes.items():
        guard(frame, name)
        if frame.empty or frame.isna().any().any():
            raise RuntimeError(f"{name} failed balanced-data gate")
    return old, nav, acquired, factors, universes


def data_audit(nav: pd.DataFrame, acquired: pd.DataFrame, old: dict) -> pd.DataFrame:
    rows = []
    rows.append({"asset":"12 FF value-weighted industries","identifier":"12_Industry_Portfolios VW",
        "source":"Kenneth R. French Data Library frozen archive","return_status":"daily total return portfolio series","currency":"USD",
        "inception_or_first_usable":str(old["industry"].index.min().date()),"last_usable":str(old["industry"].index.max().date()),
        "missing_fraction":float(old["industry"].isna().mean().mean()),"duplicate_dates":int(old["industry"].index.duplicated().sum()),
        "stale_zero_return_fraction":float(old["industry"].eq(0).mean().mean()),"holiday_alignment":"French trading calendar",
        "corporate_action_dividend":"portfolio returns include distributions","proxy_splice_fee_issue":"historically reconstructed portfolios; no fund fee",
        "survivorship_lookahead":"portfolio archive is survivorship-resilient but later revisions are possible","decision":"INCLUDE U0/U1"})
    rows.append({"asset":"VUSTX","identifier":"VUSTX","source":"frozen Yahoo adjusted-close plus distribution reconciliation",
        "return_status":"mutual-fund adjusted-NAV total return","currency":"USD","inception_or_first_usable":"1986-05-19 issuer inception; 1991-01-02 study",
        "last_usable":"2018-12-31","missing_fraction":0.0,"duplicate_dates":0,
        "stale_zero_return_fraction":float(old["ub"].VUSTX.eq(0).mean()),"holiday_alignment":"intersected with French calendar",
        "corporate_action_dividend":"adjusted close; prior distribution audit frozen","proxy_splice_fee_issue":"fund expenses embedded; no splice",
        "survivorship_lookahead":"surviving fund proxy","decision":"INCLUDE U1/U2/U3"})
    roles={"VFINX":"US large-cap equity","NAESX":"US small-cap equity","FEMKX":"emerging-market equity",
           "VBMFX":"US aggregate bond","VWEHX":"US high-yield bond","VWESX":"US investment-grade long corporate bond",
           "FSAGX":"gold-mining equity, not physical gold"}
    official={"VWESX":"1973-07-09 issuer inception","FSAGX":"1985-12-16 issuer inception",
              "VFINX":"observed before 1990","NAESX":"observed before 1990","FEMKX":"1990-10-31 observed",
              "VBMFX":"observed before 1990","VWEHX":"observed before 1990"}
    for ticker, role in roles.items():
        s=nav[ticker]; r=acquired[ticker]
        rows.append({"asset":role,"identifier":ticker,"source":"Yahoo chart API adjclose, request ended 2019-01-01 exclusive",
            "return_status":"mutual-fund adjusted-NAV total return","currency":"USD","inception_or_first_usable":official[ticker]+"; 1991-01-02 study",
            "last_usable":str(s.last_valid_index().date()),"missing_fraction":float(s.isna().mean()),"duplicate_dates":int(s.index.duplicated().sum()),
            "stale_zero_return_fraction":float(r.eq(0).mean()),"holiday_alignment":"common US fund/French trading-date intersection",
            "corporate_action_dividend":"adjclose used; distributions assumed reinvested by provider",
            "proxy_splice_fee_issue":"fund fees embedded; active-fund basis risk" if ticker in ("FEMKX","FSAGX") else "fund fees embedded; no splice",
            "survivorship_lookahead":"surviving fund selected ex post; diagnostic proxy limitation",
            "decision":"INCLUDE with limitation"})
    for asset, reason in [("developed ex-US equity","no validated full-1991 daily total-return series in project"),
                          ("US mid-cap equity","no validated full-1991 daily total-return series in project"),
                          ("US REIT","available common public fund proxies begin after 1991"),
                          ("broad commodities","no validated full-1991 investable total-return series in project"),
                          ("physical gold","only gold-mining equity fund passed coverage; it is not relabeled as gold")]:
        rows.append({"asset":asset,"identifier":"NONE","source":"availability audit","return_status":"not available",
            "currency":"USD","inception_or_first_usable":"","last_usable":"","missing_fraction":None,"duplicate_dates":None,
            "stale_zero_return_fraction":None,"holiday_alignment":"","corporate_action_dividend":"",
            "proxy_splice_fee_issue":reason,"survivorship_lookahead":"","decision":"EXCLUDE"})
    return pd.DataFrame(rows)


def cap_vector(n: int, cap: float) -> np.ndarray:
    return np.full(n, cap)


def schedule(calendar: pd.DatetimeIndex, signals: pd.DatetimeIndex) -> pd.DataFrame:
    return rd.decision_rows(calendar, signals)


def action_frame(sched: pd.DataFrame, names: list[str], weights: list[np.ndarray]) -> pd.DataFrame:
    f=sched.copy(); arr=np.asarray(weights,float)
    for j,n in enumerate(names): f[f"target_{n}"]=arr[:,j]
    return f


def rolling_gmv_actions(assets: pd.DataFrame, signals: pd.DatetimeIndex, caps: np.ndarray) -> pd.DataFrame:
    sched=schedule(assets.index,signals); ws=[]
    for t in sched.signal:
        hist=assets.loc[:t].tail(252)
        ws.append(capped_gmv(LedoitWolf().fit(hist).covariance_,caps))
    return action_frame(sched,list(assets.columns),ws)


def universe_diagnostics(universes: dict, factors: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame,list[dict]]:
    diagnostics=[]; composition=[]; baseline=[]
    for uname,a in universes.items():
        train=a.loc[:TRAIN_END]; corr=train.corr().to_numpy(); cov=train.cov().to_numpy(); eig=np.maximum(np.linalg.eigvalsh(cov),0)
        weekly=train.resample("W-FRI").apply(lambda x:(1+x).prod()-1).dropna()
        rcor=weekly.rolling(52).corr(); rolling_avg=[]
        for d in weekly.index[51:]:
            m=rcor.loc[d].to_numpy(); off=m[np.triu_indices(len(a.columns),1)]
            rolling_avg.append(off.mean() if len(off) else np.nan)
        ew=np.full(a.shape[1],1/a.shape[1]); dr=(ew@np.sqrt(np.diag(cov)))/math.sqrt(max(ew@cov@ew,1e-18))
        eq=factors.market_total_return.reindex(train.index); loss=eq<=eq.quantile(.05)
        defensive=[c for c in a.columns if c in ("VUSTX","LONG_TSY","VBMFX","VWESX","IG_CREDIT","VWEHX")]
        offdiag=corr[np.triu_indices(len(corr),1)]
        diagnostics.append({"universe":uname,"assets":a.shape[1],"start":str(a.index.min().date()),"end":str(a.index.max().date()),
            "unconditional_average_correlation":float(offdiag.mean()) if len(offdiag) else None,"first_pc_share":float(eig[-1]/eig.sum()),
            "effective_independent_assets":float(eig.sum()**2/max(np.square(eig).sum(),1e-18)),"median_rolling_52w_average_correlation":float(np.nanmedian(rolling_avg)) if np.isfinite(rolling_avg).any() else None,
            "equal_weight_diversification_ratio":float(dr),"cross_sectional_weekly_dispersion":float(weekly.std(axis=1).mean()),
            "defensive_mean_on_worst_5pct_equity_days":float(train.loc[loss,defensive].mean(axis=1).mean()) if defensive else None,
            "covariance_condition_number":float(np.linalg.cond(cov)),"balanced_observations":int(len(a))})
        for c in a.columns: composition.append({"universe":uname,"asset":c,"included":True})
        sig=rd.weekly_frame(pd.DataFrame(index=a.index,data={"x":np.arange(len(a))})).index
        sig=sig[(sig>=pd.Timestamp("2013-12-01"))&(sig<HARD_MAX)]
        caps=np.full(a.shape[1],1.0 if uname=="U1" and a.shape[1]==13 else min(1.0,max(.4,1/a.shape[1])))
        if uname in ("U0","U1"): caps[:12]=.2
        gm=rolling_gmv_actions(a,sig,caps); dg,wg=execute(gm,a,factors.risk_free_return.reindex(a.index),.001)
        baseline.append({"system":"BASELINE","universe":uname,"cell":"rolling_LW_capped_GMV","horizon_weeks":0,**metrics(dg,wg)})
        ewf=action_frame(schedule(a.index,sig),list(a.columns),[ew]*len(schedule(a.index,sig)))
        de,we=execute(ewf,a,factors.risk_free_return.reindex(a.index),.001)
        baseline.append({"system":"BASELINE","universe":uname,"cell":"equal_weight","horizon_weeks":0,**metrics(de,we)})
        if any(c in a.columns for c in ("VUSTX","LONG_TSY")):
            w60=np.zeros(a.shape[1]); bond=list(a.columns).index("VUSTX" if "VUSTX" in a.columns else "LONG_TSY")
            equity=list(range(12)) if uname=="U1" else [0]
            w60[equity]=.6/len(equity); w60[bond]=.4
            f60=action_frame(schedule(a.index,sig),list(a.columns),[w60]*len(schedule(a.index,sig)))
            d60,l60=execute(f60,a,factors.risk_free_return.reindex(a.index),.001)
            baseline.append({"system":"BASELINE","universe":uname,"cell":"weekly_rebalanced_60_40","horizon_weeks":0,**metrics(d60,l60)})
    return pd.DataFrame(diagnostics),pd.DataFrame(composition),baseline


def feature_setup(old: dict):
    dx,dt,oldfam=rd.build_features(old)
    fam={
      "F_R":["market_mean5","market_mean21","market_mom63","market_mom126","spread_mean21"],
      "F_V":["market_log_rv5","market_log_rv21","market_log_rv63","market_down21","market_down_semivar21","vol_of_vol21","avg_corr63","pc1_share63","equity_bond_corr63"],
    }
    fam["F_RV"]=list(dict.fromkeys(fam["F_R"]+fam["F_V"]))
    fam["F_RVM"]=fam["F_RV"]+["vix","credit","term"]
    needed=sorted(set(sum(fam.values(),[])))
    valid=dx[needed].notna().all(axis=1)
    dx,dt=dx.loc[valid],dt.loc[valid]
    wx=rd.weekly_frame(dx); wt=rd.weekly_targets(dt,wx.index)
    return dx,dt,wx,wt,fam


def fit_feature_ablation(wx,wt,families,cfg):
    fold_rows=[]; restart_rows=[]; final={}
    for family,cols in families.items():
        for fold in cfg["training"]["folds"]:
            end=pd.Timestamp(fold["assess_end"]); use=wx.index<=end
            rows,restarts=rd.detector_fold("StudentTHMM",2,family,wx.loc[use,cols],wt.loc[use],fold,cfg["training"]["restarts"])
            row=[r for r in rows if r["horizon_weeks"]==1][0]; fold_rows.append(row)
            for r in restarts: r["family"]=family; restart_rows.append(r)
        fit=rd.train_final_detector("StudentTHMM",2,wx[cols],wt,cfg["training"]["restarts"])
        fit["family"]=family; fit["columns"]=cols; final[family]=fit
    fr=pd.DataFrame(fold_rows)
    av=fr.groupby("family").agg(fold_mean_risk_event_brier=("risk_event_brier","mean"),fold_mean_qlike=("risk_qlike","mean"),fold_sd_brier=("risk_event_brier","std")).reset_index()
    av["selected_fixed_ablation_winner"]=False
    best=str(av.loc[av.fold_mean_risk_event_brier.idxmin(),"family"]); av.loc[av.family==best,"selected_fixed_ablation_winner"]=True
    return av,pd.DataFrame(restart_rows),final,best


def prob_metrics(y,p):
    y=np.asarray(y,int); p=np.clip(np.asarray(p,float),1e-6,1-1e-6)
    return {"brier":float(brier_score_loss(y,p)),"log_loss":float(log_loss(y,p,labels=[0,1])),
            "roc_auc":float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
            "pr_auc":float(average_precision_score(y,p)) if len(np.unique(y))==2 else None}


def forecast_tables(wx,wt,fit,system,feature_family):
    p=fit["p"]; a=fit["a"]; rows=[]; calibration=[]; outcomes=[]
    for h in (1,4,8):
        future=wt.shift(-h); tr=(wx.index<=TRAIN_END-pd.Timedelta(days=7*h))&future.variance.notna(); va=(wx.index>=VALID_START)&future.variance.notna()
        threshold=float(future.loc[tr,"variance"].quantile(.8)); y=(future.loc[va,"variance"]>threshold).astype(int).to_numpy()
        state_event=np.array([np.average((future.loc[tr,"variance"]>threshold),weights=p[tr,j]) for j in range(2)])
        pred={"CURRENT":p[va]@state_event,"FORECAST":(p@np.linalg.matrix_power(a,h))[va]@state_event,
              "PERSISTENCE":p[va]@state_event,"BASE_RATE":np.full(va.sum(),float(y.mean()) if False else float((future.loc[tr,"variance"]>threshold).mean()))}
        x=wx[fit["columns"]]; xtr,xall,_=rd.fit_transform(x.loc[tr],x)
        dm=LogisticRegression(C=.1,max_iter=3000).fit(xtr,(future.loc[tr,"variance"]>threshold).astype(int))
        pred["DIRECT"]=dm.predict_proba(xall[va])[:,1]
        base=prob_metrics(y,pred["BASE_RATE"])["brier"]
        for method,pr in pred.items():
            m=prob_metrics(y,pr); rows.append({"system":system,"feature_family":feature_family,"horizon_weeks":h,"method":method,"n":int(len(y)),**m,
                "brier_skill_vs_base_rate":float(1-m["brier"]/base) if base>0 else None})
            bins=pd.qcut(pd.Series(pr),q=min(5,len(np.unique(np.round(pr,8)))),duplicates="drop")
            tmp=pd.DataFrame({"p":pr,"y":y,"bin":bins})
            for bi,g in tmp.groupby("bin",observed=True): calibration.append({"system":system,"horizon_weeks":h,"method":method,"bin":str(bi),"n":len(g),"mean_probability":g.p.mean(),"event_rate":g.y.mean()})
        lab=p.argmax(axis=1); valid_idx=np.flatnonzero(va)
        for state in (0,1):
            mask=lab[va]==state; yy=future.loc[va]
            outcomes.append({"system":system,"feature_family":feature_family,"horizon_weeks":h,"state":state,"n":int(mask.sum()),
                "future_market_excess_mean":float(yy.loc[mask,"market"].mean()),"future_bond_excess_mean":float(yy.loc[mask,"bond"].mean()),
                "future_spread_mean":float(yy.loc[mask,"spread"].mean()),"future_variance_mean":float(yy.loc[mask,"variance"].mean()),
                "future_tail_rate":float(yy.loc[mask,"tail"].mean())})
    return pd.DataFrame(rows),pd.DataFrame(calibration),pd.DataFrame(outcomes)


def state_table(wx,wt,final,restarts):
    rows=[]
    for family,fit in final.items():
        lab=fit["p"].argmax(axis=1)
        for period,mask in (("training",wx.index<=TRAIN_END),("validation",wx.index>=VALID_START)):
            q=rd.state_quality(family,fit["p"][mask],wx.index[mask],period)
            r=pd.DataFrame(fit["restart"]); ok=r.objective.dropna()
            q.update({"feature_family":family,"selected_seed":fit["seed"],"restart_objective_range":float(ok.max()-ok.min()) if len(ok) else None,
                      "state0_variance":float(np.average(wt.loc[mask,"variance"],weights=fit["p"][mask,0])),
                      "state1_variance":float(np.average(wt.loc[mask,"variance"],weights=fit["p"][mask,1]))})
            rows.append(q)
    return pd.DataFrame(rows)


def state_outcome_contrasts(wx,wt,fit,system):
    rows=[]; lab=fit["p"].argmax(axis=1)
    for h in (1,4,8):
        fut=wt.shift(-h); va=(wx.index>=VALID_START)&fut.variance.notna(); y=fut.loc[va]; states=lab[va]
        idx=stationary_indices(len(y),5000,8,20261000+h+(1 if system=="S1" else 20))
        for col in ("market","bond","spread","variance","tail"):
            arr=y[col].to_numpy(float); high=states==1; low=states==0
            point=float(arr[high].mean()-arr[low].mean())
            vals=[]
            for q in idx:
                hh=high[q]; ll=low[q]
                vals.append(arr[q][hh].mean()-arr[q][ll].mean() if hh.any() and ll.any() else np.nan)
            vals=np.asarray(vals); vals=vals[np.isfinite(vals)]
            rows.append({"row_type":"high_minus_low_block_bootstrap","system":system,"feature_family":fit["family"],"horizon_weeks":h,
                         "outcome":col,"estimate":point,"ci_low":float(np.quantile(vals,.025)),"ci_high":float(np.quantile(vals,.975)),
                         "bootstrap_draws":5000,"mean_block_weeks":8})
    return pd.DataFrame(rows)


def fit_jump_tail(dx,dt,wx,wt,columns,cfg):
    """Select a persistent two-state JM on training folds using future tail Brier."""
    records=[]
    for penalty in cfg["training"]["jump_penalties"]:
        for fi,fold in enumerate(cfg["training"]["folds"],1):
            fit_end,start,end=map(pd.Timestamp,(fold["fit_end"],fold["assess_start"],fold["assess_end"]))
            use=dx.index<=end; tr=dx.index<=fit_end
            xtr,xall,_=rd.fit_transform(dx.loc[tr,columns],dx.loc[use,columns])
            try:
                m=rd.JumpModel(n_components=2,jump_penalty=penalty,cont=False,random_state=11,max_iter=100,n_init=3).fit(
                    pd.DataFrame(xtr,index=dx.index[tr],columns=columns),ret_ser=dt.loc[tr,"market_excess"],sort_by="ret")
                pp=np.asarray(m.predict_proba_online(pd.DataFrame(xall,index=dx.index[use],columns=columns)),float)
                pdf=pd.DataFrame(pp,index=dx.index[use]).reindex(wx.index[wx.index<=end],method="ffill")
                lab=pdf.to_numpy().argmax(axis=1); widx=pdf.index; trw=widx<=fit_end
                nxt=wt.reindex(widx).shift(-1); threshold=float(nxt.loc[trw,"market"].quantile(.1))
                event=(nxt.market<threshold)
                state_rate=np.array([np.average(event.loc[trw].fillna(False),weights=pdf.loc[trw,j]) for j in range(2)])
                # Sort into low/high tail risk and estimate the empirical Markov propagation.
                order=np.argsort(state_rate); pdf=pdf.iloc[:,order]; state_rate=state_rate[order]; lab=pdf.to_numpy().argmax(axis=1)
                trans=np.ones((2,2))
                for i in range(1,trw.sum()): trans[lab[i-1],lab[i]]+=1
                trans/=trans.sum(axis=1,keepdims=True)
                va=(widx>=start)&(widx<=end)&nxt.market.notna(); pred=(pdf.to_numpy()@trans)[va]@state_rate
                y=event.loc[va].astype(int).to_numpy(); score=prob_metrics(y,pred)
                records.append({"penalty":penalty,"fold":fi,"status":"ok","tail_brier":score["brier"],"tail_auc":score["roc_auc"],
                    "changes_per_year":float(np.sum(np.diff(lab[trw])!=0)/max(trw.sum()/52,1e-8)),"minimum_occupancy":float(np.bincount(lab[trw],minlength=2).min()/trw.sum())})
            except Exception as exc:
                records.append({"penalty":penalty,"fold":fi,"status":f"failed:{type(exc).__name__}:{exc}","tail_brier":None,"tail_auc":None,"changes_per_year":None,"minimum_occupancy":None})
    rdf=pd.DataFrame(records); ok=rdf[rdf.status=="ok"]
    chosen=float(ok.groupby("penalty").tail_brier.mean().idxmin())
    tr=dx.index<=TRAIN_END; xtr,xall,transform=rd.fit_transform(dx.loc[tr,columns],dx[columns])
    candidates=[]
    for seed in cfg["training"]["restarts"]:
        try:
            m=rd.JumpModel(n_components=2,jump_penalty=chosen,cont=False,random_state=seed,max_iter=100,n_init=3).fit(
                pd.DataFrame(xtr,index=dx.index[tr],columns=columns),ret_ser=dt.loc[tr,"market_excess"],sort_by="ret")
            candidates.append((float(m.val_),seed,m))
        except Exception: pass
    if not candidates: raise RuntimeError("all final JM restarts failed")
    _,seed,m=min(candidates,key=lambda z:z[0])
    pp=np.asarray(m.predict_proba_online(pd.DataFrame(xall,index=dx.index,columns=columns)),float)
    pdf=pd.DataFrame(pp,index=dx.index).reindex(wx.index,method="ffill")
    nxt=wt.shift(-1); trw=wx.index<=TRAIN_END-pd.Timedelta(days=7)
    threshold=float(nxt.loc[trw,"market"].quantile(.1)); event=nxt.market<threshold
    rates=np.array([np.average(event.loc[trw].fillna(False),weights=pdf.loc[trw,j]) for j in range(2)])
    order=np.argsort(rates); pdf=pdf.iloc[:,order]; rates=rates[order]; lab=pdf.to_numpy().argmax(axis=1)
    trans=np.ones((2,2))
    for i in range(1,trw.sum()): trans[lab[i-1],lab[i]]+=1
    trans/=trans.sum(axis=1,keepdims=True)
    fit={"p":pdf.to_numpy(),"a":trans,"family":"F_RV","columns":columns,"seed":seed,"penalty":chosen,"state_tail_rates":rates,
         "restart_objectives":[{"seed":s,"objective":v} for v,s,_ in candidates],"transform":transform}
    return rdf,fit


def jump_forecast_tables(wx,wt,fit):
    rows=[]; cal=[]; out=[]; p=fit["p"]; a=fit["a"]
    for h in (1,4,8):
        fut=wt.shift(-h); tr=(wx.index<=TRAIN_END-pd.Timedelta(days=7*h))&fut.market.notna(); va=(wx.index>=VALID_START)&fut.market.notna()
        threshold=float(fut.loc[tr,"market"].quantile(.1)); y=(fut.loc[va,"market"]<threshold).astype(int).to_numpy()
        rate=np.array([np.average((fut.loc[tr,"market"]<threshold),weights=p[tr,j]) for j in range(2)])
        base=float(y.mean()) if False else float((fut.loc[tr,"market"]<threshold).mean())
        preds={"CURRENT":p[va]@rate,"FORECAST":(p@np.linalg.matrix_power(a,h))[va]@rate,
               "PERSISTENCE":p[va]@rate,"BASE_RATE":np.full(va.sum(),base)}
        x=wx[fit["columns"]]; xtr,xall,_=rd.fit_transform(x.loc[tr],x)
        dm=LogisticRegression(C=.1,max_iter=3000).fit(xtr,(fut.loc[tr,"market"]<threshold).astype(int))
        preds["DIRECT"]=dm.predict_proba(xall[va])[:,1]
        bb=prob_metrics(y,preds["BASE_RATE"])["brier"]
        for method,pr in preds.items():
            m=prob_metrics(y,pr); rows.append({"system":"S2","feature_family":"F_RV","horizon_weeks":h,"method":method,"n":len(y),**m,
                "brier_skill_vs_base_rate":1-m["brier"]/bb})
            bins=pd.qcut(pd.Series(pr),q=min(5,len(np.unique(np.round(pr,8)))),duplicates="drop")
            for bi,g in pd.DataFrame({"p":pr,"y":y,"bin":bins}).groupby("bin",observed=True):
                cal.append({"system":"S2","horizon_weeks":h,"method":method,"bin":str(bi),"n":len(g),"mean_probability":g.p.mean(),"event_rate":g.y.mean()})
        lab=p.argmax(axis=1); yy=fut.loc[va]
        for state in (0,1):
            mask=lab[va]==state; out.append({"system":"S2","feature_family":"F_RV","horizon_weeks":h,"state":state,"n":int(mask.sum()),
                "future_market_excess_mean":float(yy.loc[mask,"market"].mean()),"future_bond_excess_mean":float(yy.loc[mask,"bond"].mean()),
                "future_spread_mean":float(yy.loc[mask,"spread"].mean()),"future_variance_mean":float(yy.loc[mask,"variance"].mean()),"future_tail_rate":float(yy.loc[mask,"tail"].mean())})
    return pd.DataFrame(rows),pd.DataFrame(cal),pd.DataFrame(out)


def build_B(old,wx):
    f1=build_common_market_features(old["industry"],old["factors"].market_total_return)["F1"]
    b=rd.weekly_frame(f1).reindex(wx.index)
    if list(b.columns)!=[f"{c}_vol21" for c in INDUSTRIES]+["market_vol21","market_vol63","avg_corr_63","pc1_share_63","market_drawdown"]:
        raise AssertionError("R0 B reconstruction drift")
    return b


def blocked_permutation_delta(model,x,z,y,base_brier,seed=73):
    rng=np.random.default_rng(seed); vals=[]; n=len(y); block=8
    for _ in range(100):
        starts=np.arange(0,n,block); rng.shuffle(starts); order=np.concatenate([np.arange(s,min(s+block,n)) for s in starts])[:n]
        xx=x.copy(); xx[:,-1]=z[order]; vals.append(brier_score_loss(y,model.predict_proba(xx)[:,1])-base_brier)
    return float(np.mean(vals))


def information_probes(B,wx,wt,candidates):
    rows=[]
    for system,fit,target_kind in candidates:
        for h in (1,4,8):
            fut=wt.shift(-h); tr=(wx.index<=TRAIN_END-pd.Timedelta(days=7*h))&fut.variance.notna()&B.notna().all(axis=1); va=(wx.index>=VALID_START)&fut.variance.notna()&B.notna().all(axis=1)
            if target_kind=="risk": threshold=float(fut.loc[tr,"variance"].quantile(.8)); ytr=(fut.loc[tr,"variance"]>threshold).astype(int); yva=(fut.loc[va,"variance"]>threshold).astype(int)
            else: threshold=float(fut.loc[tr,"market"].quantile(.1)); ytr=(fut.loc[tr,"market"]<threshold).astype(int); yva=(fut.loc[va,"market"]<threshold).astype(int)
            z=pd.Series((fit["p"]@np.linalg.matrix_power(fit["a"],h))[:,-1],index=wx.index,name="z")
            X=wx[fit["columns"]]
            sets={"M_B":B,"M_Bz":B.join(z),"M_BX":B.join(X,rsuffix="_X"),"M_BXz":B.join(X,rsuffix="_X").join(z)}
            scores={}
            fitted={}
            test_arrays={}
            for probe in ("linear","nonlinear"):
                for name,frame in sets.items():
                    xtr,xall,_=rd.fit_transform(frame.loc[tr],frame)
                    model=(LogisticRegression(C=.1,max_iter=3000) if probe=="linear" else GradientBoostingClassifier(n_estimators=100,max_depth=2,learning_rate=.03,random_state=19))
                    model.fit(xtr,ytr); pr=model.predict_proba(xall[va])[:,1]; m=prob_metrics(yva,pr)
                    scores[(probe,name)]=m; fitted[(probe,name)]=model; test_arrays[(probe,name)]=xall[va]
                    rows.append({"system":system,"horizon_weeks":h,"probe_model":probe,"model":name,"target":target_kind,"n":int(va.sum()),**m})
                for probe in (probe,):
                    base=scores[(probe,"M_B")]["brier"]; bx=scores[(probe,"M_BX")]["brier"]
                    for name,ref in (("M_Bz_minus_M_B","M_Bz"),("M_BX_minus_M_B","M_BX"),("M_BXz_minus_M_BX","M_BXz")):
                        refbase=base if name!="M_BXz_minus_M_BX" else bx
                        rows.append({"system":system,"horizon_weeks":h,"probe_model":probe,"model":name,"target":target_kind,"n":int(va.sum()),
                            "brier":scores[(probe,ref)]["brier"]-refbase,"log_loss":None,"roc_auc":None,"pr_auc":None})
            # Reconstructability of z from B; continuous out-of-sample R2.
            xbtr,xball,_=rd.fit_transform(B.loc[tr],B); zr=z.loc[tr]
            rm=Ridge(alpha=10).fit(xbtr,zr); pred=rm.predict(xball[va])
            rows.append({"system":system,"horizon_weeks":h,"probe_model":"linear","model":"z_reconstructability_from_B","target":"z","n":int(va.sum()),
                "brier":None,"log_loss":None,"roc_auc":None,"pr_auc":None,"r2":float(r2_score(z.loc[va],pred))})
            # Conditional block permutation on z in B+X+z.
            arr=test_arrays[("linear","M_BXz")]; mdl=fitted[("linear","M_BXz")]; base=scores[("linear","M_BXz")]["brier"]
            rows.append({"system":system,"horizon_weeks":h,"probe_model":"linear","model":"conditional_block_permutation_z","target":target_kind,"n":int(va.sum()),
                "brier":blocked_permutation_delta(mdl,arr,arr[:,-1],yva.to_numpy(),base),"log_loss":None,"roc_auc":None,"pr_auc":None})
    return pd.DataFrame(rows)


def risk_actions(universe,wx,wt,fit,system):
    signals=wx.index[(wx.index>=pd.Timestamp("2013-12-01"))&(wx.index<HARD_MAX)]; sched=schedule(universe.index,signals); sig=pd.DatetimeIndex(sched.signal)
    train=wx.index<=TRAIN_END; weekly=universe.resample("W-FRI").apply(lambda x:(1+x).prod()-1).reindex(wx.index).dropna()
    common=weekly.index.intersection(wx.index[train]); pooled=LedoitWolf().fit(weekly.loc[common]).covariance_
    state_cov=[]
    for j in range(2):
        arr=weekly.loc[common].to_numpy(); w=pd.Series(fit["p"][:,j],index=wx.index).loc[common].to_numpy(); w/=w.sum(); mu=w@arr
        c=((arr-mu)*w[:,None]).T@(arr-mu); state_cov.append(.75*c+.25*pooled)
    state_cov=np.asarray(state_cov); caps=np.r_[np.full(12,.2),1.0] if universe.shape[1]==13 else np.full(universe.shape[1],.4)
    future=wt.shift(-1); tr=(wx.index<=TRAIN_END-pd.Timedelta(days=7))&future.variance.notna(); threshold=float(future.loc[tr,"variance"].quantile(.8))
    x=wx[fit["columns"]]; xtr,xall,_=rd.fit_transform(x.loc[tr],x); dm=LogisticRegression(C=.1,max_iter=3000).fit(xtr,(future.loc[tr,"variance"]>threshold).astype(int)); direct=pd.Series(dm.predict_proba(xall)[:,1],index=wx.index)
    state_event=np.array([np.average((future.loc[tr,"variance"]>threshold),weights=fit["p"][tr,j]) for j in range(2)])
    base=float((future.loc[tr,"variance"]>threshold).mean()); frames={}
    methods={"C0_pair":None,"C1_UNCONDITIONAL":np.full(len(sig),base),"C1_CURRENT":pd.Series(fit["p"]@state_event,index=wx.index).loc[sig].to_numpy(),
             "C1_FORECAST_1":pd.Series((fit["p"]@fit["a"])@state_event,index=wx.index).loc[sig].to_numpy(),"C_DIRECT":direct.loc[sig].to_numpy(),
             "C_ORACLE":(future.loc[sig,"variance"]>threshold).astype(float).to_numpy()}
    for name,prob in methods.items():
        ws=[]
        for i,t in enumerate(sig):
            # Match the weekly scale of the state-conditioned covariance exactly.
            roll=LedoitWolf().fit(weekly.loc[:t].tail(52)).covariance_
            cov=roll if prob is None else .75*roll+.25*((1-prob[i])*state_cov[0]+prob[i]*state_cov[1])
            ws.append(capped_gmv(cov,caps))
        frames[name]=action_frame(sched,list(universe.columns),rd.apply_band(ws,.02))
    return frames


def tail_actions(universe,wx,wt,fit):
    signals=wx.index[(wx.index>=pd.Timestamp("2013-12-01"))&(wx.index<HARD_MAX)]; sched=schedule(universe.index,signals); sig=pd.DatetimeIndex(sched.signal)
    future=wt.shift(-1); tr=(wx.index<=TRAIN_END-pd.Timedelta(days=7))&future.market.notna(); threshold=float(future.loc[tr,"market"].quantile(.1)); base=float((future.loc[tr,"market"]<threshold).mean())
    rates=np.array([np.average((future.loc[tr,"market"]<threshold),weights=fit["p"][tr,j]) for j in range(2)])
    x=wx[fit["columns"]]; xtr,xall,_=rd.fit_transform(x.loc[tr],x); dm=LogisticRegression(C=.1,max_iter=3000).fit(xtr,(future.loc[tr,"market"]<threshold).astype(int)); direct=pd.Series(dm.predict_proba(xall)[:,1],index=wx.index)
    probs={"C0_pair":direct.loc[sig].to_numpy(),"C1_UNCONDITIONAL":np.full(len(sig),base),"C1_CURRENT":pd.Series(fit["p"]@rates,index=wx.index).loc[sig].to_numpy(),
           "C1_FORECAST_1":pd.Series((fit["p"]@fit["a"])@rates,index=wx.index).loc[sig].to_numpy(),"C_DIRECT":direct.loc[sig].to_numpy(),
           "C_ORACLE":(future.loc[sig,"market"]<threshold).astype(float).to_numpy()}
    frames={}; n=universe.shape[1]; bond=list(universe.columns).index("VUSTX"); eq=[i for i in range(n) if i!=bond]
    for name,pr in probs.items():
        ws=[]
        for q in pr:
            equity=.60*(1-.75*np.clip(q,0,1)); w=np.zeros(n); w[eq]=equity/len(eq); w[bond]=1-equity; ws.append(w)
        frames[name]=action_frame(sched,list(universe.columns),rd.apply_band(ws,.03))
    return frames


def evaluate_frames(systems,universes,factors,baseline_rows):
    perf=list(baseline_rows); paths={}; cost=[]
    for system,cells in systems.items():
        universe=universes["U1"]; paths[system]={}
        for cell,frame in cells.items():
            d,w=execute(frame,universe,factors.risk_free_return.reindex(universe.index),.001); paths[system][cell]=(d,w)
            perf.append({"system":system,"universe":"U1","cell":cell,"horizon_weeks":1,**metrics(d,w),"nontradable_oracle":cell=="C_ORACLE"})
            if cell!="C_ORACLE":
                for bps in (0,5,10,25,50):
                    dd,ww=execute(frame,universe,factors.risk_free_return.reindex(universe.index),bps/10000)
                    cost.append({"system":system,"cell":cell,"cost_bps":bps,**metrics(dd,ww)})
    contrasts=[]
    for system,p in paths.items():
        for cell in p:
            if cell in ("C0_pair","C_ORACLE"): continue
            a,b=p[cell][0],p["C0_pair"][0]; boot=rd.bootstrap_sharpe_difference(a,b,5000,21,20260905+len(contrasts))
            ma,mb=metrics(*p[cell]),metrics(*p["C0_pair"])
            contrasts.append({"system":system,"cell":cell,"reference":"C0_pair","delta_sharpe":ma["rf_excess_sharpe"]-mb["rf_excess_sharpe"],
                "delta_volatility":ma["annualized_volatility"]-mb["annualized_volatility"],"delta_maximum_drawdown":ma["maximum_drawdown"]-mb["maximum_drawdown"],
                "delta_cvar":ma["cvar_5pct_daily"]-mb["cvar_5pct_daily"],"delta_turnover":ma["annualized_turnover"]-mb["annualized_turnover"],**boot})
    return pd.DataFrame(perf),pd.DataFrame(contrasts),pd.DataFrame(cost),paths


def literature_matrix():
    return pd.DataFrame([
      {"candidate":"S1","economic_mechanism":"risk and correlations rise together, reducing diversification","observable_regime_quantity":"future variance, covariance concentration, average correlation","portfolio_relevance":"state-mixed covariance may lower volatility/drawdown","supporting_paper":"Ang and Bekaert (2002); Guidolin and Timmermann (2007)","implementation_difference":"weekly causal Student-t HMM; long-only capped GMV; 10 bp costs","principal_failure_risk":"covariance estimation noise and no directional benefit"},
      {"candidate":"S2","economic_mechanism":"persistent downside clusters can justify gradual defensive rotation","observable_regime_quantity":"future tail-loss probability, semivariance, drawdown continuation","portfolio_relevance":"shift from industries to Treasury as tail probability rises","supporting_paper":"Shu, Yu, and Mulvey (2024); Nystrup et al. (2015)","implementation_difference":"two-state discrete JM with empirical probability calibration and weekly smooth mapping","principal_failure_risk":"crash/rebound mixing, forecast delay, opportunity cost"},
      {"candidate":"S3","economic_mechanism":"switching asymmetric conditional variance and fat tails","observable_regime_quantity":"conditional variance and expected shortfall","portfolio_relevance":"volatility/CVaR targeting","supporting_paper":"Hamilton and Susmel (1994)","implementation_difference":"would require validated Student-t MS-GJR-GARCH; no substitute used","principal_failure_risk":"unavailable credible implementation and weak identification"},
      {"candidate":"S4","economic_mechanism":"assets occupy different opportunity states at the same time","observable_regime_quantity":"asset-specific future excess and relative returns","portfolio_relevance":"small capped active tilts around a stable prior","supporting_paper":"Shu, Yu, and Mulvey, Dynamic Asset Allocation with Asset-Specific Regime Forecasts","implementation_difference":"U2/U3 require mutual-fund proxies and an exact R0 raw-information control","principal_failure_risk":"proxy/data bias, multiplicity, unstable mean estimates"},
      {"candidate":"S1/S2 reaction","economic_mechanism":"current persistent state remains informative without explicit next-state prediction","observable_regime_quantity":"subsequent risk conditional on current filtered/JM state","portfolio_relevance":"low-latency response","supporting_paper":"Nystrup et al. (2015, 2018)","implementation_difference":"CURRENT is kept separate from every direct forward forecast","principal_failure_risk":"late reaction and turnover"}
    ])


def prior_defect_audit():
    return pd.DataFrame([
      {"risk_id":1,"finding":"RULED_OUT in final-discovery Pair A; current latent probability and trailing/direct current-risk estimate are separated; new CURRENT contains no forward target forecast","affected_prior_outputs":"none requiring correction","new_regression_test":"test_current_differs_from_forecast_and_has_no_shift"},
      {"risk_id":2,"finding":"CONFIRMED in stage1_final_discovery Pair B: trailing daily covariance was mixed with weekly state covariance","affected_prior_outputs":"Pair B C1_FULL and C1_ABLATED covariance paths/contrasts; Pair B C0 ranking unaffected by covariance scale","new_regression_test":"test_s1_covariances_share_weekly_scale"},
      {"risk_id":3,"finding":"RULED_OUT for selected constant-transition systems; a single h-step propagation is applied to a future target once","affected_prior_outputs":"none","new_regression_test":"test_one_transition_propagation"},
      {"risk_id":4,"finding":"CONFIRMED for prior TVTP discovery helper: date-specific matrices were averaged before horizon propagation","affected_prior_outputs":"stage1_final_discovery TVTP diagnostic rows only; TVTP was rejected","new_regression_test":"test_tvtp_excluded_not_averaged"},
      {"risk_id":5,"finding":"CONFIRMED risk in prior TVTP helper because full-span transition covariates contributed to the averaged matrix; new round excludes TVTP","affected_prior_outputs":"stage1_final_discovery TVTP diagnostic rows only","new_regression_test":"test_no_validation_transition_average"},
      {"risk_id":6,"finding":"RULED OUT: prior report distinguished macro emissions/direct screen from macro transition tests","affected_prior_outputs":"none","new_regression_test":"test_macro_claim_labels"},
      {"risk_id":7,"finding":"CONFIRMED: prior spread-direction direct baseline converted Ridge output with an arbitrary clipped linear formula","affected_prior_outputs":"stage1_final_discovery spread_direction_brier direct-baseline comparisons","new_regression_test":"test_probabilities_come_from_classifier"},
      {"risk_id":8,"finding":"RULED OUT: prior Pair C forecast equity-minus-VUSTX and traded equity versus VUSTX","affected_prior_outputs":"none","new_regression_test":"test_spread_target_matches_assets"},
      {"risk_id":9,"finding":"RULED OUT: final selection explicitly retained H1; longer horizons were diagnostic","affected_prior_outputs":"none","new_regression_test":"test_horizon_selection_predeclared"},
      {"risk_id":10,"finding":"CONFIRMED presentation ambiguity: family-level KEEP coexisted with FREEZE_NO_REGIME, although prose clarified KEEP meant raw descriptive inputs","affected_prior_outputs":"stage1_final_discovery decision_table.csv labels","new_regression_test":"test_gate_labels_are_stage_specific"},
      {"risk_id":11,"finding":"CONFIRMED across old reports and reconciled here: buy-and-hold and weekly-rebalanced 60/40 were both called 60/40","affected_prior_outputs":"older benchmark comparisons; stage1_final_discovery already separated names","new_regression_test":"test_6040_names_and_rebalance_rule"},
      {"risk_id":12,"finding":"CONFIRMED in manuscript/earlier forecast evaluation: future filtered hard state was treated as the Brier target","affected_prior_outputs":"paper Table II and state-label forecast claims; not the realized portfolio paths","new_regression_test":"test_forecast_target_is_observable_outcome"}
    ])


def main():
    started=time.perf_counter(); OUT.mkdir(parents=True,exist_ok=True)
    cfg=yaml.safe_load(CFG_PATH.read_text(encoding="utf-8")); registry=OUT/"experiment_registry.json"
    if not registry.exists(): raise RuntimeError("experiment registry must pre-exist")
    registry_hash=sha256(registry)
    old,nav,acquired,factors,universes=load_data(cfg)
    data_audit(nav,acquired,old).to_csv(OUT/"data_source_audit.csv",index=False)
    udiag,ucomp,baselines=universe_diagnostics(universes,factors)
    udiag.to_csv(OUT/"universe_diagnostics.csv",index=False); ucomp.to_csv(OUT/"universe_composition.csv",index=False)
    literature_matrix().to_csv(OUT/"literature_design_matrix.csv",index=False)
    defect=prior_defect_audit(); defect.to_csv(OUT/"prior_implementation_risk_audit.csv",index=False)

    dx,dt,wx,wt,families=feature_setup(old)
    feature_results,restarts,final,best=fit_feature_ablation(wx,wt,families,cfg)
    feature_results.to_csv(OUT/"feature_family_results.csv",index=False)
    state=state_table(wx,wt,final,restarts)
    # S1 observable-outcome evaluation for the training-selected feature family.
    f1,c1,o1=forecast_tables(wx,wt,final[best],"S1",best)
    # S2 persistent jump-model selection and observable tail evaluation.
    jgrid,jfit=fit_jump_tail(dx,dt,wx,wt,families["F_RV"],cfg); jgrid.to_csv(OUT/"jump_model_selection.csv",index=False)
    f2,c2,o2=jump_forecast_tables(wx,wt,jfit)
    jm_lab=jfit["p"].argmax(axis=1)
    for period,mask in (("training",wx.index<=TRAIN_END),("validation",wx.index>=VALID_START)):
        q=rd.state_quality("S2_JM",jfit["p"][mask],wx.index[mask],period)
        q.update({"feature_family":"F_RV","selected_seed":jfit["seed"],"selected_penalty":jfit["penalty"],
                  "restart_objective_range":float(max(x["objective"] for x in jfit["restart_objectives"])-min(x["objective"] for x in jfit["restart_objectives"])),
                  "state0_variance":float(np.average(wt.loc[mask,"variance"],weights=jfit["p"][mask,0])),
                  "state1_variance":float(np.average(wt.loc[mask,"variance"],weights=jfit["p"][mask,1]))})
        state=pd.concat([state,pd.DataFrame([q])],ignore_index=True)
    state.to_csv(OUT/"state_diagnostics.csv",index=False)
    levels=pd.concat([o1.assign(row_type="state_level"),o2.assign(row_type="state_level")],ignore_index=True)
    state_contrasts=pd.concat([state_outcome_contrasts(wx,wt,final[best],"S1"),state_outcome_contrasts(wx,wt,jfit,"S2")],ignore_index=True)
    pd.concat([levels,state_contrasts],ignore_index=True,sort=False).to_csv(OUT/"state_conditional_outcomes.csv",index=False)
    forecast=pd.concat([f1,f2],ignore_index=True); forecast.to_csv(OUT/"forecast_performance.csv",index=False)
    pd.concat([c1,c2],ignore_index=True).to_csv(OUT/"forecast_calibration.csv",index=False)

    B=build_B(old,wx)
    info=information_probes(B,wx,wt,[("S1",final[best],"risk"),("S2",jfit,"tail")])
    info.to_csv(OUT/"r0_incremental_information.csv",index=False)

    systems={"S1":risk_actions(universes["U1"],wx,wt,final[best],"S1"),"S2":tail_actions(universes["U1"],wx,wt,jfit)}
    perf,contrasts,costs,paths=evaluate_frames(systems,universes,factors,baselines)
    perf.to_csv(OUT/"conventional_probe_performance.csv",index=False); contrasts.to_csv(OUT/"paired_contrasts.csv",index=False); costs.to_csv(OUT/"turnover_cost_analysis.csv",index=False)
    oracle=[]
    for system in ("S1","S2"):
        p=perf[(perf.system==system)&(perf.cell=="C_ORACLE")].iloc[0]; b=perf[(perf.system==system)&(perf.cell=="C0_pair")].iloc[0]
        oracle.append({"system":system,"watermark":"NON_TRADABLE_PERFECT_INFORMATION","universe":"U1","horizon_weeks":1,
                       "delta_sharpe":p.rf_excess_sharpe-b.rf_excess_sharpe,"delta_volatility":p.annualized_volatility-b.annualized_volatility,
                       "delta_maximum_drawdown":p.maximum_drawdown-b.maximum_drawdown,"delta_cvar":p.cvar_5pct_daily-b.cvar_5pct_daily,
                       "delta_turnover":p.annualized_turnover-b.annualized_turnover})
    oracle_df=pd.DataFrame(oracle); oracle_df.to_csv(OUT/"oracle_headroom.csv",index=False)

    # Ordered gates for the viable h1 U1 candidates plus transparent exclusions.
    gate=[]
    for system,fitx,target in (("S1",final[best],"risk"),("S2",jfit,"tail")):
        st=state[(state.model==(best if system=="S1" else "S2_JM"))&(state.period=="training")].iloc[0]
        g1=bool(st.minimum_occupancy>=.05 and st.changes_per_year<=12)
        oo=(o1 if system=="S1" else o2); z=oo[(oo.horizon_weeks==1)&(oo.state==0)].iloc[0]; q=oo[(oo.horizon_weeks==1)&(oo.state==1)].iloc[0]
        sep=(q.future_variance_mean/max(z.future_variance_mean,1e-12)>=1.5) if system=="S1" else (q.future_tail_rate-z.future_tail_rate>=.05)
        ff=forecast[(forecast.system==system)&(forecast.horizon_weeks==1)].set_index("method")
        g3=bool(ff.loc["FORECAST","brier"]<ff.loc["BASE_RATE","brier"] and ff.loc["FORECAST","brier"]<ff.loc["PERSISTENCE","brier"]+1e-12)
        ii=info[(info.system==system)&(info.horizon_weeks==1)&(info.probe_model=="linear")].set_index("model")
        g4=bool(ii.loc["M_Bz_minus_M_B","brier"]<0)
        oo2=oracle_df.set_index("system").loc[system]
        g5=bool((oo2.delta_volatility<=-0.005 or oo2.delta_maximum_drawdown>=.01 or oo2.delta_cvar>=.0002))
        cc=contrasts[(contrasts.system==system)&(contrasts.cell=="C1_FORECAST_1")].iloc[0]
        if system=="S1": g6=bool(cc.delta_volatility<=-.05*perf[(perf.system==system)&(perf.cell=="C0_pair")].iloc[0].annualized_volatility and cc.delta_sharpe>=-.10)
        else: g6=bool(cc.delta_cvar>=.05*abs(perf[(perf.system==system)&(perf.cell=="C0_pair")].iloc[0].cvar_5pct_daily) and cc.delta_sharpe>=-.10)
        vals=[True,g1,bool(sep),g3,g4,g5,g6]
        for gn,v in zip(cfg["selection"]["gate_order"],vals): gate.append({"candidate":f"{system}_{'StudentTHMM_'+best if system=='S1' else 'DiscreteJM_F_RV'}_U1_h1","system":system,"gate":gn,"pass":bool(v)})
    for system,reason in (("S3","No validated asymmetric Student-t MS-GARCH/GJR implementation was present; no cosmetic substitute was used."),("S4","The balanced U2/U3 histories rely on unvalidated surviving mutual-fund proxies and omit required developed ex-US, mid-cap, REIT, commodities, and physical gold sleeves.")):
        for gn in cfg["selection"]["gate_order"]:
            gate.append({"candidate":f"{system}_excluded","system":system,"gate":gn,"pass":False if gn=="G0_DATA" else None,"reason":reason if gn=="G0_DATA" else "not reached"})
    gate_df=pd.DataFrame(gate); gate_df.to_csv(OUT/"candidate_gate_evidence.csv",index=False)
    diagnoses={}
    for system in ("S1","S2"):
        g=gate_df[gate_df.system==system]; failed=g[g["pass"]==False]
        first=failed.iloc[0].gate if len(failed) else None
        mapping={"G1_STATE":"D2_STATE","G2_SEPARATION":"D2_STATE","G3_FORECAST":"D3_PREDICTABILITY","G4_INCREMENT":"D4_REDUNDANCY","G5_HEADROOM":"D1_OPPORTUNITY_SET","G6_TRADABLE":"D5_MAPPING"}
        diagnoses[system]={"first_failed_gate":first,"dominant_diagnosis":mapping.get(first,"PASS")}
    diagnoses["S3"]={"first_failed_gate":"G0_DATA/implementation","dominant_diagnosis":"D0_DATA","detail":"method implementation unavailable"}
    diagnoses["S4"]={"first_failed_gate":"G0_DATA","dominant_diagnosis":"D0_DATA","detail":"proxy validation and required sleeves incomplete"}
    write_json(OUT/"failure_diagnosis.json",diagnoses)
    passing=[]
    for system in ("S1","S2"):
        if gate_df[gate_df.system==system]["pass"].fillna(False).all(): passing.append(system)
    closest=min(("S1","S2"),key=lambda s:int((gate_df[gate_df.system==s]["pass"]==False).sum()))
    specs={
      "S1":{"universe":"U1: 12 FF VW industries plus VUSTX","features":families[best],"detector":f"two-state Student-t diagonal HMM; restarts {cfg['training']['restarts']}","fitting":"fit 1991-2013 once after nested training folds","forecast":"constant-transition h1 probabilities; empirical outcome calibration","horizon_weeks":1,"rl_channel":"one calibrated probability of next-week high realized variance","c1_mapping":"weekly-scale state covariance mixture into capped GMV","r0_control":"B+X regime-free control required because X is not contained fully in B","primary_family":"risk_tail","known_risks":"validation reuse, covariance estimation, VUSTX proxy"},
      "S2":{"universe":"U1: 12 FF VW industries plus VUSTX","features":families['F_RV'],"detector":f"two-state discrete JM; penalty {jfit['penalty']}; restarts {cfg['training']['restarts']}","fitting":"nested training-fold penalty selection then 1991-2013 refit","forecast":"empirical Markov propagation and outcome calibration","horizon_weeks":1,"rl_channel":"one calibrated probability of next-week tail loss","c1_mapping":"smooth industry-to-VUSTX defensive rotation","r0_control":"B+X regime-free control required","primary_family":"risk_tail","known_risks":"jump-state discreteness, rebound mixing, turnover"}}
    shortlist={"selected_for_part2":[specs[s]|{"system":s} for s in passing[:2]],"no_candidate_passed":len(passing)==0,
               "closest_candidate":specs[closest]|{"system":closest,"failed_gate":diagnoses[closest]["first_failed_gate"]}}
    write_json(OUT/"part2_shortlist.json",shortlist)

    integrity={"status":"pass","canonical_project_root":str(ROOT),"hard_max_date":str(HARD_MAX.date()),"loaded_max_dates":{k:str(v.index.max().date()) for k,v in universes.items()},
      "registry_sha256_at_start":registry_hash,"training_only_scalers":True,"macro_rule":"past-release forward-fill then one trading-day lag inherited from audited builder",
      "signal_before_execution":all((f.signal<f.execution).all() for cells in systems.values() for f in cells.values()),"portfolio_long_only":all((f.filter(like='target_')>=-1e-12).all().all() for cells in systems.values() for f in cells.values()),
      "portfolio_unlevered":all((f.filter(like='target_').sum(axis=1)<=1+1e-10).all() for cells in systems.values() for f in cells.values()),
      "covariance_scale":"weekly for both rolling and state-conditioned S1 matrices","probability_models":"calibrated empirical state rates or logistic classification; no Ridge-to-probability formula",
      "forecast_ground_truth":"observable future variance/tail outcomes, never detector hard labels","no_rl_import_or_execution":True,"s3_substitution":False,
      "u3_status":"maximal balanced proxy subset only; not equivalent to requested literature 12 assets"}
    write_json(OUT/"integrity_audit.json",integrity)
    run={"status":"completed","command":"py -3.12 experiments/stage1_final_diagnostic_part1/run_part1.py","runtime_seconds":time.perf_counter()-started,
      "python":sys.version,"platform":platform.platform(),"versions":{"numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__,"scikit_learn":sklearn.__version__},
      "canonical_root":str(ROOT),"registry_sha256_at_start":registry_hash,"random_initializations":cfg["training"]["restarts"],"selected_feature_family":best,"selected_jump_penalty":jfit["penalty"],
      "data_cutoffs":{"training":"2013-12-31","validation":"2018-12-31","hard_max":"2018-12-31"},"git_commit":None,"working_tree_state":"not a Git repository; hashes in artifact manifest"}
    write_json(OUT/"run_record.json",run)
    write_json(OUT/"test_results.json",{"status":"pending","note":"populated by test_part1.py"})
    print(json.dumps({"status":"completed","feature_family":best,"diagnoses":diagnoses,"part2":shortlist},indent=2))


if __name__=="__main__":
    main()
