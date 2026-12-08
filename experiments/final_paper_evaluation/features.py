from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gammaln

from .common import DEV_END, OUT, ROOT, SLEEVES, TRAIN_END, read_json


def _dependence(industry: pd.DataFrame, names=("avg_corr63", "pc1_share63")) -> pd.DataFrame:
    a = industry.to_numpy(float); out = np.full((len(a), 2), np.nan)
    for i in range(62, len(a)):
        cov = np.cov(a[i-62:i+1], rowvar=False)
        sd = np.sqrt(np.maximum(np.diag(cov), 1e-18)); corr = cov / np.outer(sd, sd)
        eig = np.linalg.eigvalsh(cov)
        out[i] = corr[np.triu_indices(12, 1)].mean(), eig[-1] / max(eig.sum(), 1e-18)
    return pd.DataFrame(out, index=industry.index, columns=list(names))


def _weekly(frame: pd.DataFrame) -> pd.DataFrame:
    iso = frame.index.isocalendar(); key = pd.Series(list(zip(iso.year, iso.week)), index=frame.index)
    idx = [pd.DatetimeIndex(v)[-1] for v in key.groupby(key, sort=False).groups.values()]
    return frame.loc[pd.DatetimeIndex(idx)].copy()


def _transform(frame: pd.DataFrame, spec: dict, columns: list[str]) -> np.ndarray:
    lo, hi = pd.Series(spec["lower"]), pd.Series(spec["upper"])
    mean, scale = pd.Series(spec["mean"]), pd.Series(spec["scale"])
    value = (frame[columns].clip(lo, hi, axis="columns") - mean) / scale
    if not np.isfinite(value.to_numpy()).all(): raise RuntimeError("nonfinite frozen transformation")
    return value.to_numpy(np.float32)


def _stage1_raw(data: dict, order: list[str]) -> pd.DataFrame:
    f, industry, macro = data["factors"], data["u1"][list(SLEEVES[:-1])], data["macro"]
    market = f.market_excess_return; bond_excess = data["u1"].VUSTX - f.risk_free_return
    feat = pd.DataFrame(index=market.index)
    feat["market_mean5"] = market.ewm(halflife=5, adjust=False).mean()
    feat["market_mean21"] = market.ewm(halflife=21, adjust=False).mean()
    feat["market_mom63"] = np.log1p(f.market_total_return).rolling(63).sum()
    feat["market_mom126"] = np.log1p(f.market_total_return).rolling(126).sum()
    feat["spread_mean21"] = (market - bond_excess).ewm(halflife=21, adjust=False).mean()
    for w in (5, 21, 63): feat[f"market_log_rv{w}"] = np.log(market.pow(2).rolling(w).mean().clip(lower=1e-12))
    down = np.sqrt(market.clip(upper=0).pow(2).ewm(halflife=21, adjust=False).mean())
    feat["market_down21"] = np.log(down.clip(lower=1e-8))
    feat["market_down_semivar21"] = market.clip(upper=0).pow(2).rolling(21).mean()
    feat["vol_of_vol21"] = feat.market_log_rv5.rolling(21).std()
    feat = feat.join(_dependence(industry))
    feat["equity_bond_corr63"] = market.rolling(63).corr(bond_excess)
    feat["vix"] = np.log(macro.VIXCLS.clip(lower=1e-6))
    feat["credit"] = macro.BAA10Y
    feat["term"] = macro.T10Y2Y
    return feat[order].dropna()


def _base_raw(data: dict) -> pd.DataFrame:
    industry = data["u1"][list(SLEEVES[:-1])]; market = data["factors"].market_total_return
    out = pd.DataFrame(index=industry.index)
    for col in SLEEVES[:-1]: out[f"{col}_vol21"] = np.sqrt(industry[col].pow(2).rolling(21).mean() * 252)
    out["market_vol21"] = np.sqrt(market.pow(2).rolling(21).mean() * 252)
    out["market_vol63"] = np.sqrt(market.pow(2).rolling(63).mean() * 252)
    out = out.join(_dependence(industry, ("avg_corr_63", "pc1_share_63")))
    wealth = (1 + market).cumprod(); out["market_drawdown"] = wealth / wealth.cummax() - 1
    return out


def _emission_probabilities(x: np.ndarray, params: dict) -> np.ndarray:
    mu=np.asarray(params["mu"]); var=np.asarray(params["variance_diagonal"]); nu=np.asarray(params["degrees_of_freedom"])
    d=x.shape[1]
    logb=np.empty((len(x),2))
    for j in range(2):
        diff=x-mu[j]; d2=np.sum(diff*diff/var[j],axis=1)
        logb[:,j]=(gammaln((nu[j]+d)/2)-gammaln(nu[j]/2)-.5*d*np.log(nu[j]*np.pi)-.5*np.log(var[j]).sum()-.5*(nu[j]+d)*np.log1p(d2/nu[j]))
    return np.exp(logb-logb.max(axis=1,keepdims=True))


def _continue_filtered(x: np.ndarray, previous_probability: np.ndarray, params: dict) -> np.ndarray:
    """Continue after a frozen filtered-belief anchor; do not restart from pi."""
    A=np.asarray(params["transition"]);b=_emission_probabilities(x,params);p=np.empty_like(b)
    previous=np.asarray(previous_probability,float)
    for i in range(len(x)):
        p[i]=(previous@A)*b[i];p[i]/=p[i].sum();previous=p[i]
    return p


def build_features(data: dict) -> dict:
    prov=read_json(ROOT/"outputs/stage1_lock_rl_information_test/stage1_signal_provenance.json")
    schema=read_json(ROOT/"outputs/final_rl_bakeoff/feature_schema.json")
    raw_daily=_stage1_raw(data,prov["feature_order"]); raw_weekly=_weekly(raw_daily)
    execution=[]
    for d in raw_weekly.index:
        pos=data["u1"].index.searchsorted(d,side="right")
        execution.append(data["u1"].index[pos] if pos<len(data["u1"]) else pd.NaT)
    valid=pd.notna(execution); raw_weekly=raw_weekly.loc[valid]; executions=pd.DatetimeIndex(np.asarray(execution)[valid])
    x=_transform(raw_weekly,prov["X_transform"],prov["feature_order"])
    params=prov["model_parameters_ordered_low_to_high_variance"]
    A=np.asarray(params["transition"]); q=np.asarray(prov["calibration"]["state_event_rates_low_to_high"])
    base_daily=_base_raw(data); base=_weekly(base_daily).reindex(raw_weekly.index)
    if base.isna().any().any(): raise RuntimeError("base feature reconstruction has missing rows")
    B=_transform(base,schema["base_transform"],schema["base_columns"])
    # Exact pre-2019 checks against frozen actor inputs. Stored beliefs are the
    # historical numerical truth; frozen parameters continue after their last row.
    old_s=pd.read_csv(ROOT/"outputs/final_rl_bakeoff/stage1_signal_weekly.csv",parse_dates=["signal_date","execution_date"])
    old_b=pd.read_csv(ROOT/"outputs/final_rl_bakeoff/base_feature_block_B.csv",parse_dates=["signal_date","execution_date"])
    old_x=pd.read_csv(ROOT/"outputs/stage1_lock_rl_information_test/raw_feature_block_X.csv",parse_dates=["signal_date","execution_date"])
    old_dates=pd.DatetimeIndex(old_s.signal_date);pre=raw_weekly.index<=DEV_END
    if not pd.DatetimeIndex(raw_weekly.index[pre]).equals(old_dates) or not pd.DatetimeIndex(executions[pre]).equals(pd.DatetimeIndex(old_s.execution_date)):
        raise RuntimeError("frozen weekly schedule not reproduced")
    xerr=float(np.max(np.abs(raw_weekly.loc[old_dates,prov["feature_order"]].to_numpy()-old_x[prov["feature_order"]].to_numpy())))
    berr=float(np.max(np.abs(base.loc[old_dates,schema["base_columns"]].to_numpy()-old_b[schema["base_columns"]].to_numpy())))
    if xerr>2e-10 or berr>2e-10:raise RuntimeError(f"frozen raw-feature overlap failure: X={xerr}, B={berr}")
    p_pre=old_s[["p_filtered_low_variance","p_filtered_high_variance"]].to_numpy(float);z_pre=old_s.z_t.to_numpy(float)
    post=~pre;p_post=_continue_filtered(x[post],p_pre[-1],params);z_post=(p_post@A)@q
    p=np.vstack([p_pre,p_post]);z=np.r_[z_pre,z_post]
    zstd=((z-schema["z_transform"]["mean"])/schema["z_transform"]["scale"]).astype(np.float32)
    signals=pd.DataFrame({"signal_date":raw_weekly.index,"execution_date":executions,"p_low":p[:,0],"p_high":p[:,1],"z_t":z,"z_standardized":zstd})
    zerr=float(np.max(np.abs(signals.loc[pre,"z_t"].to_numpy()-old_s.z_t.to_numpy())))
    return {"signals":signals,"B":B,"base_raw":base,"stage1_raw":raw_weekly,"p":p,"z":z,"zstd":zstd,
            "schema":schema,"provenance":prov,"overlap":{"z_max_abs_error":zerr,"B_max_abs_error":berr,"X_max_abs_error":xerr,"rows":len(old_s),"passed":True,
              "filter_continuation":"anchored at stored 2018-12-28 causal belief; frozen parameter recursion begins with first post-2018 completed week"}}
