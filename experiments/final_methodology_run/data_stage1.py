from __future__ import annotations
import io,json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss,roc_auc_score
from .common import *
from src.regime_engines import StudentTHMMDiagonal

FEATURES=("market_mean5","market_mean21","market_mom63","market_mom126","spread_mean21","market_log_rv5","market_log_rv21","market_log_rv63","market_down21","market_down_semivar21","vol_of_vol21","avg_corr63","pc1_share63","equity_bond_corr63","vix","credit","term")
BASE=tuple([f"{s}_vol21" for s in SLEEVES[:-1]]+["market_vol21","market_vol63","avg_corr_63","pc1_share_63","market_drawdown"])

def yahoo_return(path):
 raw=json.loads(path.read_text(encoding="utf-8"))["chart"]["result"][0];idx=pd.to_datetime(raw["timestamp"],unit="s",utc=True).tz_convert(None).normalize()
 adj=pd.Series(raw["indicators"]["adjclose"][0]["adjclose"],index=idx,dtype=float).dropna();adj=adj[~adj.index.duplicated(keep="last")].sort_index()
 return adj.pct_change(fill_method=None).rename("VUSTX")

def load_data(write_provenance=True):
 ind=pd.read_parquet(ROOT/"artifacts/four_cell_v2/data/industry_vw_simple_returns.parquet").sort_index();fac=pd.read_parquet(ROOT/"artifacts/four_cell_v2/data/factors_daily.parquet").sort_index()
 ind.index=pd.DatetimeIndex(ind.index).normalize();fac.index=pd.DatetimeIndex(fac.index).normalize();ff=ind.index.intersection(fac.index);ind=ind.loc[ff,list(SLEEVES[:-1])];fac=fac.loc[ff]
 new=yahoo_return(ROOT/"outputs/final_paper_evaluation/raw/VUSTX_yahoo_chart.json")
 frozen=pd.read_parquet(ROOT/"artifacts/regime_allocator_bakeoff/vustx_daily.parquet");frozen["date"]=pd.to_datetime(frozen.date);frozen=frozen.set_index("date").vustx_total_return.rename("VUSTX")
 overlap=ff.intersection(frozen.index).intersection(new.index);overlap=overlap[(overlap>=TRAIN_START)&(overlap<=VALID_END)];delta=np.abs(frozen.loc[overlap]-new.loc[overlap])
 if len(overlap)<7000 or delta.max()>5e-6:raise RuntimeError(f"VUSTX overlap failed: rows={len(overlap)}, max={delta.max()}")
 pre=ff.intersection(frozen.dropna().index);pre=pre[(pre>=TRAIN_START)&(pre<=VALID_END)];post=ff.intersection(new.dropna().index);post=post[(post>VALID_END)&(post<=TEST_END)]
 idx=pre.append(post);v=pd.concat([frozen.loc[pre],new.loc[post]])
 u1=ind.loc[idx].join(v);fac=fac.loc[idx]
 macro=pd.DataFrame(index=idx);macro_checks=[]
 for sid in ("VIXCLS","BAA10Y","T10Y2Y"):
  path=ROOT/f"outputs/final_paper_evaluation/raw/{sid}_FRED.csv";raw=pd.read_csv(path);dc="observation_date" if "observation_date" in raw else "DATE";raw[dc]=pd.to_datetime(raw[dc]);s=pd.to_numeric(raw[sid],errors="coerce").set_axis(raw[dc]).sort_index()
  old=pd.read_csv(ROOT/f"data/raw/fred/four_cell_v2/{sid}.csv");old["observation_date"]=pd.to_datetime(old.observation_date);o=pd.to_numeric(old[sid],errors="coerce").set_axis(old.observation_date).dropna()
  common=s.dropna().index.intersection(o.index);common=common[(common>=TRAIN_START)&(common<=VALID_END)];err=float(np.max(np.abs(s.loc[common]-o.loc[common])))
  if len(common)!=len(o.loc[TRAIN_START:VALID_END]) or err>1e-12:raise RuntimeError(f"{sid} overlap failed: rows={len(common)}, error={err}")
  macro[sid]=s.reindex(idx).ffill().shift(1);macro_checks.append({"series":sid,"rows":len(common),"max_abs_error":err})
 if u1.isna().any().any() or fac[["market_excess_return","market_total_return","risk_free_return"]].isna().any().any():raise RuntimeError("asset returns contain missing values")
 if macro.loc["1991-07-01":].isna().any().any():raise RuntimeError("lagged macro data contain missing values")
 if idx.max()>pd.Timestamp(TEST_END):raise RuntimeError("post-2025 outcome detected")
 provenance={"schema":"final_methodology_data/v1","created_utc":datetime.now(timezone.utc).isoformat(),"calendar":{"start":str(idx.min().date()),"end":str(idx.max().date()),"rows":len(idx)},
  "VUSTX":{"instrument":"Vanguard Long-Term Treasury Fund Investor Shares","role":"long-duration Treasury mutual-fund proxy","return":"Yahoo adjusted-close total return","frozen_through_2018":True,"current_from_2019":True,"overlap_rows":len(overlap),"max_abs_return_error":float(delta.max()),"ceiling":5e-6},
  "macro":{"alignment":"past-only forward fill then one market-day lag","checks":macro_checks},"French":{"release":"202606_CRSP","industries":"value-weighted daily simple total returns","market":"Mkt-RF + RF"},
  "missingness":{"U1":u1.isna().sum().to_dict(),"factors":fac.isna().sum().to_dict(),"macro_after_usable_start":macro.loc["1991-07-01":].isna().sum().to_dict()},"no_2026":True}
 if write_provenance:atomic_json(OUT/"data_provenance.json",provenance)
 return {"u1":u1,"factors":fac,"macro":macro}

def dependence(ind,names):
 a=ind.to_numpy(float);out=np.full((len(a),2),np.nan)
 for i in range(62,len(a)):
  cov=np.cov(a[i-62:i+1],rowvar=False);sd=np.sqrt(np.maximum(np.diag(cov),1e-18));corr=cov/np.outer(sd,sd);eig=np.linalg.eigvalsh(cov);out[i]=corr[np.triu_indices(12,1)].mean(),eig[-1]/max(eig.sum(),1e-18)
 return pd.DataFrame(out,index=ind.index,columns=names)

def raw_features(data):
 f=data["factors"];ind=data["u1"][list(SLEEVES[:-1])];market=f.market_excess_return;bond=data["u1"].VUSTX-f.risk_free_return;x=pd.DataFrame(index=market.index)
 x["market_mean5"]=market.ewm(halflife=5,adjust=False).mean();x["market_mean21"]=market.ewm(halflife=21,adjust=False).mean();x["market_mom63"]=np.log1p(f.market_total_return).rolling(63).sum();x["market_mom126"]=np.log1p(f.market_total_return).rolling(126).sum();x["spread_mean21"]=(market-bond).ewm(halflife=21,adjust=False).mean()
 for w in (5,21,63):x[f"market_log_rv{w}"]=np.log(market.pow(2).rolling(w).mean().clip(lower=1e-12))
 x["market_down21"]=np.log(np.sqrt(market.clip(upper=0).pow(2).ewm(halflife=21,adjust=False).mean()).clip(lower=1e-8));x["market_down_semivar21"]=market.clip(upper=0).pow(2).rolling(21).mean();x["vol_of_vol21"]=x.market_log_rv5.rolling(21).std();x=x.join(dependence(ind,["avg_corr63","pc1_share63"]));x["equity_bond_corr63"]=market.rolling(63).corr(bond);x["vix"]=np.log(data["macro"].VIXCLS.clip(lower=1e-6));x["credit"]=data["macro"].BAA10Y;x["term"]=data["macro"].T10Y2Y
 b=pd.DataFrame(index=ind.index)
 for c in SLEEVES[:-1]:b[f"{c}_vol21"]=np.sqrt(ind[c].pow(2).rolling(21).mean()*252)
 b["market_vol21"]=np.sqrt(f.market_total_return.pow(2).rolling(21).mean()*252);b["market_vol63"]=np.sqrt(f.market_total_return.pow(2).rolling(63).mean()*252);b=b.join(dependence(ind,["avg_corr_63","pc1_share_63"]));wealth=(1+f.market_total_return).cumprod();b["market_drawdown"]=wealth/wealth.cummax()-1
 variance=market.pow(2);return x[list(FEATURES)].dropna(),b[list(BASE)],variance

def weekly_last(frame):
 iso=frame.index.isocalendar();key=pd.Series(list(zip(iso.year,iso.week)),index=frame.index);idx=[pd.DatetimeIndex(v)[-1] for v in key.groupby(key,sort=False).groups.values()];return frame.loc[pd.DatetimeIndex(idx)]
def weekly_sum(series):
 iso=series.index.isocalendar();key=pd.Series(list(zip(iso.year,iso.week)),index=series.index);return pd.Series([series.loc[pd.DatetimeIndex(v)].sum() for v in key.groupby(key,sort=False).groups.values()],index=[pd.DatetimeIndex(v)[-1] for v in key.groupby(key,sort=False).groups.values()])

def fit_transform(train,allx):
 lo=train.quantile(.01);hi=train.quantile(.99);cl=train.clip(lo,hi,axis=1);mean=cl.mean();scale=cl.std(ddof=0).replace(0,1);spec={"lower":lo.to_dict(),"upper":hi.to_dict(),"mean":mean.to_dict(),"scale":scale.to_dict(),"fit_end":TRAIN_END,"winsor_quantiles":[.01,.99]}
 return ((allx.clip(lo,hi,axis=1)-mean)/scale).to_numpy(float),spec

def make_model(arrays):
 m=StudentTHMMDiagonal(2);m.pi=arrays["pi"];m.A=arrays["A"];m.mu=arrays["mu"];m.var=arrays["var"];m.nu=arrays["nu"];return m
def model_bytes(arrays):
 buf=io.BytesIO();np.savez(buf,**arrays);return buf.getvalue()
def load_model(path):
 with np.load(path) as z:arrays={k:z[k] for k in z.files}
 return make_model(arrays),arrays

def fit_stage1(data,resume=True):
 done=OUT/"stage1/stage1_complete.json";model_path=OUT/"stage1/stage1_model.npz"
 if resume and done.exists():
  meta=read_json(done)
  if meta.get("schema")!="final_stage1_complete/v1" or meta.get("fit_end")!=TRAIN_END or digest(model_path)!=meta["model_sha256"] or digest(OUT/"stage1/stage1_transforms.json")!=meta["transforms_sha256"]:raise RuntimeError("Stage-1 model/transform hash mismatch")
  for name,h in meta.get("artifacts",{}).items():
   if not (OUT/"stage1"/name).is_file() or digest(OUT/"stage1"/name)!=h:raise RuntimeError(f"Stage-1 artifact mismatch: {name}")
  # Recompute the training-only z normalization from the serialized model.  This
  # also repairs the pre-RL artifact produced by the original overly strict guard.
  xdaily,_,_=raw_features(data);xw=weekly_last(xdaily);trans=read_json(OUT/"stage1/stage1_transforms.json")
  x=((xw[list(FEATURES)].clip(pd.Series(trans["X"]["lower"]),pd.Series(trans["X"]["upper"]),axis=1)-pd.Series(trans["X"]["mean"]))/pd.Series(trans["X"]["scale"])).to_numpy(float)
  model,arrays=load_model(model_path);p=model.filtered(x);z=(p@arrays["A"])@np.asarray(meta["q"]);train_mask=np.asarray(xw.index<=pd.Timestamp(TRAIN_END),dtype=bool);expected_mean=float(np.mean(z[train_mask]));expected_scale=float(np.std(z[train_mask],ddof=0))
  correction=abs(float(trans["z"]["mean"])-expected_mean)>1e-12 or abs(float(trans["z"]["scale"])-expected_scale)>1e-12
  if correction:
   prior={"mean":float(trans["z"]["mean"]),"scale":float(trans["z"]["scale"])};trans["z"].update({"mean":expected_mean,"scale":expected_scale,"fit_end":TRAIN_END});atomic_json(OUT/"stage1/stage1_transforms.json",trans);meta["transforms_sha256"]=digest(OUT/"stage1/stage1_transforms.json");meta["z_normalization_correction"]={"reason":"align saved normalization with the serialized model's complete causal 1991-2013 path before any RL training","prior":prior,"corrected":{"mean":expected_mean,"scale":expected_scale},"hmm_refit":False,"rl_training_started":False}
   result=build_stage1_from_model(data,model_path,meta,write=True);meta["artifacts"]={n:digest(OUT/"stage1"/n) for n in ("stage1_serialization_test.json","stage1_signals.parquet","base_B_standardized.parquet")};atomic_json(done,meta);result["meta"]=meta;return result
  return build_stage1_from_model(data,model_path,meta,write=not (OUT/"stage1/stage1_signals.parquet").exists())
 xdaily,bdaily,var=raw_features(data);xw=weekly_last(xdaily);bw=weekly_last(bdaily).reindex(xw.index);vw=weekly_sum(var).reindex(xw.index)
 train=xw.index<=TRAIN_END;xall,xspec=fit_transform(xw.loc[train],xw);xtr=xall[train];candidates=[];restarts=[]
 for seed in (11,23,37,47,59):
  m=StudentTHMMDiagonal(2,n_iter=35,tol=1e-5,random_state=seed).fit(xtr);score=float(m.score(xtr));candidates.append((score,seed,m));restarts.append({"seed":seed,"training_log_likelihood":score})
 score,selected,m=max(candidates,key=lambda z:z[0]);p0=m.filtered(xall);means=np.array([np.average(vw.loc[train],weights=p0[train,j]) for j in range(2)]);order=np.argsort(means)
 arrays={"pi":m.pi[order],"A":m.A[np.ix_(order,order)],"mu":m.mu[order],"var":m.var[order],"nu":m.nu[order]};ordered=make_model(arrays);p=ordered.filtered(xall)
 if np.max(np.abs(p-p0[:,order]))>1e-10:raise RuntimeError("state reordering changed filtered path")
 future=vw.shift(-1);tv=train&future.notna()&(xw.index<=pd.Timestamp(TRAIN_END)-pd.Timedelta(days=7));threshold=float(future.loc[tv].quantile(.8));event=(future.loc[tv]>threshold).astype(float);q=np.array([np.average(event,weights=p[tv,j]) for j in range(2)]);z=(p@arrays["A"])@q;train_mask=np.asarray(xw.index<=pd.Timestamp(TRAIN_END),dtype=bool);zmean=float(np.mean(z[train_mask]));zscale=float(np.std(z[train_mask],ddof=0))
 bvalid=bw.notna().all(axis=1);btrain=bw.index<=TRAIN_END;Ball,bspec=fit_transform(bw.loc[btrain&bvalid],bw.loc[bvalid]);bmap=pd.DataFrame(Ball,index=bw.index[bvalid],columns=BASE)
 model_path.parent.mkdir(parents=True,exist_ok=True);atomic_bytes(model_path,model_bytes(arrays));atomic_json(OUT/"stage1/stage1_transforms.json",{"X":xspec,"B":bspec,"z":{"mean":zmean,"scale":zscale,"fit_end":TRAIN_END},"feature_order":list(FEATURES),"base_order":list(BASE)})
 meta={"schema":"final_stage1_complete/v1","selected_restart":selected,"training_log_likelihood":score,"restarts":restarts,"threshold":threshold,"q":q.tolist(),"state_variance_order":means[order].tolist(),"model_sha256":digest(model_path),"transforms_sha256":digest(OUT/"stage1/stage1_transforms.json"),"fit_end":TRAIN_END}
 result=build_stage1_from_model(data,model_path,meta,write=True);meta["artifacts"]={n:digest(OUT/"stage1"/n) for n in ("stage1_serialization_test.json","stage1_signals.parquet","base_B_standardized.parquet")};atomic_json(done,meta);result["meta"]=meta;return result

def build_stage1_from_model(data,model_path,meta,write):
 xdaily,bdaily,var=raw_features(data);xw=weekly_last(xdaily);bw=weekly_last(bdaily).reindex(xw.index);trans=read_json(OUT/"stage1/stage1_transforms.json")
 def apply(frame,spec,cols):return ((frame[list(cols)].clip(pd.Series(spec["lower"]),pd.Series(spec["upper"]),axis=1)-pd.Series(spec["mean"]))/pd.Series(spec["scale"])).to_numpy(float)
 x=apply(xw,trans["X"],FEATURES);model,arrays=load_model(model_path);p=model.filtered(x);q=np.asarray(meta["q"]);z=(p@arrays["A"])@q;zstd=(z-trans["z"]["mean"])/trans["z"]["scale"]
 # Reload and recurse over the complete history before applying any downstream
 # usability mask.  This proves that continuation is not spliced or anchored.
 reloaded,_=load_model(model_path);p2_full=reloaded.filtered(x);z2_full=(p2_full@arrays["A"])@q;zstd2_full=(z2_full-trans["z"]["mean"])/trans["z"]["scale"]
 bvalid=bw.notna().all(axis=1)
 if not bvalid.all():
  xw=xw.loc[bvalid];x=x[bvalid];p=p[bvalid];z=z[bvalid];zstd=zstd[bvalid];p2_full=p2_full[bvalid];z2_full=z2_full[bvalid];zstd2_full=zstd2_full[bvalid];bw=bw.loc[bvalid]
 B=apply(bw,trans["B"],BASE);executions=[]
 for d in xw.index:
  pos=data["u1"].index.searchsorted(d,side="right");executions.append(data["u1"].index[pos] if pos<len(data["u1"]) else pd.NaT)
 ok=pd.notna(executions);signals=pd.DataFrame({"signal_date":xw.index[ok],"execution_date":np.asarray(executions)[ok],"p_low":p[ok,0],"p_high":p[ok,1],"z_t":z[ok],"z_standardized":zstd[ok]});B=B[ok];x=x[ok];p=p[ok];z=z[ok];zstd=zstd[ok];p2=p2_full[ok];z2=z2_full[ok];zstd2=zstd2_full[ok]
 if write:
  signals.to_parquet(OUT/"stage1/stage1_signals.parquet",index=False);pd.DataFrame(B,index=signals.signal_date,columns=BASE).to_parquet(OUT/"stage1/base_B_standardized.parquet")
 stored=pd.read_parquet(OUT/"stage1/stage1_signals.parquet") if (OUT/"stage1/stage1_signals.parquet").is_file() else signals
 stored_p=stored[["p_low","p_high"]].to_numpy(float);stored_z=stored.z_t.to_numpy(float);stored_zstd=stored.z_standardized.to_numpy(float)
 perr=float(max(np.max(np.abs(p2-p)),np.max(np.abs(stored_p-p))))
 zerr=float(max(np.max(np.abs(z2-z)),np.max(np.abs(stored_z-z))))
 zstderr=float(max(np.max(np.abs(zstd2-zstd)),np.max(np.abs(stored_zstd-zstd))))
 ser={"schema":"stage1_serialization_test/v1","recursion":"complete history from saved initial distribution; no splice or boundary anchor","p_max_abs_error":perr,"z_max_abs_error":zerr,"z_standardized_max_abs_error":zstderr,"passed":bool(perr<1e-12 and zerr<1e-12 and zstderr<1e-12)}
 if not ser["passed"]:raise RuntimeError("Stage-1 serialization test failed")
 atomic_json(OUT/"stage1/stage1_serialization_test.json",ser)
 return {"signals":signals,"B":B.astype(np.float32),"p":p,"z":z,"zstd":zstd.astype(np.float32),"x":x,"meta":meta,"arrays":arrays,"weekly_variance":weekly_sum(var).reindex(pd.DatetimeIndex(signals.signal_date)).to_numpy()}
