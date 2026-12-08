from __future__ import annotations
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .common import *

METRIC_NAMES=("rf_excess_sharpe","sortino","cagr","annualized_arithmetic_return","annualized_arithmetic_excess_return","annualized_log_excess_return","annualized_volatility","daily_var95_excess","daily_cvar95_excess","downside_deviation","maximum_drawdown","calmar","terminal_wealth","annualized_turnover","total_transaction_cost","mean_cash","mean_risky_exposure","mean_vustx","weight_hhi","cash_above_90pct")

def daily(name,partition):return pd.read_parquet(OUT/"paths"/f"{name}__{partition}__daily.parquet")
def weekly(name,partition):return pd.read_parquet(OUT/"paths"/f"{name}__{partition}__weekly.parquet")

def metrics(d,w):
 r=d.net_return.to_numpy(float);rf=d.risk_free_return.to_numpy(float);ex=r-rf;logex=np.log1p(r)-np.log1p(rf);years=len(r)/252.;wealth=np.cumprod(1+r);peak=np.maximum.accumulate(np.r_[1.,wealth])[1:];dd=wealth/peak-1;sd=ex.std(ddof=1);down=np.sqrt(np.mean(np.minimum(ex,0)**2))*np.sqrt(252);q=np.quantile(ex,.05)
 return {"rf_excess_sharpe":float(ex.mean()/sd*np.sqrt(252)) if sd>1e-15 else None,"sortino":float(ex.mean()*252/down) if down>1e-15 else None,"cagr":float(np.exp(np.log1p(r).sum()/years)-1),"annualized_arithmetic_return":float(r.mean()*252),"annualized_arithmetic_excess_return":float(ex.mean()*252),"annualized_log_excess_return":float(logex.mean()*252),"annualized_volatility":float(r.std(ddof=1)*np.sqrt(252)),"daily_var95_excess":float(q),"daily_cvar95_excess":float(ex[ex<=q].mean()),"downside_deviation":float(down),"maximum_drawdown":float(dd.min()),"calmar":float((np.exp(np.log1p(r).sum()/years)-1)/abs(dd.min())) if dd.min()<0 else None,"terminal_wealth":float(wealth[-1]),"annualized_turnover":float(w.turnover.sum()/years),"total_transaction_cost":float(w.cost_fraction.sum()),"mean_cash":float(d.cash_weight.mean()),"mean_risky_exposure":float(d.risky_exposure.mean()),"mean_vustx":float(d.weight_VUSTX.mean()) if "weight_VUSTX" in d else None,"weight_hhi":float(np.square(d[[f"weight_{s}" for s in SLEEVES]].to_numpy()).sum(axis=1).mean()) if "weight_VUSTX" in d else None,"cash_above_90pct":float((d.cash_weight>.9).mean()),"daily_observations":len(d),"weekly_decisions":len(w)}

def weekly_returns(frame):
 iso=frame.index.isocalendar();key=pd.Series(list(zip(iso.year,iso.week)),index=frame.index);rows=[]
 for v in key.groupby(key,sort=False).groups.values():
  ix=pd.DatetimeIndex(v);r=(1+frame.loc[ix]).prod()-1;r.name=ix[-1];rows.append(r)
 return pd.DataFrame(rows)

def weekly_excess(d):
 d=d.copy();d["date"]=pd.to_datetime(d.date);iso=d.date.dt.isocalendar();d["key"]=list(zip(iso.year,iso.week));return d.groupby("key",sort=False).apply(lambda g:(1+g.net_return).prod()-(1+g.risk_free_return).prod(),include_groups=False).to_numpy(float)
def sharpe(x):
 x=np.asarray(x,float);return x.mean(axis=-1)/x.std(axis=-1,ddof=1)*np.sqrt(52)
def stationary(n,draws=10000,block=4,seed=20260907):
 rng=np.random.default_rng(seed);idx=np.empty((draws,n),np.int32);idx[:,0]=rng.integers(0,n,draws)
 for t in range(1,n):
  restart=rng.random(draws)<1/block;idx[:,t]=np.where(restart,rng.integers(0,n,draws),(idx[:,t-1]+1)%n)
 return idx
def test_record(point,boot,individual=None):
 boot=np.asarray(boot);center=boot-point;p=float((1+np.sum(np.abs(center)>=abs(point)))/(len(boot)+1));lo,hi=np.quantile(boot,[.025,.975])
 return {"estimate":float(point),"ci95":[float(lo),float(hi)],"centered_null_p":p,"individual_seed_estimates":individual,"seed_dispersion_std":float(np.std(individual,ddof=1)) if individual is not None and len(individual)>1 else None,"favorable_seeds":int(np.sum(np.asarray(individual)>0)) if individual is not None else None,"seed_count":len(individual) if individual is not None else None,"draws":10000,"expected_block_weeks":4,"rng_seed":20260907}

def inference(partition):
 r0={s:weekly_excess(daily(f"Q0_R0_seed{s}_ensemble",partition)) for s in SEEDS};r1={s:weekly_excess(daily(f"Q0_R1_seed{s}_ensemble",partition)) for s in SEEDS};c0=weekly_excess(daily("C0_S1_pair",partition));c1=weekly_excess(daily("C1_S1_U1",partition));n=len(c0)
 if any(len(x)!=n for x in [c1,*r0.values(),*r1.values()]):raise RuntimeError("comparison paths are not synchronized")
 idx=stationary(n);out={}
 pc=float(sharpe(c1)-sharpe(c0));bc=sharpe(c1[idx])-sharpe(c0[idx]);out["C1_minus_C0"]=test_record(pc,bc)
 pr=[float(sharpe(r1[s])-sharpe(r0[s])) for s in SEEDS];br=np.column_stack([sharpe(r1[s][idx])-sharpe(r0[s][idx]) for s in SEEDS]).mean(1);out["R1_minus_R0"]=test_record(float(np.mean(pr)),br,pr)
 p1=[float(sharpe(r1[s])-sharpe(c1)) for s in SEEDS];b1=np.column_stack([sharpe(r1[s][idx])-sharpe(c1[idx]) for s in SEEDS]).mean(1);out["R1_minus_C1"]=test_record(float(np.mean(p1)),b1,p1)
 pdd=[value-pc for value in pr];bdd=np.column_stack([(sharpe(r1[s][idx])-sharpe(r0[s][idx]))-bc for s in SEEDS]).mean(1);out["relative_regime_information_effect"]=test_record(float(np.mean(pdd)),bdd,pdd);out["relative_regime_information_effect"]["interpretation"]="contrast of performance differences, not a causal difference-in-differences design"
 benchmarks=("C0_S1_pair","C1_S1_U1","C0_GMV_U1","U1_equal_weight","weekly_60_40","FF_total_market","risk_free_cash");bench={}
 for b in benchmarks:
  y=weekly_excess(daily(b,partition))
  if b=="risk_free_cash":
   bench[b]={"estimate":None,"ci95":[None,None],"centered_null_p":None,"individual_seed_estimates":[None for _ in SEEDS],"seed_dispersion_std":None,"favorable_seeds":None,"seed_count":len(SEEDS),"draws":0,"expected_block_weeks":None,"rng_seed":None,"interpretation":"not applicable: risk-free cash has identically zero excess returns and therefore an undefined excess-return Sharpe ratio"};continue
  points=[float(sharpe(r1[s])-sharpe(y)) for s in SEEDS];boots=np.column_stack([sharpe(r1[s][idx])-sharpe(y[idx]) for s in SEEDS]).mean(1);bench[b]=test_record(float(np.mean(points)),boots,points)
 return out,bench

def metric_contrasts():
 rows=[]
 for part in ("validation","test"):
  c0=metrics(daily("C0_S1_pair",part),weekly("C0_S1_pair",part));c1=metrics(daily("C1_S1_U1",part),weekly("C1_S1_U1",part));r0={s:metrics(daily(f"Q0_R0_seed{s}_ensemble",part),weekly(f"Q0_R0_seed{s}_ensemble",part)) for s in SEEDS};r1={s:metrics(daily(f"Q0_R1_seed{s}_ensemble",part),weekly(f"Q0_R1_seed{s}_ensemble",part)) for s in SEEDS};cross=metrics(daily("Q0_R1_cross_seed_policy_ensemble",part),weekly("Q0_R1_cross_seed_policy_ensemble",part))
  for metric in METRIC_NAMES:
   if any(x.get(metric) is None for x in (c0,c1,cross,*r0.values(),*r1.values())):continue
   dc=float(c1[metric]-c0[metric]);rows.append({"partition":part,"comparison":"C1_minus_C0","metric":metric,"unit":"deterministic","estimate":dc})
   dr=[];rc=[];dd=[]
   for seed in SEEDS:
    dr.append(float(r1[seed][metric]-r0[seed][metric]));rc.append(float(r1[seed][metric]-c1[metric]));dd.append(dr[-1]-dc)
    for name,value in (("R1_minus_R0",dr[-1]),("R1_minus_C1",rc[-1]),("relative_regime_information_effect",dd[-1])):rows.append({"partition":part,"comparison":name,"metric":metric,"unit":f"seed_{seed}","estimate":value})
   for name,values in (("R1_minus_R0",dr),("R1_minus_C1",rc),("relative_regime_information_effect",dd)):rows.append({"partition":part,"comparison":name,"metric":metric,"unit":"paired_seed_mean","estimate":float(np.mean(values))})
   rows.append({"partition":part,"comparison":"R1_cross_seed_policy_ensemble_minus_C1","metric":metric,"unit":"descriptive_not_inference_unit","estimate":float(cross[metric]-c1[metric])})
 return pd.DataFrame(rows)

def annual_results():
 rows=[]
 for p in sorted((OUT/"paths").glob("*__daily.parquet")):
  d=pd.read_parquet(p);partition=str(d.partition.iloc[0]);name=p.name.split(f"__{partition}__daily.parquet")[0];d["date"]=pd.to_datetime(d.date);w=weekly(name,partition);w["execution_date"]=pd.to_datetime(w.execution_date)
  for year,g in d.groupby(d.date.dt.year):rows.append({"strategy":name,"partition":partition,"year":int(year),**metrics(g,w[w.execution_date.dt.year==year])})
 return pd.DataFrame(rows)

def _run_lengths(states):
 out={0:[],1:[]}
 if not len(states):return out
 last=int(states[0]);length=1
 for value in states[1:]:
  value=int(value)
  if value==last:length+=1
  else:out[last].append(length);last=value;length=1
 out[last].append(length);return out

def stage1_diagnostics(stage1,data):
 sig=stage1["signals"].copy();sig["signal_date"]=pd.to_datetime(sig.signal_date);sig["state"]=np.argmax(stage1["p"],axis=1);sig["next_variance"]=pd.Series(stage1["weekly_variance"]).shift(-1).to_numpy();market=weekly_returns(data["factors"][["market_total_return"]]).market_total_return.reindex(pd.DatetimeIndex(sig.signal_date));sig["next_market_return"]=market.shift(-1).to_numpy();wealth=(1+data["factors"].market_total_return).cumprod();dd=wealth/wealth.cummax()-1;iso=dd.index.isocalendar();key=pd.Series(list(zip(iso.year,iso.week)),index=dd.index);ddw=pd.Series([dd.loc[pd.DatetimeIndex(v)].min() for v in key.groupby(key,sort=False).groups.values()],index=[pd.DatetimeIndex(v)[-1] for v in key.groupby(key,sort=False).groups.values()]);sig["next_drawdown"]=ddw.reindex(pd.DatetimeIndex(sig.signal_date)).shift(-1).to_numpy();threshold=stage1["meta"]["threshold"];state_rows=[];part_rows=[];cal_rows=[]
 periods={"training":(TRAIN_START,TRAIN_END),"validation":(VALID_START,VALID_END),"test":(TEST_START,TEST_END)}
 for part,(a,b) in periods.items():
  g=sig[(sig.signal_date>=a)&(sig.signal_date<=b)].dropna(subset=["next_variance"]).copy();event=(g.next_variance>threshold).astype(int);changes=int((g.state.to_numpy()[1:]!=g.state.to_numpy()[:-1]).sum());runs=_run_lengths(g.state.to_numpy());q=g.z_t.quantile([0,.05,.25,.5,.75,.95,1]);auc=float(roc_auc_score(event,g.z_t)) if event.nunique()==2 else None
  part_rows.append({"partition":part,"observations":len(g),"hard_state_changes":changes,"z_mean":float(g.z_t.mean()),"z_std":float(g.z_t.std(ddof=0)),"z_min":float(q.loc[0]),"z_p05":float(q.loc[.05]),"z_p25":float(q.loc[.25]),"z_median":float(q.loc[.5]),"z_p75":float(q.loc[.75]),"z_p95":float(q.loc[.95]),"z_max":float(q.loc[1]),"event_frequency":float(event.mean()),"brier_score":float(np.mean(np.square(g.z_t.to_numpy()-event.to_numpy()))),"roc_auc":auc,"corr_z_next_variance":float(g.z_t.corr(g.next_variance)),"corr_z_next_drawdown":float(g.z_t.corr(g.next_drawdown)),"corr_z_next_market_return":float(g.z_t.corr(g.next_market_return))})
  bins=pd.qcut(g.z_t.rank(method="first"),q=min(10,len(g)),labels=False,duplicates="drop")
  for bin_id,h in g.assign(calibration_bin=bins,event=event).groupby("calibration_bin",sort=True):cal_rows.append({"partition":part,"bin":int(bin_id),"observations":len(h),"predicted_probability_mean":float(h.z_t.mean()),"event_frequency":float(h.event.mean()),"z_min":float(h.z_t.min()),"z_max":float(h.z_t.max())})
  for state in (0,1):
   h=g[g.state==state];lengths=runs[state];state_rows.append({"partition":part,"state":state,"observations":len(h),"occupancy":len(h)/len(g),"hard_state_changes_total":changes,"empirical_run_count":len(lengths),"empirical_mean_duration_weeks":float(np.mean(lengths)) if lengths else None,"empirical_median_duration_weeks":float(np.median(lengths)) if lengths else None,"z_mean":float(h.z_t.mean()),"z_std":float(h.z_t.std(ddof=0)),"high_variance_event_frequency":float((h.next_variance>threshold).mean()),"next_variance_mean":float(h.next_variance.mean()),"next_market_return_mean":float(h.next_market_return.mean()),"next_drawdown_mean":float(h.next_drawdown.mean())})
 state_diag=pd.DataFrame(state_rows);part_diag=pd.DataFrame(part_rows);cal=pd.DataFrame(cal_rows);A=stage1["arrays"]["A"];transition={"transition_matrix":A.tolist(),"expected_duration_weeks":[float(1/(1-A[i,i])) for i in range(2)],"training_threshold":threshold,"state_event_rates":stage1["meta"]["q"]}
 boundaries={"train_to_validation":{"last_train":str(sig[sig.signal_date<=TRAIN_END].signal_date.max().date()),"first_validation":str(sig[sig.signal_date>=VALID_START].signal_date.min().date()),"z_jump":float(sig[sig.signal_date>=VALID_START].z_t.iloc[0]-sig[sig.signal_date<=TRAIN_END].z_t.iloc[-1])},"validation_to_test":{"last_validation":str(sig[sig.signal_date<=VALID_END].signal_date.max().date()),"first_test":str(sig[sig.signal_date>=TEST_START].signal_date.min().date()),"z_jump":float(sig[sig.signal_date>=TEST_START].z_t.iloc[0]-sig[sig.signal_date<=VALID_END].z_t.iloc[-1])}}
 state_diag.to_csv(OUT/"stage1_diagnostics.csv",index=False);part_diag.to_csv(OUT/"stage1_signal_distribution_and_forecast.csv",index=False);cal.to_csv(OUT/"stage1_calibration.csv",index=False);atomic_json(OUT/"stage1_transition_and_continuity.json",{"schema":"stage1_diagnostics/v1",**transition,"boundaries":boundaries})
 lines=["# Stage-1 diagnostic report","","These diagnostics describe the frozen causal representation; they were generated after specification lock and were not used to alter it.","","| Partition | Weeks | Low-state occupancy | High-state occupancy | Brier | ROC AUC |","|---|---:|---:|---:|---:|---:|"]
 for _,r in part_diag.iterrows():
  occ=state_diag[state_diag.partition==r.partition].set_index("state").occupancy;auc="NA" if pd.isna(r.roc_auc) else f"{r.roc_auc:.3f}";lines.append(f"| {r.partition} | {int(r.observations)} | {occ.get(0,np.nan):.3f} | {occ.get(1,np.nan):.3f} | {r.brier_score:.4f} | {auc} |")
 lines.extend(["","The saved machine-readable files contain transition probabilities, model-implied and empirical persistence, z quantiles, calibration bins, boundary continuity, state-conditioned event frequencies, and descriptive associations with subsequent variance, drawdown, and market return.",""])
 atomic_text(OUT/"stage1/stage1_diagnostic_report.md","\n".join(lines));return state_diag

def allocation_diagnostics():
 rows=[]
 for part in ("validation","test"):
  for path in sorted((OUT/"paths").glob(f"*__{part}__weekly.parquet")):
   name=path.name.split(f"__{part}__weekly.parquet")[0]
   if "_step" in name:continue
   w=pd.read_parquet(path)
   if "target_cash" not in w:continue
   match=re.search(r"Q0_(R[01])_seed(\d+)_ensemble",name);arm=match.group(1) if match else ("R0" if "R0" in name else "R1" if "R1" in name else "CONVENTIONAL");seed=int(match.group(2)) if match else None;risky=1-w.target_cash.to_numpy();corr=float(np.corrcoef(w.z_t,risky)[0,1]) if np.std(w.z_t)>1e-15 and np.std(risky)>1e-15 else None
   row={"strategy":name,"arm":arm,"seed":seed,"partition":part,"weekly_decisions":len(w),"turnover_mean":float(w.turnover.mean()),"turnover_total":float(w.turnover.sum()),"cost_mean":float(w.cost_fraction.mean()),"cost_total":float(w.cost_fraction.sum()),"cash_mean":float(w.target_cash.mean()),"risky_mean":float(risky.mean()),"VUSTX_mean":float(w.target_VUSTX.mean()),"target_hhi_mean":float(np.square(w[[f"target_{s}" for s in SLEEVES]].to_numpy()).sum(axis=1).mean()),"corr_z_risky":corr}
   for s in SLEEVES[:-1]:row[f"mean_{s}"]=float(w[f"target_{s}"].mean())
   rows.append(row)
 return pd.DataFrame(rows)

def figures():
 folder=OUT/"publication/figures";folder.mkdir(parents=True,exist_ok=True);plt.rcParams.update({"figure.dpi":150,"savefig.dpi":300,"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.2})
 for part in ("validation","test"):
  fig,ax=plt.subplots(figsize=(9,4))
  for arm,color in (("R0","#0072B2"),("R1","#D55E00")):
   paths=[np.cumprod(1+daily(f"Q0_{arm}_seed{s}_ensemble",part).net_return.to_numpy()) for s in SEEDS];x=np.asarray(paths);dates=pd.to_datetime(daily(f"Q0_{arm}_seed11_ensemble",part).date);ax.plot(dates,x.mean(0),label=f"{arm} seed mean",color=color);ax.fill_between(dates,x.min(0),x.max(0),color=color,alpha=.15)
  for name,color in (("C0_S1_pair","#666666"),("C1_S1_U1","#009E73")):
   d=daily(name,part);ax.plot(pd.to_datetime(d.date),np.cumprod(1+d.net_return),label=name,color=color,lw=1)
  ax.set(title=f"Cumulative net wealth: {part}",ylabel="Wealth",xlabel="Date");ax.legend();fig.tight_layout();fig.savefig(folder/f"wealth_{part}.png",bbox_inches="tight");plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,4))
 for name,color in (("Q0_R0_cross_seed_policy_ensemble","#0072B2"),("Q0_R1_cross_seed_policy_ensemble","#D55E00"),("C0_S1_pair","#666666"),("C1_S1_U1","#009E73")):
  d=daily(name,"test");wealth=np.cumprod(1+d.net_return.to_numpy());drawdown=wealth/np.maximum.accumulate(np.r_[1.,wealth])[1:]-1;ax.plot(pd.to_datetime(d.date),drawdown,label=name,color=color,lw=1)
 ax.set(title="Test-period drawdowns",ylabel="Drawdown",xlabel="Date");ax.legend();fig.tight_layout();fig.savefig(folder/"drawdown_test.png",bbox_inches="tight");plt.close(fig)

def crossfoot(summary,checkpoint):
 rows=[]
 for table,frame in (("portfolio_summary",summary),("checkpoint_level_results",checkpoint)):
  for _,r in frame.iterrows():
   if table=="checkpoint_level_results":name=f"Q0_{r.arm}_seed{int(r.seed)}_step{int(r.checkpoint)}"
   elif r.strategy=="Q0":name=f"Q0_{r.arm}_seed{int(r.seed)}_ensemble" if pd.notna(r.seed) else f"Q0_{r.arm}_cross_seed_policy_ensemble"
   else:name=r.strategy
   calc=metrics(daily(name,r.partition),weekly(name,r.partition));errors=[abs(float(r[k])-float(calc[k])) for k in METRIC_NAMES if k in r and pd.notna(r[k]) and calc[k] is not None];rows.append({"table":table,"strategy_path":name,"partition":r.partition,"max_abs_error":max(errors,default=0.)})
 audit=pd.DataFrame(rows);maximum=float(audit.max_abs_error.max());audit.to_csv(OUT/"crossfoot_audit.csv",index=False)
 if maximum>1e-10:raise RuntimeError(f"reported-value cross-foot failed: {maximum}")
 return maximum

def report(tests):
 validation=tests["validation"];test=tests["test"];r=test["R1_minus_R0"];c=test["C1_minus_C0"];rc=test["R1_minus_C1"];dd=test["relative_regime_information_effect"]
 text=f"""# Final methodology run report

Status: **COMPLETE**. The definitive pipeline refitted Stage 1 and the behavior-cloning teacher on 1991-2013 only, trained ten new Q0 jobs from scratch across five paired seeds (1,000,000 total gradient updates), evaluated the fixed checkpoint ensemble on validation and test, and retained every seed and checkpoint.

## Sample boundaries

Training is 1991-01-01 through 2013-12-31, validation is 2014-01-01 through 2018-12-31, and test is 2019-01-01 through 2025-12-31. The test is temporally out of sample relative to fitting but was inspected in an earlier checkpoint-only evaluation, so it is not described as pristine or first confirmatory.

## Validation-period comparison estimates

- C1 minus matched C0 Sharpe: {validation['C1_minus_C0']['estimate']:.4f}.
- R1 minus R0 paired-seed mean Sharpe: {validation['R1_minus_R0']['estimate']:.4f}.
- R1 minus C1 seed-average Sharpe: {validation['R1_minus_C1']['estimate']:.4f}.
- Relative regime-information effect: {validation['relative_regime_information_effect']['estimate']:.4f}.

These validation estimates are descriptive because this period previously selected the frozen methodology; they did not trigger further adjustment in this run.

## Four test-period comparisons

- C1 minus matched C0 Sharpe: {c['estimate']:.4f}, 95% CI [{c['ci95'][0]:.4f}, {c['ci95'][1]:.4f}], p={c['centered_null_p']:.4f}.
- R1 minus R0 mean paired-seed Sharpe: {r['estimate']:.4f}, 95% CI [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}], p={r['centered_null_p']:.4f}; five seed estimates {', '.join(f'{x:.4f}' for x in r['individual_seed_estimates'])}; seed dispersion {r['seed_dispersion_std']:.4f}; favorable seeds {r['favorable_seeds']}/5.
- R1 minus C1 seed-average Sharpe: {rc['estimate']:.4f}, 95% CI [{rc['ci95'][0]:.4f}, {rc['ci95'][1]:.4f}], p={rc['centered_null_p']:.4f}.
- Relative regime-information effect: {dd['estimate']:.4f}, 95% CI [{dd['ci95'][0]:.4f}, {dd['ci95'][1]:.4f}], p={dd['centered_null_p']:.4f}. This is a contrast of performance differences, not causal difference-in-differences identification.

Confidence intervals containing zero are not evidence of equivalence. R1-R0 measures incremental value relative to the common B observation, not unique information conditional on every raw Stage-1 input. A high z is a causal high-variance-event probability, not an observed regime or automatic sell signal.

The cross-seed policy ensemble is reported only as a descriptive portfolio and is not an additional inference unit; inference uses the five paired R0/R1 seeds.

All daily and weekly paths, checkpoint and seed results, conventional and published benchmarks, bootstrap evidence, annual metrics, Stage-1 diagnostics, allocations, costs, exposures, and manifests are stored under `outputs/final_methodology_run/`.
""";atomic_text(DOC,text)

def run_analysis(stage1,data):
 summary=pd.read_csv(OUT/"portfolio_summary.csv");checkpoint=pd.read_csv(OUT/"checkpoint_level_results.csv");tests={};bench={}
 for part in ("validation","test"):tests[part],bench[part]=inference(part)
 atomic_json(OUT/"four_comparison_statistical_tests.json",tests);atomic_json(OUT/"benchmark_statistical_tests.json",bench)
 four=[]
 for part,items in tests.items():
  for name,v in items.items():four.append({"partition":part,"comparison":name,"estimate":v["estimate"],"centered_null_p":v["centered_null_p"],"ci_low":v["ci95"][0],"ci_high":v["ci95"][1]})
 four=pd.DataFrame(four);four.to_csv(OUT/"four_comparison_summary.csv",index=False);paired=[]
 for part in ("validation","test"):
  values=tests[part]["R1_minus_R0"]["individual_seed_estimates"]
  for seed,value in zip(SEEDS,values):paired.append({"partition":part,"seed":seed,"contrast":"R1_minus_R0","estimate":value,"favorable_R1":bool(value>0)})
 pd.DataFrame(paired).to_csv(OUT/"paired_seed_R1_minus_R0.csv",index=False);contrasts=metric_contrasts();contrasts.to_csv(OUT/"four_comparison_metrics.csv",index=False);annual=annual_results();annual.to_csv(OUT/"annual_results.csv",index=False);alloc=allocation_diagnostics();alloc.to_csv(OUT/"allocation_diagnostics.csv",index=False);stage1_diagnostics(stage1,data);maximum=crossfoot(summary,checkpoint);figures();report(tests)
 pub=OUT/"publication/tables";pub.mkdir(parents=True,exist_ok=True);summary.to_csv(pub/"portfolio_summary.csv",index=False);four.to_csv(pub/"four_comparisons.csv",index=False);contrasts.to_csv(pub/"four_comparison_metrics.csv",index=False);annual.to_csv(pub/"annual_results.csv",index=False);alloc.to_csv(pub/"allocation_diagnostics.csv",index=False)
 evidence="# Claim to artifact evidence map\n\n| Claim or exhibit | Machine-readable source |\n|---|---|\n| Four principal Sharpe comparisons | `four_comparison_statistical_tests.json`; `four_comparison_summary.csv` |\n| Secondary-metric contrasts | `four_comparison_metrics.csv` |\n| Portfolio performance | `portfolio_summary.csv`; daily and weekly files under `paths/` |\n| Five paired R1-R0 seed effects | `paired_seed_R1_minus_R0.csv`; `four_comparison_statistical_tests.json` |\n| Seed and checkpoint stability | `seed_level_results.csv`; `checkpoint_level_results.csv`; `annual_results.csv` |\n| Stage-1 fit and serialization | `stage1/stage1_complete.json`; `stage1/stage1_serialization_test.json`; Stage-1 diagnostic files |\n| Conventional training quantities | `conventional_training_covariances.json` |\n| Data and timing | `data_provenance.json`; `leakage_audit.json` |\n| Allocations and mechanism | `allocation_diagnostics.csv`; weekly target paths |\n| Benchmark inference | `benchmark_statistical_tests.json` |\n| Numerical cross-foot | `crossfoot_audit.csv` |\n";atomic_text(OUT/"claim_to_artifact_evidence_map.md",evidence);atomic_json(OUT/"analysis_complete.json",{"schema":"final_methodology_analysis/v1","status":"COMPLETE","primary_metric":"annualized RF-excess Sharpe","bootstrap_draws":10000,"crossfoot_max_abs_error":maximum,"specification_changed":False})
