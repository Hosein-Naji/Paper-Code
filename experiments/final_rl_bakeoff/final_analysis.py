"""User-run learned-policy evaluation, diagnostics, inference, and final reporting."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.final_rl_bakeoff.core import OUT, action_to_effective, atomic_json, digest, effective_to_action, ensemble_actions, validate_registry
from experiments.final_rl_bakeoff.rl_runtime import evaluate, load_actor, metrics

RESULTS = OUT / "final_results"


def completed_run(root, config_id, seed):
    run=root/f"{config_id}__seed{seed}";meta=json.loads((run/"run_complete.json").read_text(encoding="utf-8"))
    if meta["status"]!="complete" or any(not (run/n).is_file() or digest(run/n)!=h for n,h in meta["files"].items()):
        raise ValueError(f"run integrity failure {run.name}")
    return run


def actor_functions(panel, run, seed):
    return [load_actor(panel,torch.load(run/f"actor_step_{step:06d}.pt",map_location="cpu",weights_only=True),seed+step)[1]
            for step in (80000,90000,100000)]


def stationary_indices(n,draws,mean_block,seed):
    rng=np.random.default_rng(seed);idx=np.empty((draws,n),int);idx[:,0]=rng.integers(0,n,draws);p=1/mean_block
    for t in range(1,n):
        restart=rng.random(draws)<p;idx[:,t]=np.where(restart,rng.integers(0,n,draws),(idx[:,t-1]+1)%n)
    return idx


def weekly_sharpe(x):
    return x.mean(axis=-1)/x.std(axis=-1,ddof=1)*np.sqrt(52)


def infer(paths, finalists, seeds):
    output={}
    for j,q in enumerate(finalists):
        pairs=[]
        for seed in seeds:
            a=paths[(q,"R1",seed)].copy();b=paths[(q,"R0",seed)].copy()
            wa=a.groupby("decision_row").apply(lambda g:(1+g.net_return).prod()-1,include_groups=False)
            wb=b.groupby("decision_row").apply(lambda g:(1+g.net_return).prod()-1,include_groups=False)
            wrf=a.groupby("decision_row").apply(lambda g:(1+g.risk_free_return).prod()-1,include_groups=False)
            pairs.append((wa.to_numpy()-wrf.to_numpy(),wb.to_numpy()-wrf.to_numpy()))
        n=min(len(x[0]) for x in pairs);idx=stationary_indices(n,5000,4,20260905+j)
        diffs=np.column_stack([weekly_sharpe(a[:n][idx])-weekly_sharpe(b[:n][idx]) for a,b in pairs]).mean(axis=1)
        points=[float(weekly_sharpe(a[:n][None,:])[0]-weekly_sharpe(b[:n][None,:])[0]) for a,b in pairs]
        p=float(min(1,2*min((diffs<=0).mean(),(diffs>=0).mean())))
        output[q]={"paired_seed_differences":points,"mean_difference":float(np.mean(points)),"favorable_seeds":int(np.sum(np.asarray(points)>0)),
                   "ci95":[float(np.quantile(diffs,.025)),float(np.quantile(diffs,.975))],"raw_p":p,"draws":5000,"mean_block_weeks":4}
    order=sorted(output,key=lambda q:output[q]["raw_p"]);m=len(order)
    running=0
    for rank,q in enumerate(order):
        adjusted=min(1,output[q]["raw_p"]*(m-rank));running=max(running,adjusted);output[q]["holm_p"]=running
        x=output[q];output[q]["evidence_label"]=("ROBUST" if x["mean_difference"]>0 and x["favorable_seeds"]==3 and x["ci95"][0]>0 else
            "SUGGESTIVE" if x["mean_difference"]>0 and x["favorable_seeds"]>=2 else
            "HARMFUL" if x["mean_difference"]<0 and x["favorable_seeds"]<=1 else "NO EVIDENCE")
    atomic_json(RESULTS/"statistical_tests.json",output);return output


def scaled_path_metric(daily, factor):
    d=daily.copy();d["net_return"]=d.risk_free_return+factor*(d.net_return-d.risk_free_return)
    # Dummy weekly frame provides required allocation columns for metric function.
    rows=[]
    for _,g in d.groupby("decision_row"):
        rows.append({"turnover":0.,"cash_weight":np.nan,"effective_weight_VUSTX":np.nan,**{f"effective_weight_x{i}":np.nan for i in range(13)}})
    r=d.net_return.to_numpy();rf=d.risk_free_return.to_numpy();ex=r-rf;years=len(r)/252;wealth=np.exp(np.log1p(r).cumsum());peak=np.maximum.accumulate(np.r_[1.,wealth])[1:];dd=wealth/peak-1;q=np.quantile(ex,.05)
    return {"factor":factor,"sharpe":float(ex.mean()/ex.std(ddof=1)*np.sqrt(252)),"volatility":float(r.std(ddof=1)*np.sqrt(252)),
            "cagr":float(np.exp(np.log1p(r).sum()/years)-1),"cvar95":float(ex[ex<=q].mean()),"maximum_drawdown":float(dd.min())}


def run_final_analysis(panel):
    registry=validate_registry();lock=json.loads((OUT/"finalists_lock.json").read_text(encoding="utf-8"));finalists=lock["selected_ids"]
    if (lock["status"]!="LOCKED_FROM_R0_ONLY" or not finalists
            or lock.get("config_registry_sha256")!=digest(OUT/"config_registry.json")
            or lock.get("selection_rule_sha256")!=digest(OUT/"selection_rule.json")
            or lock.get("r0_selection_summary_sha256")!=digest(OUT/"r0_selection_summary.csv")):
        raise ValueError("finalists lock is missing, stale, or not R0-only")
    RESULTS.mkdir(parents=True,exist_ok=True);summary_rows=[];paths={};weeklies={};checkpoint_rows=[]
    for q in finalists:
        for treatment,root in (("R0",OUT/"runs_r0"),("R1",OUT/"runs_r1")):
            for seed in registry["seeds"]:
                run=completed_run(root,q,seed);metric=json.loads((run/"ensemble_metric.json").read_text(encoding="utf-8"));summary_rows.append(metric)
                paths[(q,treatment,seed)]=pd.read_parquet(run/"ensemble_daily.parquet")
                weeklies[(q,treatment,seed)]=pd.read_parquet(run/"ensemble_weekly.parquet")
                if pd.to_datetime(paths[(q,treatment,seed)].date).max()>pd.Timestamp("2018-12-31") or pd.to_datetime(weeklies[(q,treatment,seed)].execution_date).max()>pd.Timestamp("2018-12-31"):
                    raise ValueError("post-2018 learned-policy output rejected")
                cp=pd.read_csv(run/"checkpoint_metrics.csv");cp.insert(0,"seed",seed);cp.insert(0,"treatment",treatment);cp.insert(0,"config_id",q)
                checkpoint_rows.extend(cp.to_dict("records"))
    for q in registry["config_order"]:
        if q in finalists: continue
        for seed in registry["seeds"]:
            cp=pd.read_csv(OUT/"runs_r0"/f"{q}__seed{seed}"/"checkpoint_metrics.csv");cp.insert(0,"seed",seed);cp.insert(0,"treatment","R0");cp.insert(0,"config_id",q)
            checkpoint_rows.extend(cp.to_dict("records"))
    summary=pd.DataFrame(summary_rows);benchmark=json.loads((OUT/"benchmark_lock.json").read_text(encoding="utf-8"))
    for b in benchmark["enhanced_and_common_benchmarks"]:
        summary_rows.append({"schema":"locked_benchmark","config_id":b["benchmark_id"],"treatment":"BENCHMARK","seed":np.nan,
                             "risk_free_excess_sharpe":b.get("rf_excess_sharpe"),"cagr":b.get("cagr"),"annualized_volatility":b.get("annualized_volatility"),
                             "maximum_drawdown":b.get("maximum_drawdown"),"cvar95":b.get("cvar_5pct_daily"),"annualized_turnover":b.get("annualized_turnover"),
                             "transaction_costs":b.get("total_transaction_cost_fraction"),"mean_cash":b.get("average_cash_exposure"),
                             "mean_risky_exposure":b.get("average_risky_exposure")})
    pd.DataFrame(summary_rows).to_csv(RESULTS/"portfolio_summary.csv",index=False)
    contrasts=[]
    numeric=["risk_free_excess_sharpe","sortino","cagr","annualized_mean_excess_return","annualized_volatility","cvar95","maximum_drawdown","calmar","annualized_turnover","transaction_costs","mean_risky_exposure","mean_cash","weight_hhi","mean_vustx"]
    for q in finalists:
        for seed in registry["seeds"]:
            r1=summary[(summary.config_id==q)&(summary.treatment=="R1")&(summary.seed==seed)].iloc[0]
            r0=summary[(summary.config_id==q)&(summary.treatment=="R0")&(summary.seed==seed)].iloc[0]
            contrasts.append({"config_id":q,"seed":seed,**{f"delta_{c}":float(r1[c]-r0[c]) for c in numeric}})
    pd.DataFrame(contrasts).to_csv(RESULTS/"r1_minus_r0.csv",index=False)
    tests=infer(paths,finalists,registry["seeds"])

    year_rows=[]
    for (config_id,treatment,seed),daily in paths.items():
        d=daily.copy();d["date"]=pd.to_datetime(d.date);d["year"]=d.date.dt.year
        for year,g in d.groupby("year"):
            r=g.net_return.to_numpy();rf=g.risk_free_return.to_numpy();ex=r-rf;q05=np.quantile(ex,.05)
            wealth=np.exp(np.log1p(r).cumsum());peak=np.maximum.accumulate(np.r_[1.,wealth])[1:]
            year_rows.append({"config_id":config_id,"treatment":treatment,"seed":seed,"year":int(year),"observations":len(g),
                              "risk_free_excess_sharpe":float(ex.mean()/ex.std(ddof=1)*np.sqrt(252)),"net_return":float(np.prod(1+r)-1),
                              "cvar95":float(ex[ex<=q05].mean()),"maximum_drawdown":float((wealth/peak-1).min())})
    pd.DataFrame(year_rows).to_csv(RESULTS/"year_seed_results.csv",index=False)
    pd.DataFrame(checkpoint_rows).to_csv(RESULTS/"checkpoint_level_results.csv",index=False)

    ablations=[];decomp=[];cross_seed=[];regime_rows=[]
    z_index=17+panel["F"].shape[1];validation_ids=panel["validation_ids"]
    block_order=np.arange(len(validation_ids));blocks=[block_order[i:i+8] for i in range(0,len(block_order),8)]
    rng=np.random.default_rng(20260905);perm=rng.permutation(len(blocks));shuffled=np.concatenate([blocks[i] for i in perm])
    shuffled_z=panel["z"][validation_ids[shuffled],0]
    for q in finalists:
        seed_functions={}
        for seed in registry["seeds"]:
            r1run=OUT/"runs_r1"/f"{q}__seed{seed}";r0run=OUT/"runs_r0"/f"{q}__seed{seed}"
            r1f=actor_functions(panel,r1run,seed);r0f=actor_functions(panel,r0run,seed);seed_functions[("R1",seed)]=r1f;seed_functions[("R0",seed)]=r0f
            for variant in ("actual","training_mean","lagged_one_week","block_shuffled"):
                def fn(obs,env,variant=variant,r1f=r1f):
                    x=obs.copy();pos=env.offset+env.ptr
                    if variant=="training_mean":x[z_index]=0
                    elif variant=="lagged_one_week":x[z_index]=panel["z"][validation_ids[pos]-1,0]
                    elif variant=="block_shuffled":x[z_index]=shuffled_z[pos]
                    return ensemble_actions([f(x) for f in r1f])
                d,w=evaluate(panel,q,"R1",fn);ablations.append({"config_id":q,"seed":seed,"variant":variant,
                    "distribution_shift_warning":variant!="actual",**metrics(d,w)})
            actual_w=weeklies[(q,"R1",seed)].copy();actual_d=paths[(q,"R1",seed)].copy()
            zvals=panel["z_raw"][validation_ids[:len(actual_w)]];actual_w["z_t"]=zvals
            weekly_net=actual_d.groupby("decision_row").apply(lambda g:(1+g.net_return).prod()-1,include_groups=False).to_numpy()
            cutoff=float(np.median(zvals));low=zvals<=cutoff;high=zvals>cutoff
            regime_rows.append({"config_id":q,"seed":seed,"corr_z_exposure":float(np.corrcoef(zvals,actual_w.exposure)[0,1]),
                "corr_z_vustx":float(np.corrcoef(zvals,actual_w.effective_weight_VUSTX)[0,1]),"corr_z_cash":float(np.corrcoef(zvals,actual_w.cash_weight)[0,1]),
                "low_state_mean_exposure":float(actual_w.exposure[low].mean()),"high_state_mean_exposure":float(actual_w.exposure[high].mean()),
                "low_state_mean_vustx":float(actual_w.effective_weight_VUSTX[low].mean()),"high_state_mean_vustx":float(actual_w.effective_weight_VUSTX[high].mean()),
                "low_state_mean_weekly_return":float(weekly_net[low].mean()),"high_state_mean_weekly_return":float(weekly_net[high].mean())})
            def hybrid(which):
                def fn(obs,env):
                    r1=ensemble_actions([f(obs) for f in r1f]);x0=obs.copy();x0[z_index]=0;r0=ensemble_actions([f(x0) for f in r0f])
                    a1,a0=action_to_effective(r1),action_to_effective(r0)
                    if which=="R1_exposure_R0_composition": return np.r_[r0[:13],r1[13]]
                    if which=="R0_exposure_R1_composition": return np.r_[r1[:13],r0[13]]
                    if which=="R0_exposure_R1_vustx_R0_industries":
                        industries=r0[:12]/max(r0[:12].sum(),1e-12)*(1-r1[12]);return np.r_[industries,r1[12],r0[13]]
                    if which=="R0_exposure_R0_vustx_R1_industries":
                        industries=r1[:12]/max(r1[:12].sum(),1e-12)*(1-r0[12]);return np.r_[industries,r0[12],r0[13]]
                    raise ValueError(which)
                return fn
            for which in ("R1_exposure_R0_composition","R0_exposure_R1_composition",
                          "R0_exposure_R1_vustx_R0_industries","R0_exposure_R0_vustx_R1_industries"):
                d,w=evaluate(panel,q,"R1",hybrid(which));decomp.append({"config_id":q,"seed":seed,"hybrid":which,**metrics(d,w)})
        for treatment in ("R0","R1"):
            def cross(obs,env,treatment=treatment):
                x=obs.copy()
                if treatment=="R0":x[z_index]=0
                return ensemble_actions([f(x) for seed in registry["seeds"] for f in seed_functions[(treatment,seed)]])
            d,w=evaluate(panel,q,treatment,cross);cross_seed.append({"config_id":q,"treatment":treatment,"descriptive_only":True,**metrics(d,w)})
    pd.DataFrame(ablations).to_csv(RESULTS/"regime_input_ablations.csv",index=False)
    pd.DataFrame(decomp).to_csv(RESULTS/"exposure_composition_decomposition.csv",index=False)
    pd.DataFrame(cross_seed).to_csv(RESULTS/"cross_seed_policy_ensemble.csv",index=False)
    pd.DataFrame(regime_rows).to_csv(RESULTS/"regime_action_and_state_diagnostics.csv",index=False)

    trajectories=[]
    for q in registry["config_order"]:
        for seed in registry["seeds"]:
            p=OUT/"runs_r0"/f"{q}__seed{seed}"/"training_trajectory.csv";x=pd.read_csv(p);x.insert(0,"seed",seed);x.insert(0,"config_id",q);x.insert(0,"treatment","R0");trajectories.append(x)
    for q in finalists:
        for seed in registry["seeds"]:
            p=OUT/"runs_r1"/f"{q}__seed{seed}"/"training_trajectory.csv";x=pd.read_csv(p);x.insert(0,"seed",seed);x.insert(0,"config_id",q);x.insert(0,"treatment","R1");trajectories.append(x)
    pd.concat(trajectories,ignore_index=True).to_csv(RESULTS/"reward_alpha_entropy_q_trajectories.csv",index=False)
    pd.concat([w.assign(config_id=q,treatment=t,seed=s) for (q,t,s),w in weeklies.items()]).to_csv(RESULTS/"reward_component_diagnostics.csv",index=False)

    matched=[]
    for q in finalists:
        for seed in registry["seeds"]:
            r0=paths[(q,"R0",seed)];m0=summary[(summary.config_id==q)&(summary.treatment=="R0")&(summary.seed==seed)].iloc[0];m1=summary[(summary.config_id==q)&(summary.treatment=="R1")&(summary.seed==seed)].iloc[0]
            for kind,factor in (("exposure_matched",float(m1.mean_risky_exposure/max(m0.mean_risky_exposure,1e-12))),
                                ("volatility_matched",float(m1.annualized_volatility/max(m0.annualized_volatility,1e-12)))):
                matched.append({"config_id":q,"seed":seed,"diagnostic":kind,"not_primary_benchmark":True,**scaled_path_metric(r0,factor)})
    pd.DataFrame(matched).to_csv(RESULTS/"matched_diagnostics.csv",index=False)
    matched_frame=pd.DataFrame(matched)

    r0all=pd.DataFrame([json.loads((OUT/"runs_r0"/f"{q}__seed{s}"/"ensemble_metric.json").read_text(encoding="utf-8")) for q in registry["config_order"] for s in registry["seeds"]])
    means=r0all.groupby("config_id")[["risk_free_excess_sharpe","cagr","cvar95","mean_cash","cash_above_90pct_week_fraction"]].mean()
    q0,q1,q2,q3,q4=[means.loc[q] for q in registry["config_order"]]
    seed_dispersion=r0all.groupby("config_id").risk_free_excess_sharpe.std()
    cp_frame=pd.DataFrame(checkpoint_rows)
    checkpoint_dispersion=cp_frame[cp_frame.treatment=="R0"].groupby(["config_id","seed"]).risk_free_excess_sharpe.std().groupby("config_id").mean()
    benchmark_frame=pd.DataFrame(benchmark["enhanced_and_common_benchmarks"])
    eligible_benchmarks=benchmark_frame[pd.to_numeric(benchmark_frame.rf_excess_sharpe,errors="coerce").notna()].copy()
    eligible_benchmarks["rf_excess_sharpe"]=pd.to_numeric(eligible_benchmarks.rf_excess_sharpe)
    best_benchmark=eligible_benchmarks.loc[eligible_benchmarks.rf_excess_sharpe.idxmax()]
    decomposition_frame=pd.DataFrame(decomp)
    lines=["# Final controlled RL bake-off report","",f"Finalists selected from R0 only: **{', '.join(finalists)}**.","",
           "## R0 screen answers","",
           f"- Removing the symmetric quadratic penalty changed mean Sharpe by {q1.risk_free_excess_sharpe-q0.risk_free_excess_sharpe:+.4f} and mean cash by {q1.mean_cash-q0.mean_cash:+.2%} (Q1 minus Q0).",
           f"- HP1 changed mean Sharpe by {q2.risk_free_excess_sharpe-q1.risk_free_excess_sharpe:+.4f} (Q2 minus Q1). Seed Sharpe dispersion changed from {seed_dispersion['Q1_LOG']:.4f} to {seed_dispersion['Q2_LOG_CALIBRATED']:.4f}, and mean within-seed checkpoint dispersion changed from {checkpoint_dispersion['Q1_LOG']:.4f} to {checkpoint_dispersion['Q2_LOG_CALIBRATED']:.4f}.",
           f"- Compact features changed mean Sharpe by {q3.risk_free_excess_sharpe-q2.risk_free_excess_sharpe:+.4f} (Q3 minus Q2).",
           f"- The tail reward changed mean CVaR95 by {q4.cvar95-q3.cvar95:+.6f} and mean cash by {q4.mean_cash-q3.mean_cash:+.2%} (Q4 minus Q3); its cash-collapse fraction is {q4.cash_above_90pct_week_fraction:.2%}.","",
           "## Primary same-configuration R1 minus R0 tests",""]
    for q in finalists:
        t=tests[q];lines.append(f"- **{q}: {t['evidence_label']}**; paired weekly Sharpe difference {t['mean_difference']:+.4f}, {t['favorable_seeds']}/3 favorable seeds, 95% CI [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}], Holm p={t['holm_p']:.4f}.")
        r1mean=float(summary[(summary.config_id==q)&(summary.treatment=="R1")].risk_free_excess_sharpe.mean())
        dg=decomposition_frame[decomposition_frame.config_id==q].groupby("hybrid").risk_free_excess_sharpe.mean()
        r0mean=float(summary[(summary.config_id==q)&(summary.treatment=="R0")].risk_free_excess_sharpe.mean())
        component_effects={"exposure timing":float(dg.get("R1_exposure_R0_composition",np.nan))-r0mean,
                           "VUSTX allocation":float(dg.get("R0_exposure_R1_vustx_R0_industries",np.nan))-r0mean,
                           "cross-industry composition":float(dg.get("R0_exposure_R0_vustx_R1_industries",np.nan))-r0mean}
        dominant=max(component_effects,key=lambda k:abs(component_effects[k]))
        comparison="exceeds" if r1mean>float(best_benchmark.rf_excess_sharpe) else "does not exceed"
        r1cvar=float(summary[(summary.config_id==q)&(summary.treatment=="R1")].cvar95.mean())
        matched_cvar=matched_frame[matched_frame.config_id==q].groupby("diagnostic").cvar95.mean()
        tail_statement="survives both exposure and volatility matching" if all(r1cvar>float(v) for v in matched_cvar) else "does not dominate both exposure- and volatility-matched R0 diagnostics"
        lines.append(f"  The largest single-component hybrid effect is **{dominant}** ({component_effects[dominant]:+.4f} Sharpe versus R0). The R1 tail result {tail_statement}. Mean R1 Sharpe {comparison} the strongest locked benchmark ({best_benchmark.benchmark_id}, {float(best_benchmark.rf_excess_sharpe):.4f}).")
    lines += ["","Validation inference is exploratory because the same 2014-2018 period selects finalists. Three paired seeds provide limited inference. Cross-seed ensembles are descriptive portfolios, not extra inference units.","",
              "Detailed benchmark, ablation, decomposition, cost, exposure, year/checkpoint, and learning-trajectory evidence is stored beside this report. No 2019+ outcome is accessed."]
    report=ROOT/"docs/final_rl_bakeoff_final_report.md";report.write_text("\n".join(lines)+"\n",encoding="utf-8")
    files=[p for p in RESULTS.iterdir() if p.is_file() and p.name!="final_reporting_registry.json"]
    atomic_json(RESULTS/"final_reporting_registry.json",{"schema":"final_bakeoff_reporting_registry/v1","status":"complete",
        "finalists_lock_sha256":digest(OUT/"finalists_lock.json"),"maximum_loaded_date":"2018-12-31","complete_R0_jobs":15,
        "complete_R1_jobs":3*len(finalists),"report":str(report.relative_to(ROOT)).replace("\\","/"),
        "files":{p.name:digest(p) for p in files},"report_sha256":digest(report)})
    print(json.dumps({"status":"final_analysis_complete","finalists":finalists,"report":str(report)},indent=2))
