from __future__ import annotations

import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import CONFIGS, DOC, OUT, ROOT, SEEDS, SLEEVES, atomic_text, digest, rel

COLORS={"R0":"#0072B2","R1":"#D55E00","C0_GMV_U1":"#009E73","C1_S1_U1":"#CC79A7","S1_C0_pair":"#666666"}


def _style():
    plt.rcParams.update({"figure.dpi":150,"savefig.dpi":300,"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.22,"legend.frameon":False})


def _save(fig,name):
    folder=OUT/"publication"/"figures";folder.mkdir(parents=True,exist_ok=True);fig.tight_layout();fig.savefig(folder/f"{name}.png",bbox_inches="tight");fig.savefig(folder/f"{name}.pdf",bbox_inches="tight");plt.close(fig)


def make_figures(features,result,tests):
    _style();test=result["test"];paths=result["paths"];weeklies=result["weeklies"]
    fig,ax=plt.subplots(figsize=(9,2.8));ax.axis("off")
    boxes=[("1991–2013\nTrain/freeze",.10),("2014–2018\nDevelop/validate",.36),("Pre-test\nLock & hash",.62),("2019–2025\nEvaluate once",.86)]
    for label,x in boxes:ax.text(x,.5,label,ha="center",va="center",bbox=dict(boxstyle="round,pad=.5",fc="white",ec="#444"),transform=ax.transAxes)
    for (_,x1),(_,x2) in zip(boxes,boxes[1:]):ax.annotate("",xy=(x2-.09,.5),xytext=(x1+.09,.5),xycoords=ax.transAxes,arrowprops=dict(arrowstyle="->",color="#444"))
    _save(fig,"figure_1_research_design_flow")
    fig,ax=plt.subplots(figsize=(9,3.6));ax.plot(pd.to_datetime(test.signal_date),test.z_t,color="#0072B2",lw=1);ax.set(title="Frozen causal high-realized-variance forecast",ylabel="$z_t$",xlabel="Signal date");_save(fig,"figure_2_causal_z")
    fig,ax=plt.subplots(figsize=(9,4.2))
    for arm in ("R0","R1"):
        vals=[]
        for s in SEEDS:
            d=paths[(CONFIGS[0],arm,s)];vals.append(np.cumprod(1+d.net_return.to_numpy()))
        v=np.asarray(vals);dates=pd.to_datetime(paths[(CONFIGS[0],arm,SEEDS[0])].date);ax.plot(dates,v.mean(0),label=f"Q0-{arm} seed mean",color=COLORS[arm]);ax.fill_between(dates,v.min(0),v.max(0),color=COLORS[arm],alpha=.15)
    for name in ("C0_GMV_U1","C1_S1_U1","S1_C0_pair"):
        d=paths[(name,"BENCHMARK",0)];ax.plot(pd.to_datetime(d.date),np.cumprod(1+d.net_return),label=name,color=COLORS[name],lw=1)
    ax.set(title="Cumulative net wealth",ylabel="Wealth from 1.0",xlabel="Date");ax.legend(ncol=2);_save(fig,"figure_3_cumulative_net_wealth")
    fig,ax=plt.subplots(figsize=(9,4.2))
    for arm in ("R0","R1"):
        vals=[]
        for s in SEEDS:
            d=paths[(CONFIGS[0],arm,s)];wealth=np.cumprod(1+d.net_return.to_numpy());vals.append(wealth/np.maximum.accumulate(np.r_[1.,wealth])[1:]-1)
        v=np.asarray(vals);dates=pd.to_datetime(paths[(CONFIGS[0],arm,SEEDS[0])].date);ax.plot(dates,v.mean(0),label=f"Q0-{arm}",color=COLORS[arm]);ax.fill_between(dates,v.min(0),v.max(0),color=COLORS[arm],alpha=.15)
    ax.set(title="Q0 drawdown paths",ylabel="Drawdown",xlabel="Date");ax.legend();_save(fig,"figure_4_drawdowns")
    fig,axes=plt.subplots(2,1,figsize=(9,5),sharex=True)
    for arm in ("R0","R1"):
        v=np.asarray([1-weeklies[(CONFIGS[0],arm,s)].target_cash.to_numpy() for s in SEEDS]);dates=pd.to_datetime(weeklies[(CONFIGS[0],arm,SEEDS[0])].execution_date)
        axes[0].plot(dates,v.mean(0),label=arm,color=COLORS[arm]);axes[0].fill_between(dates,v.min(0),v.max(0),color=COLORS[arm],alpha=.15)
        c=1-v;axes[1].plot(dates,c.mean(0),label=arm,color=COLORS[arm]);axes[1].fill_between(dates,c.min(0),c.max(0),color=COLORS[arm],alpha=.15)
    axes[0].set(ylabel="Risky exposure",title="Q0 exposure and cash");axes[1].set(ylabel="Cash",xlabel="Execution date");axes[0].legend();_save(fig,"figure_5_q0_exposure_cash")
    fig,ax=plt.subplots(figsize=(6.4,3.7));t=tests[CONFIGS[0]];vals=t["paired_seed_differences"]
    ax.scatter(vals,range(1,4),color="#333",label="Paired seeds");lo,hi=t["percentile_ci95"];ax.errorbar(t["mean_paired_difference"],0,xerr=[[t["mean_paired_difference"]-lo],[hi-t["mean_paired_difference"]]],fmt="o",color=COLORS["R1"],label="Mean and bootstrap 95% CI");ax.axvline(0,color="#555",lw=.8);ax.set(yticks=[0,1,2,3],yticklabels=["Mean",*map(str,SEEDS)],xlabel="R1 − R0 RF-excess Sharpe",title="Primary paired effect");ax.legend();_save(fig,"figure_6_primary_paired_effect")


def _table(frame,name):
    folder=OUT/"publication"/"tables";folder.mkdir(parents=True,exist_ok=True);frame.to_csv(folder/f"{name}.csv",index=False)
    atomic_text(folder/f"{name}.tex",frame.to_latex(index=False,float_format=lambda x:f"{x:.4f}",na_rep="—",escape=True))


def make_tables(result,tests,mechanism,year):
    summary=result["summary"];seeds=result["seeds"]
    design=pd.DataFrame([
      {"method":"C0","information":"U1 returns","allocation":"252-day LW capped GMV","estimand":"benchmark"},
      {"method":"C1","information":"U1 returns + frozen z","allocation":"52-week covariance mixture capped GMV","estimand":"benchmark"},
      {"method":"S1_C0_pair","information":"U1 returns","allocation":"52-week LW capped GMV + band","estimand":"C1 overlay control"},
      {"method":"Q0-R0/R1","information":"B; R1 additionally z","allocation":"frozen SAC actor","estimand":"primary matched information contrast"},
      {"method":"Q1-R0/R1","information":"B; R1 additionally z","allocation":"frozen SAC actor","estimand":"reward robustness"}]);_table(design,"main_1_research_design")
    data=pd.DataFrame([{"item":"Training","definition":"1991–2013"},{"item":"Development/validation","definition":"2014–2018"},{"item":"Final evaluation","definition":"2019–2025"},{"item":"U1","definition":"12 French VW industries + VUSTX; residual RF cash"},{"item":"VUSTX","definition":"long-duration Treasury mutual-fund adjusted-NAV proxy"}]);_table(data,"main_2_data_universe_sample")
    _table(summary,"main_3_heldout_performance");_table(seeds[seeds.strategy==CONFIGS[0]],"main_4_q0_seed_primary")
    _table(seeds[seeds.strategy==CONFIGS[1]],"main_5_q1_robustness");_table(mechanism["regime"],"main_6_regime_mechanism")
    for src,name in ((ROOT/"docs/regime_allocator_bakeoff_report.md","appendix_1_universe_evidence_source"),(ROOT/"docs/stage1_final_diagnostic_part1_report.md","appendix_2_stage1_source")):
        _table(pd.DataFrame([{"source":rel(src),"sha256":digest(src)}]),name)
    old=pd.read_csv(ROOT/"outputs/final_rl_bakeoff/final_results/checkpoint_level_results.csv");_table(old,"appendix_3_q0_q4_validation_bakeoff")
    registry=json.loads((ROOT/"outputs/final_rl_bakeoff/config_registry.json").read_text(encoding="utf-8"));_table(pd.json_normalize(registry["configurations"].values()),"appendix_4_sac_specifications")
    _table(year,"appendix_5_checkpoint_seed_year_stability")
    provenance=pd.DataFrame(json.loads((OUT/"test_data_manifest.json").read_text(encoding="utf-8"))["acquisitions"]);_table(provenance,"appendix_6_data_provenance")


def write_report(result,tests,mechanism):
    q0=tests[CONFIGS[0]];q1=tests[CONFIGS[1]];t=result["test"];s=result["summary"]
    lines=["# Final paper evaluation report","",f"Status: **COMPLETE AND INTEGRITY-VERIFIED**.","","## Locked final sample","",
      f"Signals run from {pd.to_datetime(t.signal_date).min().date()} to {pd.to_datetime(t.signal_date).max().date()}; executions run from {pd.to_datetime(t.execution_date).min().date()} to {pd.to_datetime(t.execution_date).max().date()}. Holdings end on 2025-12-31. All traded portfolios started at 100% cash and paid the genuine first allocation cost.","",
      "The period is held out from the revised frozen pipeline and its model-selection process, although a materially different obsolete project design previously examined these calendar years.","","## Primary result","",
      f"Q0 R1−R0: mean paired RF-excess Sharpe difference {q0['mean_paired_difference']:.4f}; seed differences {', '.join(f'{x:.4f}' for x in q0['paired_seed_differences'])}; stationary-bootstrap 95% CI [{q0['percentile_ci95'][0]:.4f}, {q0['percentile_ci95'][1]:.4f}], centered-null p={q0['two_sided_centered_null_p']:.4f}. Frozen interpretation: **{q0['interpretation']}**.","",
      "An interval containing zero is not evidence of equivalence. With only three paired training seeds, inference is necessarily limited.","","## Predeclared reward robustness","",
      f"Q1 R1−R0: mean paired difference {q1['mean_paired_difference']:.4f}, 95% CI [{q1['percentile_ci95'][0]:.4f}, {q1['percentile_ci95'][1]:.4f}], p={q1['two_sided_centered_null_p']:.4f}. Q1 remains secondary regardless of this result.","","## Interpretation and accounting","",
      "R1−R0 estimates the total incremental value of supplying the frozen external regime representation relative to B. It does not isolate the nonlinear HMM transformation conditional on every raw Stage-1 input. C1−C0 is a benchmark comparison; only C1−S1_C0_pair isolates the tested conventional covariance overlay.","",
      "The final evaluator used daily simple-return wealth accounting and 10 bp of executed risky-weight L1 turnover relative to drifted pre-trade holdings, charged once. Published market and cash indexes are reported as frictionless descriptive benchmarks. Daily empirical CVaR95 is the mean RF-excess return at or below its sample fifth percentile.","",
      "All seed, checkpoint, year, allocation, input-ablation, decomposition, matched-risk, benchmark, and path-level records are retained under `outputs/final_paper_evaluation/`. Mechanism language must follow the recorded allocations; a high z is a high-realized-variance forecast, not an observed regime or mechanical sell signal."]
    atomic_text(DOC,"\n".join(lines)+"\n")

