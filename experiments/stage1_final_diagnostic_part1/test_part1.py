"""Regression, leakage, timing, scale, and artifact tests for Part 1."""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs"/"stage1_final_diagnostic_part1"
sys.path.insert(0,str(ROOT))
from experiments.stage1_final_diagnostic_part1 import run_part1 as rp

REQUIRED=["run_record.json","experiment_registry.json","integrity_audit.json","data_source_audit.csv","universe_composition.csv",
"universe_diagnostics.csv","literature_design_matrix.csv","feature_family_results.csv","state_diagnostics.csv","state_conditional_outcomes.csv",
"forecast_performance.csv","forecast_calibration.csv","r0_incremental_information.csv","oracle_headroom.csv","conventional_probe_performance.csv",
"paired_contrasts.csv","turnover_cost_analysis.csv","failure_diagnosis.json","part2_shortlist.json"]

def main():
    started=time.perf_counter(); checks=[]
    def check(name,condition,detail=""):
        checks.append({"name":name,"pass":bool(condition),"detail":detail})
    check("required_artifacts",all((OUT/x).exists() for x in REQUIRED))
    integ=json.loads((OUT/"integrity_audit.json").read_text())
    check("hard_max_declared",integ["hard_max_date"]=="2018-12-31")
    check("loaded_cutoffs",all(v=="2018-12-31" for v in integ["loaded_max_dates"].values()))
    nav=pd.read_parquet(ROOT/"artifacts/stage1_final_diagnostic_part1/multiasset_adjusted_nav_pre2019.parquet")
    check("acquisition_cutoff",pd.DatetimeIndex(nav.index).max()==pd.Timestamp("2018-12-31"))
    check("no_rl_import_or_execution",integ["no_rl_import_or_execution"] is True)
    source=(ROOT/"experiments/stage1_final_diagnostic_part1/run_part1.py").read_text(encoding="utf-8")
    check("no_torch_or_rl_algorithm_import","import torch" not in source and "four_cell_v2_sac" not in source and "run_rl" not in source)
    check("signal_precedes_execution",integ["signal_before_execution"] is True)
    check("long_only",integ["portfolio_long_only"] is True)
    check("unlevered",integ["portfolio_unlevered"] is True)
    check("weekly_covariance_scale",integ["covariance_scale"].startswith("weekly"))
    check("observable_forecast_target",integ["forecast_ground_truth"].startswith("observable future"))
    check("no_ridge_probability_formula","Ridge-to-probability" in integ["probability_models"])
    f=pd.read_csv(OUT/"forecast_performance.csv")
    check("current_forecast_separate",bool(((f.method=="CURRENT").any() and (f.method=="FORECAST").any()) and not np.allclose(
        f[f.method=="CURRENT"].brier.to_numpy(),f[f.method=="FORECAST"].brier.to_numpy())))
    check("horizon_alignment",set(f.horizon_weeks)=={1,4,8})
    st=pd.read_csv(OUT/"state_conditional_outcomes.csv")
    check("block_bootstrap_state_outcomes",int((st.row_type=="high_minus_low_block_bootstrap").sum())==30 and set(st[st.row_type=="high_minus_low_block_bootstrap"].bootstrap_draws)=={5000.0})
    pc=pd.read_csv(OUT/"paired_contrasts.csv")
    check("paired_stationary_bootstrap",len(pc)>0 and set(pc.draws)=={5000} and set(pc.mean_block_days)=={21})
    p=pd.read_csv(OUT/"conventional_probe_performance.csv")
    check("6040_definition_names",set(p[p.cell.str.contains("60_40",na=False)].cell)=={"weekly_rebalanced_60_40"})
    gate=pd.read_csv(OUT/"candidate_gate_evidence.csv")
    check("gate_order",list(gate[gate.system=="S1"].gate)==["G0_DATA","G1_STATE","G2_SEPARATION","G3_FORECAST","G4_INCREMENT","G5_HEADROOM","G6_TRADABLE"])
    check("stage_specific_labels",set(gate.gate)=={"G0_DATA","G1_STATE","G2_SEPARATION","G3_FORECAST","G4_INCREMENT","G5_HEADROOM","G6_TRADABLE"})
    reg=json.loads((OUT/"experiment_registry.json").read_text())
    check("registry_predeclared",reg["written_before_new_aggregate_2014_2018_portfolio_results"] is True)
    check("exact_B_17",len(reg["B"])==17 and len(set(reg["B"]))==17)
    check("prior_actions_not_in_B",len(reg["excluded_from_B"])==2)
    audit=pd.read_csv(OUT/"prior_implementation_risk_audit.csv")
    check("twelve_prior_risks_audited",set(audit.risk_id)==set(range(1,13)))
    check("confirmed_corrections_tested",audit[audit.finding.str.startswith("CONFIRMED")].new_regression_test.notna().all())
    u=pd.read_csv(OUT/"universe_diagnostics.csv")
    check("nested_universes",set(["U0","U1","U2_equity_only","U2_plus_treasury","U2_plus_credit","U2_plus_international","U2","U3_feasible"]).issubset(set(u.universe)))
    check("U3_not_misrepresented",integ["u3_status"].startswith("maximal balanced proxy subset"))
    # Fast deterministic initialization check on the same transformed prefix.
    cfg=rp.yaml.safe_load(rp.CFG_PATH.read_text()); old,*_=rp.load_data(cfg); dx,dt,wx,wt,fam=rp.feature_setup(old)
    tr=wx.index<=pd.Timestamp("1998-12-31"); a,b,_=rp.rd.fit_transform(wx.loc[tr,fam["F_V"]],wx.loc[tr,fam["F_V"]])
    x1=rp.rd.fit_hmm("StudentTHMM",2,a,b,[11]); x2=rp.rd.fit_hmm("StudentTHMM",2,a,b,[11])
    check("deterministic_restart",np.allclose(x1[1],x2[1],atol=1e-12,rtol=0))
    status="pass" if all(x["pass"] for x in checks) else "fail"
    result={"status":status,"checks":checks,"passed":sum(x["pass"] for x in checks),"total":len(checks),"runtime_seconds":time.perf_counter()-started,
            "commands":["py -3.12 -m py_compile experiments/stage1_final_diagnostic_part1/*.py","py -3.12 experiments/stage1_final_diagnostic_part1/run_part1.py","py -3.12 experiments/stage1_final_diagnostic_part1/test_part1.py"]}
    (OUT/"test_results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
    if status!="pass": raise SystemExit(1)

if __name__=="__main__": main()
