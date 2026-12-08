"""Integrity, causality, accounting, and artifact tests for Stage-1 final discovery."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.stage1_final_discovery.run_discovery import HARD_MAX, guard

OUT = ROOT / "outputs" / "stage1_final_discovery"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_tests() -> dict:
    checks: list[dict] = []
    def check(name: str, condition: bool, detail=""):
        checks.append({"name": name, "passed": bool(condition), "detail": str(detail)})
        if not condition:
            raise AssertionError(f"{name}: {detail}")

    required = [
        "preregistration.json", "feature_catalog.csv", "feature_family_ablation.csv",
        "model_grid.csv", "selected_hyperparameters.json", "rolling_origin_detector_metrics.csv",
        "state_quality.csv", "state_economic_characteristics.csv", "restart_stability.csv",
        "forecast_metrics.csv", "forecast_vs_direct_baselines.csv", "reaction_vs_raw_rules.csv",
        "macro_ablation.csv", "state_count_ablation.csv", "global_vs_asset_specific.csv",
        "horizon_comparison.csv", "c0_c1_portfolio_summary.csv", "c1_minus_c0.csv",
        "c1_minus_ablation.csv", "portfolio_bootstrap.json", "cost_sensitivity.csv",
        "exposure_attribution.csv", "yearly_results.csv", "decision_table.csv",
        "final_stage1_lock.json", "experiment_registry.json", "integrity_audit.json",
        "artifact_manifest.json", "run_record.json", "benchmark_summary.csv",
        "direct_validation_baselines.csv", "jump_model_ablation.csv", "break_even_costs.csv",
        "supervised_regime_forecast.csv", "reliability_diagrams.csv",
        "beliefs_risk.parquet", "beliefs_opportunity.parquet", "validation_suite_results.json",
    ]
    check("required_artifacts", all((OUT/x).exists() for x in required), [x for x in required if not (OUT/x).exists()])
    for name in required:
        path = OUT/name
        if path.suffix == ".json": json.loads(path.read_text(encoding="utf-8"))
        elif path.suffix == ".csv": check(f"nonempty_{name}", not pd.read_csv(path).empty)
    check("json_parse", True)

    max_dates=[]; cost_errors=[]
    for daily_path in sorted((OUT/"daily_paths").glob("*.parquet")):
        daily=pd.read_parquet(daily_path); dates=pd.to_datetime(daily.date)
        max_dates.append(dates.max()); check(f"finite_{daily_path.stem}",np.isfinite(daily.select_dtypes('number')).all().all())
        weekly=pd.read_parquet(OUT/"weekly_ledgers"/daily_path.name)
        cost_errors.append(abs(float(daily.cost_dollars.sum()-weekly.cost_dollars.sum())))
    check("all_path_dates_guarded", max(max_dates)<=HARD_MAX,max(max_dates))
    check("cost_reconciliation",max(cost_errors)<1e-10,max(cost_errors))

    for action_path in sorted((OUT/"weekly_actions").glob("*.parquet")):
        a=pd.read_parquet(action_path); targets=a.filter(like="target_")
        check(f"signal_before_execution_{action_path.stem}",(pd.to_datetime(a.signal)<pd.to_datetime(a.execution)).all())
        check(f"long_only_{action_path.stem}",float(targets.min().min())>=-1e-12)
        check(f"simplex_{action_path.stem}",float(targets.sum(axis=1).max())<=1+1e-10)
        check(f"industry_caps_{action_path.stem}",float(targets[[f'target_{c}' for c in ["NoDur","Durbl","Manuf","Enrgy","Chems","BusEq","Telcm","Utils","Shops","Hlth","Money","Other"]]].max().max())<=.2+1e-10)
        check(f"vustx_cap_{action_path.stem}",float(targets.target_VUSTX.max())<=1+1e-10)

    audit=json.loads((OUT/"integrity_audit.json").read_text()); prereg=digest(OUT/"preregistration.json")
    check("preregistration_immutable",audit["preregistration_sha256_at_start"]==prereg)
    check("no_smoothed_actions",audit["smoothed_probabilities_used_for_actions"] is False)
    check("loaded_max_exact",audit["loaded_max_date"]=="2018-12-31")
    source=(ROOT/"experiments/stage1_final_discovery/run_discovery.py").read_text(encoding="utf-8").lower()
    check("no_torch_import","import torch" not in source and "from torch" not in source)
    check("no_post2018_literal","2019-01-01" not in source and "2025-" not in source)

    # Guard must fail closed.
    failed=False
    try: guard(pd.DatetimeIndex(["2019-01-02"]),"known bad")
    except RuntimeError: failed=True
    check("date_guard_fails_closed",failed)

    # No exact collinearity is allowed in the staged common feature blocks.
    diag=pd.read_csv(OUT/"feature_family_diagnostics.csv")
    common=diag[diag.family!="F_OPPORTUNITY_TARGETED"]
    check("common_feature_blocks_nonsingular",np.isfinite(common.condition_number).all() and common.condition_number.max()<1e6,common.condition_number.max())

    portfolio=pd.read_csv(OUT/"c0_c1_portfolio_summary.csv")
    check("all_three_cells",set(portfolio.cell)=={"C0","C1_ABLATED","C1_FULL"})
    check("all_four_pairs",portfolio.pair.nunique()==4)
    boots=json.loads((OUT/"portfolio_bootstrap.json").read_text())
    check("bootstrap_draws",len(boots)==8 and all(x["draws"]>=5000 and x["mean_block_days"]==21 for x in boots))
    check("all_bootstrap_intervals_cross_zero",all(x["ci_low"]<=0<=x["ci_high"] for x in boots))
    check("required_figures",len(list((OUT/"figures").glob("*.png")))>=12)
    lock=json.loads((OUT/"final_stage1_lock.json").read_text())
    check("freeze_consistency",lock["decision"]=="FREEZE_NO_REGIME" and not lock["any_portfolio_pair_passes_point_gates"])

    # Manifest hashes were created before this test overwrites test_results.json; exclude that known mutable file.
    manifest=json.loads((OUT/"artifact_manifest.json").read_text())
    mismatches=[]
    for item in manifest:
        p=ROOT/item["path"]
        if p.name!="test_results.json" and (not p.exists() or digest(p)!=item["sha256"]): mismatches.append(item["path"])
    check("manifest_hashes",not mismatches,mismatches)
    return {"status":"pass","passed":len(checks),"failed":0,"checks":checks}


if __name__ == "__main__":
    try:
        result=run_tests()
    except Exception as exc:
        result={"status":"fail","error":f"{type(exc).__name__}: {exc}"}
        (OUT/"test_results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        raise
    (OUT/"test_results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({"status":result["status"],"passed":result["passed"]},indent=2))
