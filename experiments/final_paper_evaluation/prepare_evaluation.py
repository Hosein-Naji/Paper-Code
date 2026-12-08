from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from .common import (ACK, ARMS, CONFIGS, DEV_END, DOC, LOCK_NAMES, OUT, ROOT, SEEDS, SLEEVES, STEPS,
                     TEST_END, TEST_START, TRAIN_END, atomic_json, atomic_text, digest, rel)


def _file_row(path: Path) -> dict:
    return {"path": rel(path), "sha256": digest(path), "bytes": path.stat().st_size}


def checkpoint_manifest() -> dict:
    rows=[];runs=[]
    for config in CONFIGS:
      for arm in ARMS:
       root=ROOT/"outputs/final_rl_bakeoff"/("runs_r0" if arm=="R0" else "runs_r1")
       for seed in SEEDS:
        run=root/f"{config}__seed{seed}";complete=run/"run_complete.json"
        if not complete.is_file():raise RuntimeError(f"missing completed run: {rel(run)}")
        meta=json.loads(complete.read_text(encoding="utf-8"))
        if meta.get("status")!="complete":raise RuntimeError(f"incomplete frozen run: {rel(run)}")
        runs.append({**_file_row(complete),"config_id":config,"arm":arm,"seed":seed})
        for step in STEPS:
            path=run/f"actor_step_{step:06d}.pt";name=path.name
            if not path.is_file() or meta.get("files",{}).get(name)!=digest(path):raise RuntimeError(f"actor/run manifest mismatch: {rel(path)}")
            rows.append({**_file_row(path),"config_id":config,"arm":arm,"seed":seed,"step":step})
    return {"schema":"final_paper_checkpoint_manifest/v1","status":"FROZEN_EXISTING_ACTORS_ONLY","checkpoint_count":len(rows),
            "configs":list(CONFIGS),"arms":list(ARMS),"paired_seeds":list(SEEDS),"fixed_steps":list(STEPS),"checkpoints":rows,"run_completion_records":runs,
            "selection_prohibition":"No checkpoint or seed may be selected or weighted using 2019-2025 performance."}


def source_manifest() -> dict:
    frozen=[
      ROOT/"outputs/final_rl_bakeoff/config_registry.json",ROOT/"outputs/final_rl_bakeoff/finalists_lock.json",ROOT/"outputs/final_rl_bakeoff/feature_schema.json",
      ROOT/"outputs/final_rl_bakeoff/stage1_signal_weekly.csv",ROOT/"outputs/final_rl_bakeoff/base_feature_block_B.csv",
      ROOT/"outputs/stage1_lock_rl_information_test/raw_feature_block_X.csv",
      ROOT/"outputs/stage1_lock_rl_information_test/stage1_signal_provenance.json",ROOT/"outputs/stage1_lock_rl_information_test/benchmark_lock.json",
      ROOT/"artifacts/four_cell_v2/data/industry_vw_simple_returns.parquet",ROOT/"artifacts/four_cell_v2/data/factors_daily.parquet",
      ROOT/"artifacts/four_cell_v2/data/data_manifest_v1.json",ROOT/"artifacts/regime_allocator_bakeoff/vustx_daily.parquet",
      ROOT/"artifacts/regime_allocator_bakeoff/vustx_manifest.json",ROOT/"data/raw/french/12_Industry_Portfolios_daily_CSV.zip",
      ROOT/"data/raw/french/F-F_Research_Data_Factors_daily_CSV.zip",ROOT/"data/raw/fred/four_cell_v2/VIXCLS.csv",
      ROOT/"data/raw/fred/four_cell_v2/BAA10Y.csv",ROOT/"data/raw/fred/four_cell_v2/T10Y2Y.csv",
      ROOT/"docs/final_rl_bakeoff_preparation_report.md",ROOT/"docs/final_rl_bakeoff_final_report.md",
      ROOT/"docs/stage1_lock_rl_information_test_preparation_report.md",ROOT/"docs/stage1_lock_rl_information_test_results_report.md",
      ROOT/"docs/stage1_final_diagnostic_part1_report.md",ROOT/"docs/c0_c1_validation_report.md",ROOT/"docs/regime_allocator_bakeoff_report.md"]
    frozen.extend(sorted((ROOT/"outputs/final_rl_bakeoff/final_results").glob("*")))
    code=sorted((ROOT/"experiments/final_paper_evaluation").glob("*.py"))
    missing=[str(x) for x in frozen if not x.is_file()]
    if missing:raise RuntimeError(f"missing frozen sources: {missing}")
    external=[ROOT.parent/"RL v8.docx",Path(r"C:\Users\User\Downloads\quantitative_portfolio_reinforcement_learning_methodology_re.md")]
    external.extend([Path(r"C:\Users\User\Desktop\Lit")/name for name in (
      "Asset Allocation Under Multivariate Regime Switching.pdf","Dynamic portfolio optimization across hidden market regimes.pdf",
      "International Asset Allocation With Regime Shifts.pdf","Markov-switching asset allocation - Do profitable strategies exist.pdf",
      "Regime Changes and Financial Markets.pdf","Regime shifts -Implications for dynamic strategies.pdf",
      "Regime-based versus static asset allocation - Letting the data speak.pdf")])
    if any(not p.is_file() for p in external):raise RuntimeError("an external evidence source is missing")
    return {"schema":"final_paper_source_manifest/v1","frozen_files":[_file_row(x) for x in frozen],"evaluation_source_code":[_file_row(x) for x in code],
      "external_evidence_sources":[{"name":p.name,"sha256":digest(p),"bytes":p.stat().st_size,"location_role":"user-supplied source; machine path deliberately omitted"} for p in external],
      "extension_definitions":{
       "industries_and_factors":{"source":"Kenneth R. French Data Library","release":"202606_CRSP","raw_archives_recorded":True,"allowed_through":TEST_END},
       "VUSTX":{"source":"Yahoo chart API","identifier":"VUSTX","field":"adjclose","interpretation":"long-duration Treasury mutual-fund adjusted-NAV total-return proxy","ticker_substitution":False},
       "macro":{"source":"Federal Reserve Bank of St. Louis FRED official CSV","series":["VIXCLS","BAA10Y","T10Y2Y"],"alignment":"past-only forward fill, then one-market-trading-day lag"}},
      "overlap_rule":"Every extended source must reproduce the complete available 1991-2018 frozen overlap at the locked tolerance; failure aborts before policy evaluation.",
      "prohibitions":["no source substitution","no ticker substitution","no unadjusted VUSTX prices","no asset-return imputation","no 2026 outcome"]}


def analysis_plan() -> dict:
    return {"schema":"final_paper_analysis_plan/v1","frozen_before_test_open":True,"test_period":{"start":TEST_START,"end":TEST_END,"attainable_calendar":True},
      "primary_hypothesis":{"configuration":"Q0_CORRECTED_CURRENT","estimand":"arithmetic mean across paired seeds of [weekly RF-excess Sharpe(Q0-R1)-Sharpe(Q0-R0)]",
       "seeds":list(SEEDS),"single_primary_test":True,"multiplicity_adjustment":None},
      "robustness":{"configuration":"Q1_LOG","status":"predeclared secondary regardless of result","same_estimand":True},
      "bootstrap":{"kind":"paired stationary bootstrap","unit":"weekly paired return vectors","identical_blocks_across_strategies_and_seeds":True,
       "expected_block_weeks":4,"draws":10000,"rng_seed":20260906,"interval":"percentile 95%",
       "p_value":"two-sided centered-null; plus-one fraction of centered bootstrap deviations whose absolute magnitude is at least the observed absolute estimate"},
      "interpretation":{"SUPPORTED":"positive primary estimate and 95% interval excludes zero","SUGGESTIVE BUT INCONCLUSIVE":"positive estimate, favorable in at least two seeds, interval includes zero",
       "NO EVIDENCE":"otherwise","ADVERSE":"negative in at least two seeds, especially if interval excludes zero","zero_in_interval":"not evidence of equivalence"},
      "secondary_metrics":["Sortino","CAGR","annualized arithmetic excess return","annualized log excess return","annualized volatility",
       "daily empirical CVaR95 of RF-excess returns, observations at or below the sample fifth percentile","maximum drawdown","Calmar","terminal wealth",
       "annualized risky-weight turnover","total transaction cost","mean risky exposure","mean cash","mean VUSTX allocation","weight HHI","cash-above-90% frequency"],
      "diagnostics":["all seed/checkpoint/year results","training-z-tercile allocations and returns","exposure/composition hybrids","actual/mean/lagged/block-shuffled z action sensitivity",
       "exposure- and volatility-matched return diagnostics","descriptive cross-seed policy ensemble"],
      "publication_exhibits":{"main_tables":["research design and estimands","data/universe/sample","held-out performance","Q0 paired seeds","Q1 robustness","regime mechanisms"],
       "appendix_tables":["U0-to-U1 evidence","Stage-1 evidence","Q0-Q4 validation","SAC specification","checkpoint/seed/year stability","provenance"],
       "main_figures":["research-design flow","causal z","cumulative net wealth","drawdowns","Q0 exposure/cash","paired seed effects and aggregate CI"]},
      "reporting_rules":["Q0 remains primary","Q1 remains secondary","all seeds checkpoints years retained","C1-C0 is not causal",
       "C1-S1_C0_pair isolates the tested covariance overlay","benchmark claims name metric period and uncertainty","three-seed inference is limited"]}


def design_lock(checkpoints, sources, plan) -> dict:
    return {"schema":"final_paper_design_lock/v1","status":"LOCKED_BEFORE_2019_2025_OUTCOME_OPEN","frozen_partitions":{"training":"1991-01-01 through 2013-12-31","development_validation":"2014-01-01 through 2018-12-31","final_evaluation":"2019-01-01 through 2025-12-31"},
      "held_out_language":"The period was examined earlier under a materially different obsolete design, but is held out from this revised frozen pipeline and its new model-selection process; it is not globally unseen.",
      "universe":{"id":"U1","risky_sleeves":list(SLEEVES),"cash":"residual earns observed French daily RF","constraints":"long-only, unlevered; conventional industry caps 20%, VUSTX cap 100%; RL has no sleeve caps"},
      "execution":{"decisions":"weekly using completed information","execution":"first subsequent U1 trading date","primitive":"daily simple returns","initial_condition":"100% cash for every traded strategy",
       "cost":"10 bp times L1 risky-weight turnover versus drifted pre-trade risky holdings, charged once including first allocation","return_imputation":False},
      "stage1":{"id":"S1_F_RVM_U1_h1","model":"two-state diagonal multivariate Student-t HMM","transition":"constant","features":17,"restarts":[11,23,37,47,59],"selected_restart":11,
       "fit_period":"1991-2013 only","state_order":"training responsibility-weighted realized variance ascending","filter":"causal filtered only; no smoothing or recalibration",
       "signal":"z_t = p_t A q; forecast probability of next-week realized variance exceeding frozen training 80th percentile"},
      "conventional":{"C0_GMV_U1":"trailing 252 daily U1 returns, Ledoit-Wolf covariance, capped long-only fully-invested GMV, no band",
       "C1_S1_U1":"trailing 52 completed weekly returns; 0.75 rolling LW + 0.25[(1-z)Sigma_L+z Sigma_H]; frozen training state covariances; capped fully invested; 2% L1 band",
       "S1_C0_pair":"same 52-week and 2% band machinery as C1 without regime covariance; C1 minus pair is the matched overlay diagnostic"},
      "rl":{"primary":"Q0_CORRECTED_CURRENT","robustness":"Q1_LOG","excluded":["Q2","Q3","Q4"],"architecture":[128,128],"actor_lr":3e-4,"critic_lr":3e-4,"temperature_lr":3e-5,
       "batch_size":256,"replay_capacity":105000,"learning_starts":5000,"updates_per_step":1,"tau":.005,"gamma":1.,"automatic_entropy":True,"initial_alpha":.001,"target_entropy":-20,
       "gradient_updates":100000,"early_stopping":False,"validation_checkpoint_selection":False,"ensemble_steps":list(STEPS),"paired_seeds":list(SEEDS),
       "Q0_reward":"sum_d[log(1+r_net)-5/2*r_net^2]","Q1_reward":"sum_d log(1+r_net)","action":"13-risky-sleeve composition simplex plus total risky exposure in [0,1]; residual cash",
       "observation":{"slots":60,"B":17,"reserved_compact_zero":28,"regime":1,"previous_policy":14,"R0_regime":"training mean; zero standardized","R1_regime":"actual causal standardized z"},
       "training_semantics":{"episode_boundary":"52-week time-limit truncation; Bellman bootstrap continues","resets":"paired Uniform(0,1) exposure and Dirichlet(1,...,1) composition; no reset cost",
        "initialization":"common training-only static capped-GMV behavior-cloning teacher at 10% volatility target"},
       "identification":"R1-R0 is total incremental value of supplying external representation relative to B; not pure HMM transformation value conditional on all raw detector inputs"},
      "checkpoint_manifest_sha256":digest(OUT/"checkpoint_manifest.json"),"source_manifest_sha256":digest(OUT/"source_manifest.json"),"analysis_plan_sha256":digest(OUT/"analysis_plan.json"),
      "benchmarks":["C0_GMV_U1","C1_S1_U1","S1_C0_pair","U1 equal weight","weekly 60/40 (12 industries/VUSTX)","French total market Mkt-RF+RF","risk-free cash"],
      "checkpoint_aggregation":"For each policy/date average deterministic 80k/90k/100k effective 14-asset weight vectors, then frozen safe renormalization; equal weights only.",
      "required_outputs":["test_data_manifest.json","checkpoint_verification.json","portfolio_summary.csv","seed_level_results.csv","paired_contrasts.csv","statistical_tests.json","benchmark_results.csv","year_seed_checkpoint_results.csv","regime_allocation_diagnostics.csv","exposure_composition_decomposition.csv","regime_input_ablations.csv","integrity_audit.json","artifact_manifest.json","docs/final_paper_evaluation_report.md"],
      "runtime_prohibition":"Evaluation runtime contains no optimizer, gradient calculation, replay-buffer learning, checkpoint write, selection, fine-tuning, or training entry point.",
      "discrepancy_lock":"Earlier final-bakeoff validation accounting measured turnover against the prior target inside its environment. Governing final evaluation instead uses explicitly required drifted pre-trade holdings for all traded U1 portfolios; checkpoints and selection remain unchanged."}


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"pre_evaluation_seal.json").exists():raise RuntimeError("pre-evaluation seal already exists; refusing to rewrite locked design")
    cp=checkpoint_manifest();atomic_json(OUT/"checkpoint_manifest.json",cp)
    src=source_manifest();atomic_json(OUT/"source_manifest.json",src)
    plan=analysis_plan();atomic_json(OUT/"analysis_plan.json",plan)
    lock=design_lock(cp,src,plan);atomic_json(OUT/"final_design_lock.json",lock)
    seal={"schema":"final_paper_pre_evaluation_seal/v1","status":"SEALED_BEFORE_TEST_OPEN","created_utc":datetime.now(timezone.utc).isoformat(),
          "lock_sha256":{name:digest(OUT/name) for name in LOCK_NAMES},"test_boundary":TEST_START,"acknowledgement_required":ACK,
          "python":sys.version,"platform":platform.platform()}
    atomic_json(OUT/"pre_evaluation_seal.json",seal)
    command=f'py -3.12 experiments/final_paper_evaluation/pipeline.py --execute-evaluation --resume --ack "{ACK}"'
    atomic_text(OUT/"commands.ps1",command+"\n")
    report="# Final paper evaluation: preparation status\n\nStatus: **SEALED; FINAL EVALUATION NOT YET OPENED**.\n\nThe final design, analysis plan, 36 actor checkpoint hashes, frozen source hashes, and evaluation source hashes were committed before access to revised-pipeline 2019–2025 outcomes. The evaluator is inference-only and fails closed on source overlap, integrity, calendar, constraint, or accounting errors.\n\nThe earlier 2019–2025 exercise used a materially different specification. This period is held out from the revised locked pipeline and its model-selection process, not globally unseen by the project.\n\nThe governing final accounting uses drifted pre-trade holdings. This differs from the earlier bake-off environment's prior-target turnover calculation; the discrepancy is locked explicitly and no checkpoint or development result was modified.\n"
    atomic_text(DOC,report)
    return command


if __name__=="__main__":
    print(run())
