from __future__ import annotations
import argparse, json, shutil
from datetime import datetime, timezone
from pathlib import Path
from .core import *

def read(path,default=None):
    p=OUT/path
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else default

def table(df):
    if df.empty:return 'No completed results in this panel.\n'
    df=df.copy()
    for col in df:
        df[col]=df[col].map(lambda v: 'NA' if v is None or str(v)=='nan' else f'{v:.6g}' if isinstance(v,float) else str(v).replace('|','/').replace('\n',' '))
    cols=list(df.columns)
    return '| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in df.itertuples(index=False,name=None))+'\n'

def csv_table(path,cols=None,filter_fn=None):
    import pandas as pd
    p=OUT/path
    if not p.exists():return 'Pending: '+str(path)+'\n'
    df=pd.read_csv(p)
    if filter_fn:df=filter_fn(df)
    if cols:df=df[[x for x in cols if x in df]]
    return table(df)

def main():
    p=argparse.ArgumentParser();p.add_argument('--export-desktop',action='store_true');args=p.parse_args()
    import pandas as pd
    registry=read('run_registry.json',{'jobs':[]});master=read('master_state.json',{'status':'NOT_STARTED'});jobs=pd.DataFrame(registry['jobs'])
    stamp=datetime.now(timezone.utc).isoformat();old=read('authority/historical_fingerprint_reproduction.json',{});contract=read('signal/signal_contract.json',{})
    newcomplete=jobs.loc[(jobs.cell!='R0') & jobs.status.eq('complete')] if not jobs.empty else jobs
    matrix_finished=len(newcomplete)==15
    hashes=read('authority/historical_hashes_after.json',read('authority/historical_hashes_before.json',{}))
    main=f'''# Paper revision round one report

Report updated {stamp}. Client date: 2 October 2026, Asia/Tehran. Authoritative repository: `{ROOT}`. New source: `experiments/paper_revision_round1/`; new outputs: `outputs/paper_revision_round1_20261002/`. Historical sources, checkpoints, results and manuscript remain preserved.

## 1. Completion and authority

**This is an interim execution report while full SAC training is pending/running unless the ledger below states complete.** Main-controller status: **{master['status']}**. New full SAC jobs completed: **{len(newcomplete)}/15**. Five historical R0 jobs passed the equivalence gate and are reused; no redundant R0 training. No corrected R1/RX treatment claim is made from smoke or historical actors. Full jobs retain 100,000 updates; no shortened result substitutes for this budget.

Historical authority was established by matching all 28 source/input hashes, 665 final artifact hashes and four pre-run seals. Read-only reconstruction reproduces every historical four-week bootstrap estimate, interval and nominal p value exactly. Historical R1−R0 is 0.24682344741001389, CI [0.04770745712610855, 0.46815780652825084], p 0.021597840215978402; historical C1−C0 is −0.01816271086578869. Bootstrap: 10,000 synchronized stationary draws, expected block four ISO weeks, historical seed 20260907. New diagnostics use registered seed 20261002. No later corrected five-seed policy run was found. See `AUTHORITY_AND_NEXT_ROUND.md` and `authority/historical_fingerprint_reproduction.json`.

The exact-title Downloads manuscript SHA differs from the audit Desktop manuscript. Extracted substantive paragraph text, equations and tables match; an empty paragraph insertion shifts locators after paragraph 358 by one. `authority/manuscript_content_map.json` records the mapping. This does not certify byte-level layout or image equality. The revision plan was read in full. `METHODOLOGY_RECONCILIATION_ASSESSMENT.md` was not found in the project, Downloads or Desktop and is an explicit unavailable input.

## 2. Targeted code answers

1. **HMM fit/load defect remained and was repaired.** `data_stage1.py:67–69,111–113` fitted the declared order, then labeled arithmetic on sorted JSON dictionaries changed the numerical loaded order before array conversion. `signal.labeled_transform` restores the declared columns after arithmetic; independent fitting and serialized-array tests verify this. Retained numerical HMM parameters, state ordering, q and threshold are unchanged.
2. **B's label defect is consistent across teacher/training/evaluation.** Core arrays retain the historical alphabetic numerical order; only metadata is repaired. The exact 17 numerical names are in `signal/signal_contract.json`; X uses declared FEATURES. Observation: B 0–16, X 17–33 only for RX, unused zeros 34–44, score 45, previous composition 46–58 and previous exposure 59. R0/RX0 score is exactly zero.
3. **R0 is effectively equivalent.** `R0_reuse_gate.json` checks identical B, asset/RF returns, starts/ends, partition IDs, observations, rewards, random resets and named streams for all five seeds, 104 transitions each. CUDA reruns of retained T0 ensembles match saved net-return paths within 1e−12. Teacher SHA is ec6012b69b9d1323d7746968ce93ff9c0eeb24225914ea12051967aea74762f7. Fresh agents share original critics, named streams and zero teacher weights on new channels. A first CPU comparison differed by 2.15e−9; matching the retained CUDA device resolved the reproduction gate. It is recorded in `technical_failure_ledger.json`.
4. **Training boundaries are explicit.** Reset maximum N−52−1 excludes the last training decision from reward generation. With N=1,174, possible reward rows end at signal 2013-12-20; signal 2013-12-27 is continuation-only. Rewards stay inside 2013. q uses 1,173 eligible targets and 235 exceedances. Forecast panels distinguish all rows, event-fit rows and partition-pure targets. Full filter/lookback histories continue across boundaries without refitting.
5. **T0 is idealized.** It applies targets and cost before the next market date's full close-to-close return. T1 earns that return on old holdings, drifts, then trades and pays cost at the close; targets first earn the following observed date. Daily total returns exist, but synchronized executable opens, fund NAV order conventions, publication-time records and point-in-time macro vintages do not. Root legacy OHLC files pertain to another universe and do not cure this. Macro information is forward-filled and lagged one market date. No capacity or executable-price claim follows.
6. **Ensembles execute one own path.** Every 80k/90k/100k actor gets the previous executed ensemble action. Effective weights are averaged, converted to composition/exposure and traded once; drift and costs belong to the ensemble. Tested in `tests_environment.Contracts.test_ensemble_previous_executed_action` and used by `evaluation.ensemble_fn`.
7. **Legacy PPO/TD3/control/placebo code requires adaptation.** It uses stock-universe dimensions, FP/leverage actions and other observations; not an interchangeable final-environment implementation. Truncation, action densities, teacher transfer and deterministic evaluation require explicit adapters. The next-round report retains all promised experiments and concrete budgets.
8. **Later amendments were inspected, not silently adopted.** The historical normalization amendment normalized the misordered loaded path and did not repair the coordinate mismatch. Older Q0/Q1, four-cell, FP1, v3/v4 and screening experiments are preserved research history, not substitute corrected runs. Exact historical shell restart commands were not retained; reproducible entrypoints are known. See authority report for evidence and unresolved publication-time/source details.

## 3. Signal correction, duplicate detection and forecast results

The repair recovers q {contract.get('q')}, event threshold {contract.get('threshold')}, 1,173 fitting rows and 235 events. Corrected S1 train mean/SD are 0.2000697902067514/0.1761184928647673. Fitted-versus-loaded values, independent fitting probabilities and serialization roundtrip pass; preserved B is exactly equal. Score-path differences and source-order dictionaries are exported per row. `SIGNAL_AUDIT.md` explains all fitted and loaded paths.

All S1–S4 standardized complete arrays are exactly equal after float32 conversion and equivalent to numerical tolerance in float64, with positive affine slopes. Only one corrected score SAC encoding is trained. Raw covariance mappings remain distinct. These are duplicate encodings, not four independent robustness successes.

'''
    main+=csv_table('signal/forecast_summary.csv',['partition','candidate','target_rows','event_count','brier','constant_training_rate_brier','paired_brier_minus_reference','brier_difference_ci_low','brier_difference_ci_high','auc','auc_ci_low','auc_ci_high'])
    main+='''
Forecast intervals use 10,000 stationary draws with four-week expected blocks, paired observations and training-rate reference. Calibration bins are training-defined with duplicate-boundary handling. Corrected S1 evaluation AUC is approximately .822 with uncertainty [.748,.880], and Brier .143 versus constant .173. The historical score AUC interval includes .5. State probabilities and the transition-adjusted score are not automatically calibrated event probabilities. Forecast improvement alone does not establish incremental allocation value. The final sample contains a flagged partial target week; the original 364-row historical diagnostic separately reproduces Brier .192690 versus constant .173501.

## 4. Experiment ledger and training status

The prospective registry was saved before new candidate portfolio results. All fitted quantities use 1991–2013, validation remains 2014–2018 and evaluation 2019–2025. This historical evaluation was inspected before this round and is not an untouched holdout. Parameter choices come from the prompt or retained historical design, with no retrospective candidate selection. Smoke jobs are technical objects excluded from scientific results. Registered full-job statuses follow.

'''+table(jobs)+'''
New cells start from the shared teacher with fresh optimizers, critics, replay and named streams. Five paired seeds are [11,23,47,59,71]. Architecture/reward/replay/52-decision truncation/late-checkpoint averaging match the original. Smoke: all four cells 600 transitions, 101 numerical updates; finite losses, correct zero/new channels, 11 valid truncations and exact next action/update after save/load. Tests: five environment contract groups and four signal groups passed. No score/candidate/seed was selected on smoke performance.

## 5. Principal portfolio results

Historical seed-level metrics, all mean-paired effects and uncertainty remain side by side with corrected outputs. Principal corrected contrasts R1−R0 and RX1−RX0 remain pending until their complete five-seed cells exist. Additional RX0−R0, R1−RX0, RX1−R1 are reported when complete; RX1−R0 is not substituted for the representation contrast. Absence of significance is not evidence of equivalence or compression. Full X is current input, not the entire recursive HMM history.

'''
    main+=csv_table('authority/historical_paired_seed_metrics.csv')
    main+='\n### Corrected conventional candidates\n\n'
    main+=csv_table('conventional/portfolio_metrics.csv',['strategy','partition','clock','cost_bp','trading_rule','weekly_excess_sharpe','daily_excess_sharpe','cagr','terminal_wealth','maximum_drawdown','mean_cash','mean_vustx','annualized_turnover'])
    main+='\n### Conventional matched effects, main four-week inference\n\n'+csv_table('conventional/bootstrap_inference.csv',['partition','comparison','estimate','ci95_low','ci95_high','nominal_centered_null_p'],lambda d:d[d.expected_block_weeks.eq(4)&d.clock.eq('T0')&d.trading_rule.eq('target_update')&d.cost_bp.eq(10)])
    main+='\nThe corrected evaluation C1-z−Cmean-z is −0.004582, interval [−0.024445,0.014859], nominal p .6363. Every registered live-minus-mean point effect is negative in validation and evaluation. No established conventional benefit from live variation is supported in this matrix.\n'
    if (OUT/'corrected_RL/constructed_metrics.csv').exists():
        main+='\n### Completed constructed exposure references\n\n'+csv_table('corrected_RL/constructed_metrics.csv',['name','seed','partition','training_exposure','weekly_excess_sharpe','cagr','terminal_wealth','interpretation'])
        main+='\nFor the completed R0 cell, mean evaluation weekly Sharpe of the training-defined constant-exposure construction is .648346 versus original R0 .376504; validation is .572827 versus .565056. Exposure is fitted only from training policy evaluation, with source composition retained. Previous-action histories differ from those that generated the source compositions; this is not an investable independently trained control or a causal timing decomposition. No evaluation-mean exposure was fitted.\n'
    main+='''
Nine conventional variants hold the original 52-week rolling covariance, 25% inner shrinkage, strict 2% target-update band, industry cap20% and VUSTX cap100%. Principal live-minus-mean comparisons separate covariance construction from varying information. Outer sensitivities are .10 and .50, with matched constant means. The no-trade sensitivity compares targets to current drifted holdings and charges no rebalance cost below .02; it changes actual execution, not just labels. GMV/equal weight/60-40/market/RF levels retain their actual cost conventions. Fully invested conventional and cash-capable unconstrained RL are not identical action comparisons.

'''
    corrected=OUT/'corrected_RL/metrics.csv'
    if corrected.exists():main+='\n### Completed corrected RL cells\n\n'+csv_table('corrected_RL/metrics.csv',['cell','seed','partition','cost_bp','clock','weekly_excess_sharpe','cagr','terminal_wealth','maximum_drawdown','mean_risky_exposure','mean_cash','mean_vustx','annualized_turnover'])
    main+='''
## 6. Robustness, timing and mechanism

The early frozen **historical** T1 panel was executed before launching corrected training. Test mean weekly Sharpe falls from R0 .376504/R1 .623327 under T0 to R0 .311268/R1 .476240 under T1; the paired increment falls from .246823 to .164972. Validation T0 .565056/.585035 versus T1 .610968/.615626. This timing change is economically relevant and warrants a later accepted-clock training decision; neither clock is selected for its evaluation sign. These results are frozen-policy sensitivities, not corrected R1 training outcomes.

'''+csv_table('historical_timing/bootstrap.csv',['partition','comparison','estimate','ci95_low','ci95_high','nominal_centered_null_p','expected_block_weeks','uncertainty','seed_dispersion_std'],lambda d:d[d.expected_block_weeks.eq(4)])+'''
Every completed primary conventional or RL contrast uses synchronized stationary inference with 10,000 draws and blocks2/4/8/13, four weeks main; nominal exploratory p values remain labeled. Whole-pair seed/time sensitivity is supplied for five-seed comparisons and excludes Stage1/research-history uncertainty. Annual and leave-one-calendar-year-out Sharpe contrasts are exported; nonadjacent years are not joined into drawdown paths. Partial ISO weeks are retained. No effect-change claim follows merely from differing significance between validation and evaluation.

Frozen policy cost grids are0/5/10/25/50bp of risky L1 turnover; paths recompute multiplicative wealth, drift, costs and policy observations. Policies see previous targets, not costs/wealth/current holdings, so cost replay is equivalent only after verifying action invariance. Policies were not retrained under these costs. T1 principal conventional and completed R0/R1 policies are reevaluated at10bp.

Behavior exports include risky exposure, cash, Treasury weights, turnover, costs, effective concentration and within-risky normalized concentration (undefined at zero exposure). Constructed R0/R1 composition/exposure sequences and train-defined constant exposure require completed corrected R1 and are pending unless their output exists. They must execute independent drift/cost paths, are retrospective diagnostics and are not causal additive decompositions. Average seed wealth, average seed metrics and executed checkpoint/seed ensembles are distinct objects; no cross-seed portfolio is used as an extra seed.

## 7. Entire revision program disposition

| Category | Round-one disposition | Exact remaining dependency |
|---|---|---|
| A Signal/accounting | HMM repair, boundary/coordinate tests and historical timing completed; T0 remains labeled idealized | Corrected R1 frozen T1 after full jobs; accepted T1 training is next-round design |
| B Information controls | R0 verified/reused; R1/RX0/RX1 registered and resumable | Finish15full jobs, all five seeds; macro-only scheduled next |
| C Conventional identification | Nine variants, matched means, no-trade and principal costs/timing in conventional panel | Matched feasible action design scheduled next |
| D Statistical stability | Historical and completed conventional diagnostics; seed/time and annual/LOYO scripts available | Corrected RL inference after full cells; additional seeds proposal |
| E Forecast/mechanism | Corrected forecasts and reference/calibration/state panels complete | Corrected pair constructed paths and training-defined constant exposure after R1 completion |
| F Costs/implementability | Historical clock panel complete, principal conventional and completed RL sensitivity | Complete full-cell cost/T1 panels; no capacity claim |
| G Promised algorithms/placebos | Readiness audited, future exact configs/budgets retained | PPO,TD3,macro-only,persistence-aware placebo training explicitly scheduled after review |
| H Reproducibility/manuscript | Prospectively registered candidates; hash manifests; dictionaries; exports and resume commands | Numerical publication tables for full cells; prose/equation manuscript edits after planning review |

The companion authority report gives each supervisor task and manuscript promise with paragraph locators. No manuscript editing was performed. Missing reconciliation input and exact historic invocation timestamps remain unresolved evidence, not fabricated data.

## 8. Findings and next decisions

The historical positive SAC finding is reproducible for its actual misordered signal and idealized clock. It does not establish the intended corrected-HMM treatment. The repaired signal improves the specified retrospective forecast diagnostics and removes a consequential load mismatch. Equivalent S1–S4 encodings provide no additional independent SAC evidence. Timing reduces the historical treatment effect materially. Corrected conventional live-minus-mean results must be interpreted alongside constant overlays, and absolute RL improvement requires its matched comparator. Until all paired cells complete, no corrected SAC success/null claim is supportable.

Complete the registered matrix before choosing new candidates. Planning review should decide an accepted execution clock and compare live score with matched full inputs; then implement the promised macro/PPO/TD3/placebo and feasible-action designs. Retrospective historical inference, limited seed uncertainty, non-point-in-time macro data and synthetic portfolio implementability limit broader claims.

## 9. Resources and exact resume commands

Established Python3.12.0 at `C:\\Program Files\\Python312\\python.exe`; Torch2.11.0+cu128, numpy1.26.4, pandas2.2.2; RTX4050 Laptop GPU6.44GB. Torch imports before numpy/pandas with `KMP_DUPLICATE_LIB_OK=TRUE`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`. No environment replaced or packages installed. Retained mean job2718.6s, median2408.8s;15jobs11.33process hours,20jobs15.10. Smoke update-only estimates2685–3359s/job exclude environment/saving and concurrency. Serial workers1 is chosen for limited available RAM; the old two-worker throughput probe is not a fresh safety certification.

From the repository directory in PowerShell:

```powershell
python -m experiments.paper_revision_round1.register
python -m experiments.paper_revision_round1.signal --forecast --draws 10000
python -m unittest experiments.paper_revision_round1.tests_environment -v
python -m experiments.paper_revision_round1.tests_signal
python -m experiments.paper_revision_round1.evaluation --early-historical
python -m experiments.paper_revision_round1.training --smoke
python -m experiments.paper_revision_round1.master --run --export-desktop
```

The hidden master is single-worker serial and resumes each same-identity snapshot. Do not launch a duplicate while its PID is alive. Latest full training state is committed at update1,000, then every10,000; includes actor/critics/targets/optimizers/entropy/replay/RNG/environment/observations. Fixed checkpoints remain80k/90k/100k. To resume a single affected job:

```powershell
python -m experiments.paper_revision_round1.training --cell R1 --seed 11
python -m experiments.paper_revision_round1.evaluation --corrected
python -m experiments.paper_revision_round1.authority --phase final_integrity
python -m experiments.paper_revision_round1.report --export-desktop
```

Run `python -m experiments.paper_revision_round1.conventional` for its bounded panel. Service interruptions and all numerical/infrastructure failures are recorded separately. The full supervisor program and exact next-round costs/configurations are in `AUTHORITY_AND_NEXT_ROUND.md`. New code source hashes are in `source_manifest_round1.json`; authoritative before/after historical hashes remain in `authority/`. This workspace has no Git repository, so a source manifest replaces a Git patch.
'''
    if matrix_finished:
        main=main.replace('**This is an interim execution report while full SAC training is pending/running unless the ledger below states complete.**','**The registered 15-job full SAC matrix is complete.**')
        main=main.replace('Principal corrected contrasts R1−R0 and RX1−RX0 remain pending until their complete five-seed cells exist.','Principal corrected contrasts R1−R0 and RX1−RX0 have complete five-seed cells; their results are shown in the corrected RL tables and numerical panels.')
        main=main.replace('R0 verified/reused; R1/RX0/RX1 registered and resumable','R0 verified/reused; R1/RX0/RX1 full five-seed cells complete')
        main=main.replace('Finish15full jobs, all five seeds; macro-only scheduled next','All15jobs finished; macro-only scheduled next')
    main+='\n## Candidate-level completion and matched evidence\n\n'
    protocol=read('candidate_registry.json',{});ledger=[]
    conventional_path=OUT/'conventional/portfolio_metrics.csv'
    conventional=pd.read_csv(conventional_path) if conventional_path.exists() else pd.DataFrame()
    rl_path=OUT/'corrected_RL/metrics.csv';rl=pd.read_csv(rl_path) if rl_path.exists() else pd.DataFrame()
    for candidate in protocol.get('candidates',[]):
        row=dict(candidate=candidate['id'],family=candidate['family'],exact_change='score/full-X information channels' if candidate['family']=='SAC_T0' else f'outer weight {candidate["outer_weight"]}, raw mapping {candidate["score"]}',comparison=candidate.get('comparison','matched training-mean overlay / C0'),parameter_source='prospective prompt / historical lock',status='pending',validation_weekly_sharpe=None,evaluation_weekly_sharpe=None,limitation='historical retrospective sample; registered full candidate set')
        if candidate['family']=='SAC_T0':
            subset=jobs[jobs.cell.eq(candidate['id'])]
            row['status']='complete_reused' if candidate['id']=='R0' and subset.status.eq('reused_verified').all() else 'complete' if subset.status.eq('complete').all() else 'running_or_pending'
            row['seeds']=str(list(SEEDS))
            if not rl.empty:
                base=rl[rl.cell.eq(candidate['id'])&rl.clock.eq('T0')&rl.cost_bp.eq(10)]
                for part,col in [('validation','validation_weekly_sharpe'),('test','evaluation_weekly_sharpe')]:
                    group=base[base.partition.eq(part)];row[col]=float(group.weekly_excess_sharpe.mean()) if len(group)==5 else None
        elif not conventional.empty:
            group=conventional[conventional.strategy.eq(candidate['id'])&conventional.clock.eq('T0')&conventional.trading_rule.eq('target_update')&conventional.cost_bp.eq(10)]
            row['status']='complete' if len(group)==2 else 'pending'
            for part,col in [('validation','validation_weekly_sharpe'),('test','evaluation_weekly_sharpe')]:
                result=group[group.partition.eq(part)];row[col]=float(result.weekly_excess_sharpe.iloc[0]) if len(result) else None
        ledger.append(row)
    write_json(OUT/'experiment_ledger.json',dict(updated_utc=stamp,candidates=ledger,failures=read('technical_failure_ledger.json',{}),samples=protocol.get('samples'),source='prospective candidate_registry.json; statuses and results updated separately'))
    main+=table(pd.DataFrame(ledger))
    (OUT/'PAPER_REVISION_ROUND_1_REPORT.md').write_text(main,encoding='utf-8')
    # Full machine-readable registries remain in the workspace; readable exports accompany the report.
    (OUT/'RUN_LEDGER.md').write_text('# Run ledger\n\nUpdated '+stamp+'\n\n'+table(jobs)+'\nMaster state:\n\n```json\n'+json.dumps(master,indent=2)+'\n```\n',encoding='utf-8')
    panels=['signal/score_equivalence.csv','signal/forecast_summary.csv','signal/forecast_calibration.csv','signal/state_conditioned_forecasts.csv','signal/forecast_paired_brier.csv','historical_timing/metrics.csv','historical_timing/bootstrap.csv','historical_timing/annual_loyo.csv','conventional/portfolio_metrics.csv','conventional/bootstrap_inference.csv','conventional/annual_and_loyo_contrasts.csv','conventional/retained_benchmark_metrics.csv','conventional/timing_examples.csv','conventional/no_trade_execution_counts.csv','corrected_RL/metrics.csv','corrected_RL/bootstrap.csv','corrected_RL/annual_loyo.csv','corrected_RL/constructed_metrics.csv','corrected_RL/constructed_interactions.csv','corrected_RL/behavior_distributions.csv']
    details='# Round-one numerical panels\n\nUpdated '+stamp+'. Machine-readable full daily/weekly paths remain in the output directory.\n'
    for panel in panels:details+='\n## '+panel+'\n\n'+csv_table(panel)
    (OUT/'RESULTS_PANELS.md').write_text(details,encoding='utf-8')
    source_files=list((ROOT/'experiments/paper_revision_round1').glob('*.py'))
    write_json(OUT/'source_manifest_round1.json',dict(created_utc=stamp,files=[dict(path=str(f.relative_to(ROOT)),sha256=digest(f)) for f in source_files],historical_modified=False))
    shutil.copy2(OUT/'signal/SIGNAL_AUDIT.md',OUT/'SIGNAL_AUDIT.md')
    frozen_summary=OUT/'corrected_RL/R0_FROZEN_EVALUATION_STATUS.md'
    if frozen_summary.exists():shutil.copy2(frozen_summary,OUT/frozen_summary.name)
    if args.export_desktop:
        desktop=Path('C:/Users/User/Desktop/Paper_Revision_Round_1_20261002');desktop.mkdir(parents=True,exist_ok=True)
        for f in OUT.glob('*.md'):shutil.copy2(f,desktop/f.name)
        print('Markdown reports exported:',desktop)
    print('Report updated:',OUT/'PAPER_REVISION_ROUND_1_REPORT.md')

if __name__=='__main__':main()
