"""Concrete launch preparation, immutable evidence references and handoff."""
import importlib.metadata
import sys
import time
import torch
import numpy as np
import pandas as pd
from .common import *

def finish():
    if (OUT/'CAMPAIGN_BUDGET.json').exists():raise RuntimeError('Do not reprepare a launched campaign')
    if read(OUT/'STAGE1_STATUS.json')['status']!='COMPLETE':raise ValueError('Stage1 incomplete')
    if not read(OUT/'qualification/PREFLIGHT.json')['passed']:raise ValueError('Qualification failed')
    bench=read(OUT/'benchmark/BENCHMARK.json')
    if not bench['selected_pool']:raise ValueError('No safe throughput pool')
    from .verification import verify_protected
    protection=verify_protected()
    from .campaign import rank
    # Archive-only ranking now is evidence; final freeze occurs only after
    # the complete screen. Never create PROMOTION early and skip Stage2.
    archive=pd.read_csv(OUT/'STAGE1A_LEVELS.csv');initial=archive.loc[archive.seed.isin((11,23,47))]
    records=[]
    for policy,g in initial.groupby('policy'):
        v=g.pivot(index='seed',columns='arm',values='weekly_excess_sharpe');m=v.mean();dz=v.Bz-v.B;dx=v.BXz-v.BX
        records.append(dict(policy=policy,Bz=float(m.Bz),Bz_B=float(dz.mean()),BXz_BX=float(dx.mean()),positive_Bz_B=int((dz>0).sum()),
            eligible=bool(dz.mean()>.1 and (dz>0).sum()==3 and dx.mean()>0 and m.Bz>.55)))
    csv(OUT/'STAGE1_THREE_SEED_PROMOTION_READBACK.csv',pd.DataFrame(records))
    smooth=read(OUT/'SMOOTH_REPRESENTATION_CHECK.json');designs=['D1','D3']+(['D2','D4'] if smooth['D2_D4_training_eligible'] else [])
    charged=sum(s['seconds'] for s in read(OUT/'STAGE1_TIME.json')['sessions'])+bench['seconds']+read(OUT/'qualification/PREFLIGHT.json')['seconds']
    charged+=read(OUT/'qualification/REPORTER_PREFLIGHT.json')['seconds']+60. # conservative independent-readback/integrity allowance
    rate=bench['measured_pool_cycles_per_second'];jobs=len(designs)*12
    estimates=dict(screen_jobs=jobs,screen_cycles=jobs*30000,screen_interactions=jobs*35000,screen_optimizer_steps=jobs*90000,
        synthetic_pool_rate=rate,raw_training_seconds=jobs*30000/rate,conservative_training_seconds=jobs*30000/(.65*rate),
        screen_budget_seconds=7200,remaining_total_runtime_seconds=max(0,23400-charged),prior_charged_seconds=charged,
        five_seed_extension_worst_additional_jobs=30-12,ten_seed_extension_worst_additional_jobs=60-12,
        projection_includes_financial_evaluation=False,no_completion_guarantee=True)
    save(OUT/'RUNTIME_PROJECTIONS.json',estimates)
    inputs=[OUT/'cache'/n for n in read(OUT/'cache/MANIFEST.json')['files']]+[OUT/'cache/MANIFEST.json',OUT/'SOURCE_WORK_ORDER.md',
        OUT/'STAGE1_STATUS.json',OUT/'SMOOTH_REPRESENTATION_CHECK.json',OUT/'qualification/PREFLIGHT.json',OUT/'benchmark/BENCHMARK.json',
        OUT/'STAGE1A_LEVELS.csv',OUT/'STAGE1B_LEVELS.csv',OUT/'STAGE1C_LEVELS.csv',OUT/'STAGE1_INDEPENDENT_READBACK.json',OUT/'qualification/REPORTER_PREFLIGHT.json',
        OLD/'RUNTIME_SEAL.json',PRE/'final_hmm/model.npz']
    release=dict(schema='WO010/exploratory/v1',utc=utc(),code=code_hashes(),inputs={p.relative_to(ROOT).as_posix():sha(p) for p in inputs},
        runtime=dict(executable=sys.executable,python=sys.version,packages={p:importlib.metadata.version(p) for p in ('torch','numpy','pandas','scipy','scikit-learn','psutil','pyarrow','matplotlib')}),
        qualified_designs=designs,protected_original=protection,experiment_label='outcome-directed retrospective search; seed extension on same selected history')
    previous=OUT/'PREPARATION_RELEASE.json'
    if previous.exists():save(OUT/('PREPARATION_RELEASE_PRIOR_'+sha(previous)[:16]+'.json'),read(previous))
    save(previous,release)
    commands="""Set-Location -LiteralPath 'E:\\TeIAS\\Term 4+\\RA\\Final 4'
& 'C:\\Program Files\\Python312\\python.exe' -B -m experiments.diagnostic_rescue_20261029 run
"""
    resume="& 'C:\\Program Files\\Python312\\python.exe' -B -m experiments.diagnostic_rescue_20261029 resume"
    lines=['# WO-010 preparation and diagnostic handoff — 30 October 2026','',
        '**Prepared for user launch. No substantive RL training has been launched by code chat.** The new search is exploratory on the already inspected2020–June2026 history. WO-009 remains unchanged and remains the locked main result.','',
        '## Verified forensic findings','',
        '- Completed660archived-checkpoint paths,96older-window paths and940feature/block sensitivity paths, plus policy Jacobians for20frozen ensembles.',
        '- No inspected WO-009 horizon has positive ten-seed mean Bz−B. The10k effect is−0.02107; the unscaled20/25/30k ensemble is−0.11419. BXz−BX at50k is+0.00589 with6/10positive pairs, below the requested threshold.',
        '- The WO-008 three-seed through-2013 actors have Bz−B+0.09498 at20/25/30k and+0.16473 at50k; the corresponding BXz−BX effects are−0.21224 and−0.14489. This is a training-package comparison across different histories/implementations, not a controlled causal history experiment.',
        '- Temperature4 lowers saturation from212/339 to5/339 but reduces AUC0.83036→0.82447 and worsens Brier0.15241→0.15432. D2 and dependentD4 fail the stated pretraining gate; their results remain and they are excluded from the automatic training screen.',
        '- Sixteen WO-007 requested20/25/30k ensembles cannot be reconstructed because20k/30k actors were never archived. All available requested actors were evaluated, with missing files listed explicitly. No retraining was used to invent them.','',
        'Full findings: [STAGE1_FORENSIC_REPORT.md](STAGE1_FORENSIC_REPORT.md), [independent readback](STAGE1_INDEPENDENT_READBACK.json), all CSVs and saved paths under this output directory.','',
        '## Package and bounded launch','',
        f'Eligible designs: **{", ".join(designs)}**. Stage2: **{jobs}jobs**, **{jobs*30000:,}SACcycles**, **{jobs*35000:,}weekly interactions**, **{jobs*90000:,}optimizersteps**. Each uses fresh models, through-2019 training only, 3paired seeds11/23/47 and B/Bz/BX/BXz. All six individual checkpoints and two ensembles are retained.','',
        'Stage3 automatically promotes only a candidate meeting the stated complete-panel thresholds. It first chooses5or10seed targets using conservative timing before extension outcomes, adds the placebo arms, and reports the actual common complete six-arm panel. No eligible candidate means a recorded stop. A partial screen is not ranked as a complete fair grid. This package does not guarantee a positive result or that all requested work fits the cap.','',
        '```powershell',commands.rstrip(),'```','',
        '## Stop and resume','',
        'Press **Ctrl+C once**, then wait for the prompt: workers finish the current operation and commit full state. Do not close PowerShell while it is saving. Check before shutdown:','',
        '```powershell',"& 'C:\\Program Files\\Python312\\python.exe' -B -m experiments.diagnostic_rescue_20261029 verify-stop",'```','',
        'Resume from the same project directory:','', '```powershell',resume,'```','',
        '**The hard experiment clock continues while stopped.** First launch fixes the absolute6.5hour allowance after charging measured forensic/qualification/benchmark time; Stage2 has its own persistent2hour deadline. A later resume never resets either budget. If the limit has expired, the package stops and preserves the partial work; extending it needs a new decision. Graceful saves preserve all completed transitions/optimizer state. A sudden power loss can lose uncommitted work since the last minute save. CPU/GPU assignments stay fixed for paired arms and across resume.','',
        'Status and report-only recovery:','', '```powershell',"& 'C:\\Program Files\\Python312\\python.exe' -B -m experiments.diagnostic_rescue_20261029 status", "& 'C:\\Program Files\\Python312\\python.exe' -B -m experiments.diagnostic_rescue_20261029 report",'```','',
        '## Runtime evidence','',f'Selected safe pool: **{bench["selected_pool"]}**, devices{bench["devices"]}, measured aggregate**{rate:.2f}cycles/s** on30second synthetic workloads. Raw Stage2 training estimate**{estimates["raw_training_seconds"]/3600:.2f}hours**; conservative65%throughput estimate**{estimates["conservative_training_seconds"]/3600:.2f}hours**, before financial rollouts/checkpoints. The enforced Stage2 cap remains2hours; exceeding it leaves the screen incomplete rather than silently adding time. About**{estimates["remaining_total_runtime_seconds"]/3600:.2f}hours** of the total runtime allowance remain at first substantive launch.','',
        '## Qualification and limitations','',
        'See qualification/PREFLIGHT.json for fresh-process CPU/CUDA exact recovery with wrapped replay for all four designs, pending-next-close evaluator recovery, excess reward reconstruction, zero-cash utility, matched observation masks and parity with the inherited SAC update. Qualification uses synthetic data only. The benchmark logs every worker and enforces80°C/12 GB pool limits (literal12,000,000,000bytes). Three CPU workers passed12GiB but exceeded decimal12GB and were consequently excluded. All results and failures are retained. Source code, inputs, package versions and interpreter are bound by PREPARATION_RELEASE.json; the runtime refuses changes.','',
        'The final report pipeline was qualified by rereading all60original WO-009 policies and200existing fee cases, reproducing conditional tables and10,000draw bootstrap summaries without actor rollouts or fitting. That engineering fixture is under qualification/report_readback and is not a promoted rescue result. The test exposed a Windows ACL defect: sandbox-created targets inherited normal-user write access without delete/replace access. Only this new output tree was granted normal-user Modify; a sandbox-created file and the main report were then atomically replaced successfully by the normal account. The failed attempt and pending file are retained.','',
        'Feature gradients and input deletions/permutations describe frozen-policy sensitivity under correlated inputs and possible out-of-support interventions. They cannot identify an exact necessary feature subset or prove overtraining. B already includes drawdown, so “zero directional features” overstates the critic’s premise. A positive z–exposure correlation is not itself a verified code defect. The through-2013 comparison holds its own scalers/filter frozen but does not control all other historical training-package differences.','',
        'New test-informed candidate selection and new-seed extension remain exploratory; ordinary bootstrap intervals condition on that selection and are not selection-adjusted. No replacement paper claim should hide the full adverse WO-009 evidence. The original mandatory40-job final PPO/TD3 appendix is separate and is not launched here.','',
        '## Deliverables after your run','',
        'The command updates WO-010_RESCUE_RESULTS_REPORT.md, all candidate CSVs, promotion, job/account checkpoints and failures under outputs/diagnostic_rescue_20261029. If at least5complete six-arm seeds finish, final_tables_and_figures receives performance, synchronized10kbootstrap intervals, annual/LOYO, costs, regime behavior and wealth/drawdown PNG/PDF. Incomplete tables remain marked incomplete; no successful financial path is fabricated. Return that report to analysis/critic for review.','']
    atomic(OUT/'WO-010_PREPARATION_REPORT_20261030.md',markdown_prose('\n'.join(lines)).encode('utf8'))
    atomic(OUT/'LAUNCH_COMMANDS.ps1',(commands+'\n# Stop with Ctrl+C once; wait, then verify-stop.\n# Resume (absolute deadline is unchanged):\n# '+resume+'\n').encode('utf8'))
    from .reporting import report
    report()
    verify_release()
    print(json.dumps(dict(prepared=True,eligible_designs=designs,stage2_jobs=jobs,rate=rate,stage1_paths=1696,substantive_training_launched=0),indent=2))

if __name__=='__main__':finish()
