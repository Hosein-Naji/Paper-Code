"""Finalize the unused preparation release; preserve its first snapshot."""
from pathlib import Path
import shutil
import sys
sys.path.append('C:/Users/User/AppData/Roaming/Python/Python312/site-packages')
import torch
import pandas as pd
from experiments.targeted_bx_retrain_20261030.common import *

def run():
    assert not (OUT/'BUDGET.json').exists() and not list((OUT/'jobs').glob('*/LATEST.json'))
    history=OUT/'pre_delivery_history';history.mkdir(exist_ok=True)
    for name in ('RELEASE.json','PREPARATION_ACCOUNTING.json','DRY_RUN.json'):
        target=history/(name.replace('.json','_01.json'))
        if not target.exists():shutil.copy2(OUT/name,target)
    account=read(history/'PREPARATION_ACCOUNTING_01.json')
    account.update(charged_seconds=2100.,conservative_charge=True,
        charge_covers_until_utc='2026-10-30T12:05:47+00:00',
        includes='35minute conservative charge covers implementation,allqualification/repeats,permissionrepair,actualSIGINTtests,report and delivery review',
        exact_at_first_seal_seconds=account['charged_seconds'])
    save(OUT/'PREPARATION_ACCOUNTING.json',account)
    qa=read(OUT/'qualification/RESULT.json');assert qa['passed'] and not qa['benchmark']['passed']
    assert read(OUT/'qualification/ACTUAL_RUNNER_SIGINT_CHECK.json')['passed']
    assert read(OUT/'qualification/LAUNCHER_CONTROL_CHECK.json')['passed']
    paths=pd.read_csv(OUT/'qualification/reporting_fixture/PATH_READBACK.csv')
    assert len(paths)==8 and paths.metric_error.max()<1e-10 and paths.ledger_error.max()<1e-10
    save(OUT/'PREPARATION_REVIEW.json',dict(
        implementation=dict(passed=True,original_sealed_code_unchanged=True,mask_verified=True,
            original_update_exact=True,checkpoint_resume_and_actual_SIGINT_passed=True,
            ordered_launcher_mock_passed=True,normal_account_prepare_dry_run_status_stop_passed=True),
        interpretation=dict(passed=True,pending_financial_results_explicit=True,
            original_primary_visible=True,reused_final_history_disclosed=True,
            revised_omitted_information_vs_representation_distinguished=True,
            no_new_placebo_or_causal_claim=True,conditional_disjoint_path_metrics_not_created=True),
        deadline=dict(passed=True,unsafe_pool_rejected=True,qualified_CUDA_only=True,
            full_five_pair_completion_not_promised=True,default_total_seconds=10800,
            conservative_preparation_charge_seconds=2100,reserved_reporting_seconds=1200,
            future_post_appendix_wall_seconds=8700,future_training_window_seconds=7500,
            appendix_not_subject_to_B_budget=True,downtime_counts=True,no_reset=True),
        historical_reporting_fixture=dict(paths=8,metric_error=float(paths.metric_error.max()),ledger_error=float(paths.ledger_error.max())),
        preservation=dict(protected_files_verified=protected_check()),
        real_training_updates=0,real_actor_financial_rollouts=0,utc=utc()))
    append(OUT/'preparation_failures.jsonl',dict(category='normal_account_IO_repaired',
        details='Normal account initially lacked WRITE_DAC on sandbox-owned new files; owner granted scopedUserModify. Normal-account prepare/dry-run/status/verify-stop subsequentlypassed. Prior pending artifact retained.',utc=utc()))
    report=OUT/'WO-012_PREPARATION_REPORT_20261030.md'
    text=report.read_text(encoding='utf8')
    text=text.replace('The sealed preparation charge is **1,368.568seconds (22.81minutes)**.',
        'The final conservative preparation charge is **2,100seconds (35minutes)**, covering implementation, qualification/repeats, permission repair, actual SIGINT checks and delivery review. The first unused preparation snapshot (1,368.568seconds) is preserved in `pre_delivery_history/`; the final release includes the later checks and larger charge.')
    text=text.replace('**9,431.432seconds (2h37m11s) remaining**','**8,700seconds (2h25m) remaining**')
    text=text.replace('**8,231.432seconds (2h17m11s)**','**7,500seconds (2h5m)**')
    text=text.replace('| Recovery | Fresh-process', '| Actual graceful stop | Real SIGINT through the new production loop, on synthetic CPU and CUDA accounts, saved and restored exact5010transition/10cycle/30optimizer states without FAILED markers |\n| Recovery | Fresh-process')
    atomic_bytes(report,text.encode('utf8'))
    release=read(history/'RELEASE_01.json')
    release['inputs']['outputs/targeted_bx_retrain_20261030/PREPARATION_ACCOUNTING.json']=sha(OUT/'PREPARATION_ACCOUNTING.json')
    for p in [OUT/'PREPARATION_REVIEW.json',OUT/'qualification/ACTUAL_RUNNER_SIGINT_CHECK.json',
              OUT/'qualification/reporting_fixture/PATH_READBACK.csv']+list((CODE/'verification').glob('*.py')):
        release['inputs'][p.relative_to(ROOT).as_posix()]=sha(p)
    release.update(preparation_revision=2,prior_unused_release_sha256=sha(history/'RELEASE_01.json'),
                   amendment='Before user launch: conservatively include finalstop/review/deliverytime; code/scientificplan unchanged; previoussnapshot retained')
    save(OUT/'RELEASE.json',release)
    verify()
    from experiments.targeted_bx_retrain_20261030.campaign import dry_run,status,verify_stop
    save(OUT/'DRY_RUN.json',dry_run());save(OUT/'PRE_LAUNCH_STATUS.json',status());save(OUT/'FINAL_VERIFY_STOP.json',verify_stop())
    print(dict(passed=True,release=sha(OUT/'RELEASE.json'),protected=protected_check(),stageB_post_appendix_seconds=8700,substantive_jobs_launched=0))

if __name__=='__main__':run()
