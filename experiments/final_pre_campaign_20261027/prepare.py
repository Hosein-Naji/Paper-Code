import dataclasses
import math
import os
import pathlib
import psutil
from .common import *

def effective_code():
    inherited=read(ROOT/'outputs/rl_calibration_20261026/RUNTIME_SEAL.json')['code_hashes']
    extra=['experiments/final_methodology_run/data_stage1.py','experiments/foundation_revision_20261024/data.py',
           'experiments/foundation_revision_20261024/conventional.py','src/regime_engines.py']
    files=[ROOT/n for n in inherited]+[ROOT/n for n in extra]+list(CODE.glob('*.py'))+list(CODE.glob('*.ps1'))
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(files))}

def main_protocol():
    return dict(schema='WO008_FINAL_PROTOCOL/v1',source_boundary='C2004 2004-01-02, eligible signals from 2004-07-09',
        development=dict(fit_end='2013-12-31',validation=['2014-01-01','2018-12-31']),
        final=dict(fit_end='2019-12-31',test=['2020-01-01','2026-06-30'],continuous_account=True),
        primary='mean paired SAC seed difference in net weekly excess Sharpe Bz-B',
        selections=dict(SAC='mean six B/Bz seed Sharpes over new seeds47/59/71',PPO_TD3='mean four B/Bz seed Sharpes47/59',
            policies=CANDIDATES,tie_atol=1e-6,tie_order=['R0_GPU','single checkpoint','fewer required updates','lower LR']),
        HMM=dict(family='2-state diagonal-scale multivariate Student-t',MAP_alpha=1.5,seed=11,rule='I1 retrospective in fitting, frozen forward filter afterward',
                 support_authority='outputs/foundation_completion_20261024/amendments/regime_repair_and_MAP05.json'),
        observation=dict(B=[0,17],X=[17,34],reserved_zeros=[34,45],z=45,current_holdings=[46,60],optional_initial_weights=0),
        financial=dict(gamma=.99,reward='sum daily(log1p(r_net)-2.5*r_net^2)',multiplier=1,fee=.001,units='risky weight-distance fraction, charged once at execution close',
                       clock='signal close; old holdings earn next close return; then order executes and costs financed',opening='cash; first signal in evaluation only',end='no liquidation, expire beyond-end pending orders'),
        placebo=dict(library='fitting-only standardized p_high',generator='stationary uniform restart probability1/L, else circular advance inside library',
            lengths={str(k):v for k,v in __import__('experiments.final_pre_campaign_20261027.inference',fromlist=['PLACEBO_LENGTHS']).PLACEBO_LENGTHS.items()},
            paired_arms=['Bp','BXp'],future_z_access=False,version_repetitions=5,pooled='equal ten-seed mixture, not ten/version'),
        inference=dict(replicates=10000,primary_block=13,sensitivity_blocks=[2,4,8,26],modes=['joint seed/time','conditional time-only','seed-only'],
            synchronized=True,interval='95% percentile approximate descriptive',pvalues=False,invalid_draws='retain/count, no replacements',selection_uncertainty_included=False,HMM_uncertainty_included=False),
        metrics=dict(Sharpe='sample SD, sqrt52, separately compounded RF',Sortino='sqrt52 mean weekly excess / sqrt(mean min(excess,0)^2)',
            Calmar='actual-calendar CAGR/abs daily maximum drawdown',VaR_ES='weekly net returns, linear 5% quantile; losses=-quantile, ES=-mean(r<=quantile), include ties/tail counts',
            undefined='null for near-zero denominators; zero-exposure risky HHI excluded and count reported',week_completeness='all scheduled NYSE sessions, not dataset-max heuristic',
            annual='descriptive and LOYO weekly; no concatenated investable path'),
        sensitivities=dict(fee_bp=[0,5,10,25,50],SAC_seeds=10,genuine_arms=ARMS,true_no_order_risky_L1=.02,conventional_outer_mix=[.1,.25,.5],primary_mix=.25),
        disclosure='2019–2025 prior inspection and disclosed 2026 exposure; revised final sample is not pristine or newly preregistered',
        final_release='separate analysis-signed freeze + user terminal command; no automatic campaign')

def prepare():
    from .runner import points,policy_definitions
    from .evaluation import old_diagnostics
    from .campaign import registry,scaled_schedule
    from .final_data import prepare_placebos
    if (OUT/'RUNTIME_SEAL.json').exists():raise RuntimeError('Runtime already sealed; preserve it')
    required=['interfaces','resume_stage_SAC','resume_child_SAC','resume_stage_PPO','resume_child_PPO','resume_stage_TD3','resume_child_TD3',
              'resume_stage_deep_PPO','resume_child_deep_PPO','teacher_constant_head','dispatcher_and_reporting_closure','final_qualification']
    for name in required:
        if not read(OUT/'preflight'/f'{name}.json')['passed']:raise RuntimeError('Unpassed qualification '+name)
    if read(OUT/'preflight/final_qualification.json')['result']['qualified_code_hashes']!=effective_code():
        raise RuntimeError('Code changed after final qualification; no stale approval')
    for algorithm in ('SAC','PPO','TD3'):
        for arm in ARMS:
            if not read(OUT/'preflight'/f'smoke_v2_{algorithm}_{arm}_cuda_0_synthetic_16.json')['passed']:raise RuntimeError('Missing CUDA arm integration')
    if not read(OUT/'CALENDAR.json')['passed']:raise RuntimeError('Calendar coverage mismatch')
    if not read(OUT/'sources/ENDPOINT_NUMERICAL_COVERAGE.json')['passed']:raise RuntimeError('Source/endpoint identity blocker')
    n_final=read(OUT/'final_hmm/RESULT.json')['valid_transitions']
    if not (OUT/'placebos/MANIFEST.json').exists():prepare_placebos()
    jobs=development_jobs()
    for j in jobs:
        c=Config(algorithm=j['algorithm'],recipe=j['recipe'],lr=j['lr'])
        j['checkpoints']=list(points(c));j['eligible_policies']=policy_definitions(c)
    save(OUT/'DEVELOPMENT_REGISTRY.json',dict(schema=SCHEMA,jobs=jobs,
        totals=dict(jobs=40,training_transitions=2202368,SAC_cycles=1200000,SAC_optimizer_steps=3600000,TD3_critic_cycles=400000,TD3_actor_steps=200000,
            PPO_rollouts=432,PPO_joint_minibatch_steps=17280,total_optimizer_steps=4217280,checkpoint_and_ensemble_paths=408,saved_paths=48)))
    save(OUT/'SAVED_DIAGNOSTICS_REGISTRY.json',old_diagnostics());save(OUT/'MAIN_REGISTRY.json',dict(schema=SCHEMA,jobs=registry(),released=False))
    save(OUT/'FINAL_PROTOCOL.json',main_protocol())
    save(OUT/'SCALING_TABLE.json',{a:[dict(development_policy=list(p),schedule=scaled_schedule(a,p if a!='PPO' else [int(math.ceil(k/1024))*1024 for k in p],494,n_final))
        for p in CANDIDATES] for a in ('SAC','PPO','TD3')})
    save(OUT/'BACKEND.json',dict(training='cuda:0',evaluation='CPU float32 for every algorithm/arm; ledger CPU float64',
        torch='2.11.0+cu128',deterministic_algorithms=True,CUBLAS_WORKSPACE_CONFIG=':4096:8',TF32=False,mixed_precision=False,compile=False,
        graphs=False,fused_optimizers=False,foreach_optimizers=False,threads=1,profile='balanced',chunk_pause_seconds=.05,configurable_chunk_pause_range=[0,5],
        float32_matmul_precision='highest',KMP_DUPLICATE_LIB_OK='TRUE',CUDNN_deterministic=True,
        thermal_increase_pause_above=78,thermal_checkpoint_pause_at=82,thermal_resume_at_most=72,telemetry_seconds=10,
        VRAM_training_ceiling_GiB=4,available_VRAM_reserve_GiB=1.5,telemetry_unavailable='checkpoint and wait, Ctrl+C remains responsive'))
    from experiments.rl_development_20261024.data import source_hashes
    data=source_hashes()
    for directory in (OUT/'final_hmm',OUT/'sources',OUT/'placebos'):
        for p in directory.rglob('*'):
            if p.is_file() and not p.name.endswith('.pending'):data[p.relative_to(ROOT).as_posix()]=sha(p)
    for name in ['artifacts/four_cell_v2/data/industry_vw_simple_returns.parquet','artifacts/four_cell_v2/data/factors_daily.parquet',
                 'artifacts/regime_allocator_bakeoff/vustx_daily.parquet','outputs/final_paper_evaluation/raw/VUSTX_yahoo_chart.json']:
        data[name]=sha(ROOT/name)
    for sid in ('VIXCLS','BAA10Y','T10Y2Y'):
        n=f'outputs/final_paper_evaluation/raw/{sid}_FRED.csv';data[n]=sha(ROOT/n)
    for j in old_diagnostics():
        source=ROOT/'outputs/rl_calibration_20261026/calibration/jobs'/f"{j['recipe']}__seed{j['seed']}__{j['arm']}"
        for point in j['points']:
            p=source/f'actor_{point:06d}.pt';data[p.relative_to(ROOT).as_posix()]=sha(p)
    for name in ('DEVELOPMENT_REGISTRY.json','SAVED_DIAGNOSTICS_REGISTRY.json','MAIN_REGISTRY.json','FINAL_PROTOCOL.json','BACKEND.json','CALENDAR.json','EXCHANGE_SESSIONS.csv'):
        p=OUT/name;data[p.relative_to(ROOT).as_posix()]=sha(p)
    code=effective_code();save(OUT/'RUNTIME_SEAL.json',dict(schema=SCHEMA,code=code,data=data,environment=read(OUT/'ENVIRONMENT.json')))
    save(OUT/'QUALIFICATION.json',dict(passed=True,code_hash=object_hash(code),tests=required,
        qualifications='separate CPU/GPU tolerance and same-device exact resume/repeat; no CPU/GPU trajectory equivalence',substantive_jobs=0))
    from .reporting import development_report
    development_report()
    print('WO008 PREPARED: 40 development jobs and48 saved paths NOT_RUN;100 main jobs gated.',flush=True)

def verify_stop(main_phase=False):
    from .runner import verify_seal
    verify_seal();root=OUT/('main' if main_phase else 'development');lock=root/'QUEUE.lock'
    if lock.exists():
        old=read(lock)
        try:alive=psutil.Process(old['pid']).create_time()==old['created']
        except psutil.Error:alive=False
        if alive:raise RuntimeError('Queue process still alive; wait for returned terminal prompt')
    if not (root/'QUEUE_STATUS.json').exists():print('NOT_RUN: no development queue exists');return
    status=read(root/'QUEUE_STATUS.json')
    if status['status'] not in ('INTERRUPTED','COMPLETE'):raise RuntimeError('Clean stop not established: '+status['status'])
    current=status.get('current_job')
    if current and not current.startswith('saved_'):
        d=root/'jobs'/current;s=read(d/'JOB_STATUS.json')
        if s['status'] in ('INTERRUPTED','TRAINING_COMPLETE'):
            p=read(d/'LATEST.json');path=(d/p['path']).resolve()
            if not path.is_relative_to((d/'states').resolve()) or sha(path)!=p['sha256']:raise ValueError('Saved state hash/path mismatch')
            if any(s[k]!=p[k] for k in ('transitions','cycles','optimizer_steps')):raise ValueError('Saved counters disagree')
        elif s['status']!='COMPLETE':raise ValueError('Current job not safely saved')
    if current:
        d=root/'saved_diagnostics'/current if current.startswith('saved_') else root/'jobs'/current
        for pointer_file in d.rglob('PROGRESS.json'):
            p=read(pointer_file);file=(pointer_file.parent/p['path']).resolve()
            if not file.is_relative_to((pointer_file.parent/'progress_states').resolve()) or sha(file)!=p['sha256']:
                raise ValueError('Partial evaluation progress hash/path mismatch')
    print('VERIFIED CLEAN STOP: no live queue; sealed files and committed state agree. Normal shutdown may follow.')
