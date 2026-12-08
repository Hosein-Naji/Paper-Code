import datetime as dt
import shutil
import time
from .common import *

CONTEXTS=[
    ROOT/'revision_roadmap/work_orders/WO-012_APPENDIX_FIRST_AND_TARGETED_BX_BXz_RETRAIN_20261030.md',
    Path('C:/Users/User/Desktop/WO-008_PPO_TD3_DEVELOPMENT_RESULTS_20261029.md'),
    Path('C:/Users/User/Desktop/WO-010_RESULTS_REPORT_20261030.md'),
    Path('C:/Users/User/Desktop/WO-011_RESULTS_REPORT_20261030.md'),
    Path('C:/Users/User/Downloads/strategic_decision_brief_and_manuscript_blueprint.md'),
    Path('C:/Users/User/Downloads/wo_010_diagnostic_and_experimental_rescue_prompt.md'),
    Path('C:/Users/User/Downloads/wo_011_completion_and_hybrid_rescue_prompt.md'),
    ROOT/'revision_roadmap/14_ANALYSIS_CHAT_CONTINUITY_HANDOFF_20261029.md',
    ROOT/'revision_roadmap/15_NEW_ANALYSIS_CHAT_STARTER_20261029.md',
    ROOT/'outputs/analysis_regime_review_20261030/REGIME_COMPARISON.md']

def snapshot():
    OUT.mkdir(parents=True,exist_ok=True);dest=OUT/'context';dest.mkdir(exist_ok=True)
    inventory=[]
    for p in CONTEXTS:
        if not p.exists():raise FileNotFoundError('Required context missing: '+str(p))
        content=p.read_text(encoding='utf-8-sig')
        target=dest/p.name
        if target.exists() and sha(target)!=sha(p):raise ValueError('Context copy changed; preserve and reconcile')
        if not target.exists():shutil.copy2(p,target)
        inventory.append(dict(source=str(p),snapshot=target.relative_to(ROOT).as_posix(),sha256=sha(p),characters=len(content)))
    save(OUT/'CONTEXT_INVENTORY.json',inventory)
    if not (OUT/'PROTECTED_BASELINE.json').exists():
        # These historical lists include the immutable core/results. They do
        # not include the legitimately mutable appendix sequence or phase2.
        protected=read(ROOT/'outputs/diagnostic_rescue_20261029/PROTECTED_HASH_BASELINE.json')
        protected.update(read(ROOT/'outputs/diagnostic_rescue_20261029/results_handoff_20261030/SOURCE_HASHES.json'))
        protected.update(read(ROOT/'outputs/diagnostic_rescue_20261029/wo011_results_handoff_20261030/SOURCE_HASHES.json'))
        for directory in ('experiments/final_study_20261028','experiments/diagnostic_rescue_20261029/wo011'):
            for p in (ROOT/directory).rglob('*.py'):protected[p.relative_to(ROOT).as_posix()]=sha(p)
        immutable(OUT/'PROTECTED_BASELINE.json',protected)
    protected_check()

def prepare():
    snapshot()
    from .qualification import qualify
    if not (OUT/'qualification/RESULT.json').exists():qualify()
    qualification=read(OUT/'qualification/RESULT.json')
    if not qualification['passed']:raise RuntimeError('Qualification did not pass')
    for n,h in qualification['source_code'].items():
        if sha(CODE/n)!=h:raise ValueError('Code changed since exact qualification: '+n)
    if not read(OUT/'qualification/LAUNCHER_CONTROL_CHECK.json')['passed']:
        raise ValueError('Launcher control check not complete')
    # Use only synthetic capacity/safety, never financial performance, to
    # choose whether the already qualified SAC mixed pool is suitable.
    mixed=qualification['benchmark']['passed']
    # At the measured39CUDA/85CPU cycles/s, one CUDA pair and two
    # whole pairs per CPU slot balance the fixed500k workload. Never use
    # financial results to order or assign pairs.
    devices={str(s):('cuda:0' if s==11 or not mixed else 'cpu') for s in SEEDS}
    scientific=Config().dictionary()
    design=dict(schema='WO012/v1',arms=list(ARMS),seeds=list(SEEDS),fresh_jobs=10,
        per_job=scientific,backend_map=devices,slots=['cuda:0','cpu','cpu'] if mixed else ['cuda:0'],
        backend_selection_reason='Qualified simultaneous pool' if mixed else 'Final simultaneous fixture hitRAMguard;authorized originalCUDA-only fallback',
        pair_order=list(SEEDS),within_pair_order=list(ARMS),policy_members=list(POINTS),
        X_mask_indices=list(MASK),observation_mask_indices=[17+i for i in MASK],
        mask_feature_names=['market_mean21','vix','credit','term'],mask_value='standardized training-center zero',
        z='original frozen through2019 standardized filtered probability;coordinate45;BX_Mzero',
        HMM='original17inputs retained;no refit or tempering',initialization='fresh original neutral initialization/named streams',
        learning=dict(actor_lr=.0003,critic_lr=.0003,alpha_lr=.00003,initial_alpha=.001,target_entropy=-20,
            gamma=.99,tau=.005,hidden=[128,128],batch_size=256,capacity=105000,warmup=5000,cycles=50000,
            reward='sum daily(log1p(net_return)-2.5*net_return**2)',weight_decay=0.,precision='deterministic float32,noAMP/TF32/fused/foreach'),
        evaluation=dict(start='2020-01-01',end='2026-06-30',fee=.001,no_band=True,opening='cash',
            policy='own-account effective-target ensemble33k/41k/50k',only_one_policy=True),
        inference=dict(reps=10000,length=13,modes=['time_only','joint','seed_only'],stream_seed=8118,
            estimand='mean paired individual Sharpe difference',minimum_pairs_for_inference=2),
        default_total_budget_seconds=10800,reporting_reserve_seconds=1200,charge_prelaunch_preparation=True,
        qualification_sha256=sha(OUT/'qualification/RESULT.json'),new_matched_placebo='NOT RUN',optional_fee_grid='NOT RUN',
        retrospective_mask_selection=True,financial_holdout='same already-inspected history',
        earlier_documents='context,not authority for new experiments')
    immutable(OUT/'DESIGN.json',design)
    inputs={}
    for p in [OUT/'DESIGN.json',OUT/'qualification/RESULT.json',OUT/'qualification/LAUNCHER_CONTROL_CHECK.json',OUT/'PROTECTED_BASELINE.json',
              OLD/'RUNTIME_SEAL.json',OLD/'FINAL_PROTOCOL.json',OLD/'PHASE1_RELEASE.json',OLD/'PHASE2_REGISTRY.json',
              ROOT/'outputs/diagnostic_rescue_20261029/cache/MANIFEST.json']+list((OUT/'context').glob('*')):
        inputs[p.relative_to(ROOT).as_posix()]=sha(p)
    # Full preparation wall time is charged, including qualification/failures.
    # It is deducted at the future StageB start, so waiting for the user or the
    # mandatory appendix neither consumes nor resets StageB's remaining clock.
    begun=dt.datetime.fromisoformat((OUT/'PREPARATION_STARTED_UTC.txt').read_text().strip().replace('Z','+00:00')).timestamp()
    accounting=dict(preparation_start_utc=dt.datetime.fromtimestamp(begun,dt.timezone.utc).isoformat(),
                    preparation_finish_utc=utc(),charged_seconds=time.time()-begun,
                    includes='all elapsed implementation,qualification,failures and preparation review',
                    prelaunch_wait_and_stageA_excluded=True)
    immutable(OUT/'PREPARATION_ACCOUNTING.json',accounting)
    inputs[(OUT/'PREPARATION_ACCOUNTING.json').relative_to(ROOT).as_posix()]=sha(OUT/'PREPARATION_ACCOUNTING.json')
    release=dict(schema='WO012_RELEASE/v1',code={p.relative_to(ROOT).as_posix():sha(p) for p in CODE.glob('*.py')},inputs=inputs,
                 parent_runtime_sha256=sha(OLD/'RUNTIME_SEAL.json'),substantive_training_launched=False)
    immutable(OUT/'RELEASE.json',release)
    from .campaign import dry_run
    result=dry_run();save(OUT/'DRY_RUN.json',result)
    print(__import__('json').dumps(dict(prepared=True,release=sha(OUT/'RELEASE.json'),preparation_seconds_charged=accounting['charged_seconds'],
        stageB_wall_remaining_at_future_start=max(0,10800-accounting['charged_seconds']),substantive_jobs_launched=0),indent=2))
