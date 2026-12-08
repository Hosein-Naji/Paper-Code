"""Seal fixed candidates only after independent diagnosis; never train."""
import shutil
from .common import *
from .environment import Panel

def verify_seal():
    seal=read(OUT/'RUNTIME_SEAL.json')
    if seal['code_hashes']!=code_hashes():
        raise ValueError('Sealed code changed; preserve and diagnose before any affected work')
    if seal['manifest_sha256']!=sha(OUT/'CALIBRATION_MANIFEST.json') or seal['registry_sha256']!=sha(OUT/'CALIBRATION_REGISTRY.json'):
        raise ValueError('Manifest/registry changed')
    for name,digest in seal['sources'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Frozen source changed: '+name)
    for recipe in RECIPES:
        if seal['configs'][recipe]!=Config(recipe).dictionary():raise ValueError('Numerical config changed')
    return seal

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'RUNTIME_SEAL.json').exists():
        verify_seal();print('Existing sealed preparation verified; no training.')
        return
    required=['DENSITY_TEMPERATURE.json','ENTROPY_FAMILY.json','POLICY_PROBES.json',
              'FEATURE_USE.json','IMMEDIATE_REWARD_SENSITIVITY.json','COVERAGE_AND_REWARD_READBACK.json']
    for name in required:
        if not (OUT/'diagnostics'/name).exists():raise ValueError('Missing independent diagnosis: '+name)
    if not read(OUT/'TEST_RESULTS.json')['passed']:raise ValueError('Targeted tests required')
    panel=Panel();save(OUT/'DATA_IDENTITY_CHECKS.json',panel.verify())
    oldseal=read(OLD/'RUNTIME_SEAL.json')
    sources=dict(oldseal['sources'])
    for p in [OLD/'RUNTIME_SEAL.json',OLD/'IO_REPAIR.json',OLD/'TEACHER_EXPERT.json',
              OUT/'TEACHER_REUSE_CERTIFICATE.json']:
        sources[p.relative_to(ROOT).as_posix()]=sha(p)
    # Freeze accepted benchmark paths as source objects; no reoptimization.
    benchmark_meta=read(OLD/'pilot/benchmarks/COMPLETE.json')
    for name,digest in benchmark_meta['files'].items():
        p=OLD/'pilot/benchmarks'/name
        if sha(p)!=digest:raise ValueError('Benchmark path/hash mismatch')
        sources[p.relative_to(ROOT).as_posix()]=digest
    for bridge in read(OUT/'TEACHER_REUSE_CERTIFICATE.json')['bridges']:
        sources[bridge['path']]=bridge['sha256']
    configs={r:Config(r).dictionary() for r in RECIPES}
    manifest={'schema':SCHEMA,'date':'2026-10-26','status':'PREPARED / NOT RUN',
        'recipes':configs,'arms':ARMS,'seeds':SEEDS,'primary_checkpoint':50000,'checkpoints':CHECKPOINTS,
        'train_cutoff':'2013-12-31','validation':['2014-01-01','2018-12-31'],
        'logical_update_cap':1600000,'physical_update_cap':1600000,'aggregate_active_seconds':36000,
        'job_active_seconds':5400,'fresh_R0':True,'R0_reuse':False,
        'R0_reason':'Confirmed float32 log-Jacobian correction changes actor/critic training; all 8 references fresh.',
        'selection':'Engineering-complete recipes; arithmetic mean of all eight 50k seed/arm net Sharpes; mechanical ranking only, assess B/BX/seed regressions before analysis selection.',
        'initialization':'Matched neutral extra-input weights, paired seed streams; saved passed teacher actor weights only; new critics/optimizers/replay.',
        'density_coordinates':'dw_1...dw_12 de; numerical stable latent Jacobian; same returned action mapping',
        'known_teacher_tradeoff':'T25 globally feasible in numerical witnesses, but cannot preserve a fixed concentrated teacher mean while meeting target in the measured family optimization. It is a declared diagnostic tradeoff, no retention guarantee.',
        'no_extra_candidates':['T30','fixed-temperature','reward-scale','learning-rate','100k extension'],
        'no_final_fit_or_test':True,'diagnostic_sources':{name:sha(OUT/'diagnostics'/name) for name in required},
        'sources':sources,'code_hashes_before_substantive_outcomes':code_hashes()}
    save(OUT/'CALIBRATION_MANIFEST.json',manifest)
    save(OUT/'CALIBRATION_REGISTRY.json',{'schema':SCHEMA,'jobs':jobs(),'logical_update_cap':1600000,
         'fresh_jobs':32,'fresh_R0_reference_jobs':8,'challenger_jobs':24,'status':'NOT_RUN'})
    save(OUT/'REFERENCE_REUSE_DECISION.json',{'R0_reused':False,'fresh_R0_required':True,
         'reason':manifest['R0_reason'],'WO006_retained_unchanged':True,
         'teacher_parameter_reuse_only':True,'no_trained_policy_continuation_across_recipe_or_version':True})
    save(OUT/'BENCHMARK_REUSE_CERTIFICATE.json',{'passed':True,'source':str((OLD/'pilot/benchmarks').relative_to(ROOT)),
          'files':benchmark_meta['files'],'no_new_path_or_solver_run':True})
    save(OUT/'RUNTIME_SEAL.json',{'schema':SCHEMA,'code_hashes':code_hashes(),'configs':configs,'sources':sources,
         'manifest_sha256':sha(OUT/'CALIBRATION_MANIFEST.json'),'registry_sha256':sha(OUT/'CALIBRATION_REGISTRY.json')})
    save(OUT/'PREPARATION_STATE.json',{'status':'PREPARED / NOT RUN','fresh_jobs':32,'user_jobs_launched':0,
         'preflight':'PENDING','date':'2026-10-26'})
    print('Sealed 32 fresh jobs (R0/R25/R30/T25); no user queue launched.')
