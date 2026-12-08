"""One-time fixed-input preparation and linked sealing, never deployment."""
import shutil
import torch
from .common import *
from .registry import jobs,paths,check_arithmetic

AUTH='revision_roadmap/WO009_SCIENTIFIC_AUTHORIZATION.json'

def authority():
    auth=read(ROOT/AUTH)
    for name,digest in auth['authority_files'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Scientific authority differs: '+name)
    assert auth['parent_runtime_seal_sha256']==PARENT_SEAL and auth['fixed_HMM_sha256']==HMM_HASH
    dest=OUT/'authority';dest.mkdir(exist_ok=True)
    identities={}
    for name in [AUTH]+list(auth['authority_files']):
        src=ROOT/name;target=dest/src.name
        if target.exists():
            if sha(target)!=sha(src):raise ValueError('Authority snapshot differs')
        else:shutil.copyfile(src,target)
        identities[name]=dict(sha256=sha(src),snapshot=target.relative_to(ROOT).as_posix())
    immutable_json(dest/'IDENTITIES.json',identities);return auth

def prepare():
    OUT.mkdir(exist_ok=True);auth=authority()
    if sha(PARENT/'RUNTIME_SEAL.json')!=PARENT_SEAL:raise ValueError('Parent runtime seal differs')
    from experiments.final_pre_campaign_20261027.runner import verify_seal
    verify_seal()
    from .training_objects import export
    conventional,grouping=export()
    check_arithmetic()
    from experiments.final_pre_campaign_20261027.evaluation import old_diagnostics
    diag=[]
    for item in old_diagnostics():
        j={k:v for k,v in item.items() if k!='status'}
        src=ROOT/'outputs/rl_calibration_20261026/calibration/jobs'/f"{j['recipe']}__seed{j['seed']}__{j['arm']}"
        j['source_files']={p.relative_to(ROOT).as_posix():sha(p) for p in [src/f'actor_{k:06d}.pt' for k in j['points']]}
        j['original_single_folders']=[(src/'validation'/f'update_{k:06d}').relative_to(ROOT).as_posix() for k in j['points']]
        for folder in j['original_single_folders']:
            base=ROOT/folder;manifest=read(base/'COMPLETE.json')
            if any(sha(base/n)!=digest for n,digest in manifest['files'].items()):raise ValueError('Historical single-policy manifest is damaged')
            for file in [base/'COMPLETE.json']+[base/n for n in manifest['files']]:j['source_files'][file.relative_to(ROOT).as_posix()]=sha(file)
        diag.append(j)
    immutable_json(OUT/'DIAGNOSTICS_REGISTRY.json',diag)
    immutable_json(OUT/'PHASE1_REGISTRY.json',dict(jobs=jobs(1),paths=paths(1)))
    immutable_json(OUT/'PHASE2_REGISTRY.json',dict(jobs=jobs(2),paths=paths(2),development=[j for j in read(PARENT/'DEVELOPMENT_REGISTRY.json')['jobs'] if j['algorithm']!='SAC'],
        policies=CANDIDATES,tie_atol=1e-6,tie_order=['unregularized','single','fewer updates','lower LR'],scale=dict(development_transitions=494,final_transitions=807),
        retained_runtime=PARENT_SEAL,automatic_dispatch=False))
    proto=read(PARENT/'FINAL_PROTOCOL.json');proto.update(schema=SCHEMA,scientific_authority=auth['authority_files'],
        SAC=dict(config=Config(phase='main',checkpoint_counts=ARCHIVE_CHECKPOINTS).dictionary(),archive_checkpoints=ARCHIVE_CHECKPOINTS,
            deployed_policy_members=DEPLOYED_POLICY_MEMBERS,seeds=SAC_SEEDS,arms=ARMS+('Bp','BXp')),
        phase_counts=auth['counts'],conventional=dict(target=conventional['target'],pbar=conventional['pbar'],canonical='inputs/CONVENTIONAL.json',sha256=sha(OUT/'inputs/CONVENTIONAL.json')),
        grouping=grouping,archive_points_evaluated=False,conditional_authority='WO009_SCIENTIFIC_AUTHORIZATION.json',
        final_release='user terminal sequence: diagnostics then objective gates then Phase1 only')
    proto['inference']=dict(auth['inference'],stream_seed=8118,seed_only_length_independent=True,
        pooled_placebo='sample five whole pairs within each version; equal 50:50; common time IDs',finite_convention='SD<=1e-12 undefined; retain invalid draw per contrast')
    immutable_json(OUT/'FINAL_PROTOCOL.json',proto)
    # Preserve an initial record, but never seal live appendix status as Phase1 input.
    if not (OUT/'APPENDIX_INITIAL_RECOVERY.json').exists():
        td=PARENT/'development/jobs/TD3__R0_GPU__lr0.0003__s47__B'
        pointer=read(td/'LATEST.json')
        immutable_json(OUT/'APPENDIX_INITIAL_RECOVERY.json',dict(runtime=PARENT_SEAL,pointer=pointer,work_sha256=sha(PARENT/'development/WORK.json'),
            state_sha256=sha(td/pointer['path']),PPO_complete=8,TD3_complete=0,original_paths_preserved=True))
    source_rows=[]
    for folder in [PARENT/'sources',PARENT/'final_hmm']:
        for p in sorted(folder.rglob('*')):
            if p.is_file():source_rows.append(dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p),bytes=p.stat().st_size))
    csv_save(OUT/'inputs/SOURCE_AND_MODEL_FILES.csv',__import__('pandas').DataFrame(source_rows))
    immutable_json(OUT/'inputs/SOURCE_QUALIFICATIONS.json',dict(reconciliation=read(PARENT/'sources/RECONCILIATION.json'),
        calendar=read(PARENT/'CALENDAR.json'),acquisition=read(PARENT/'sources/ACQUISITION.json'),
        vintage='reconstructed; first-publication macro and executable NAV not certified; see inherited source artifacts',
        packages=read(PARENT/'QUALIFIED_RUNTIME.json')))
    save(OUT/'PREPARATION_STATUS.json',dict(status='UNQUALIFIED_PREPARATION',diagnostics=0,main_jobs=0,substantive_launches=0))

def code_identity():
    parent=read(PARENT/'RUNTIME_SEAL.json')['code']
    return {**parent,**{p.relative_to(ROOT).as_posix():sha(p) for p in CODE.glob('*.py')}}

def seal():
    q=read(OUT/'QUALIFICATION.json');code=code_identity()
    if not q['passed'] or q['code_hash']!=object_hash(code):raise ValueError('Qualification stale or failed')
    data=dict(read(PARENT/'RUNTIME_SEAL.json')['data'])
    for folder in (OUT/'inputs',OUT/'authority'):
        for p in folder.rglob('*'):
            if p.is_file():data[p.relative_to(ROOT).as_posix()]=sha(p)
    for name in ('FINAL_PROTOCOL.json','PHASE1_REGISTRY.json','PHASE2_REGISTRY.json','DIAGNOSTICS_REGISTRY.json','QUALIFICATION.json'):
        p=OUT/name;data[p.relative_to(ROOT).as_posix()]=sha(p)
    # Completed SAC evidence only, not mutable aggregate development summaries.
    for j in read(PARENT/'DEVELOPMENT_REGISTRY.json')['jobs']:
        if j['algorithm']!='SAC':continue
        d=PARENT/'development/jobs'/j['job_id'];meta=read(d/'COMPLETE.json')
        for p in [d/'COMPLETE.json']+[d/n for n in meta['files']]:data[p.relative_to(ROOT).as_posix()]=sha(p)
    for p in [PARENT/'RUNTIME_SEAL.json',ROOT/AUTH,
        ROOT/'revision_roadmap/reviews/WO008_SAC_ANALYSIS_EVIDENCE_20261028/INDEPENDENT_READBACK.json',
        ROOT/'revision_roadmap/reviews/WO009_LOCK_EVIDENCE_20261028/TRAINING_ONLY_CONVENTIONAL_READBACK.json']:
        data[p.relative_to(ROOT).as_posix()]=sha(p)
    for n in read(ROOT/AUTH)['authority_files']:data[n]=sha(ROOT/n)
    immutable_json(OUT/'RUNTIME_SEAL.json',dict(schema=SCHEMA,parent_runtime_seal=PARENT_SEAL,code=code,data=data,
        analysis_authority=read(OUT/'authority/IDENTITIES.json'),qualification=sha(OUT/'QUALIFICATION.json')))
    save(OUT/'PREPARATION_STATUS.json',dict(status='PREPARED_AWAITING_USER_DIAGNOSTICS',main_jobs=0,substantive_launches=0))
