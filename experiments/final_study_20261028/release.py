"""Phase-specific technical predicates. Hashes identify; they are not signatures."""
import torch
from .common import *
from .storage import verify_complete

def require(condition,message):
    if not condition:raise ValueError(message)

def verify_inputs(runtime=True):
    seal=read(OUT/'RUNTIME_SEAL.json')
    require(sha(PARENT/'RUNTIME_SEAL.json')==PARENT_SEAL==seal['parent_runtime_seal'],'Parent seal mismatch')
    for name,digest in {**seal['code'],**seal['data']}.items():require(sha(ROOT/name)==digest,'Sealed dependency changed: '+name)
    auth=read(OUT/'authority/WO009_SCIENTIFIC_AUTHORIZATION.json')
    require(auth['status']=='SCIENTIFIC_DESIGN_APPROVED_CONDITIONAL_USER_EXECUTION','Wrong scientific authority')
    for name,digest in auth['authority_files'].items():require(sha(ROOT/name)==digest,'Wrong authority identity: '+name)
    require(sha(PARENT/'final_hmm/model.npz')==HMM_HASH,'Wrong fixed model')
    require(read(PARENT/'sources/RECONCILIATION.json')['ready'] and read(PARENT/'CALENDAR.json')['passed'],'Source/calendar blocker')
    require(read(PARENT/'final_hmm/RESULT.json')['passed'],'Fixed HMM support failed')
    q=read(OUT/'QUALIFICATION.json');require(q['passed'] and q['code_hash']==object_hash(seal['code']),'Qualification stale')
    if runtime:
        from experiments.final_pre_campaign_20261027.runner import validate_runtime
        validate_runtime(read(PARENT/'QUALIFIED_RUNTIME.json'))
    return seal

def phase_predicate(*,selected_complete,source_ok,model_ok,config_ok,qualified,diagnostics_complete,authority_ok,seal_ok):
    for value,name in [(authority_ok,'authority'),(seal_ok,'seal'),(source_ok,'source'),(model_ok,'model'),(config_ok,'configuration'),
        (selected_complete,'selected SAC development'),(qualified,'qualification'),(diagnostics_complete==48,'48 diagnostic manifests')]:
        require(value,'Phase1 gate failed: '+name)
    return True  # no appendix or performance-sign predicate exists

def selected_development():
    verified={}
    for j in read(PARENT/'DEVELOPMENT_REGISTRY.json')['jobs']:
        if j['algorithm']!='SAC':continue
        dest=PARENT/'development/jobs'/j['job_id'];verify_complete(dest);verified[j['job_id']]=sha(dest/'COMPLETE.json')
    require(len(verified)==24,'Incomplete selected SAC development grid')
    return verified

def bind_phase1():
    verify_inputs();selected=selected_development()
    from .diagnostics import verify_diagnostics
    diagnostics=verify_diagnostics(require_all=True)
    phase_predicate(selected_complete=len(selected)==24,source_ok=True,model_ok=True,config_ok=True,qualified=True,
        diagnostics_complete=len(diagnostics),authority_ok=True,seal_ok=True)
    path=OUT/'PHASE1_RELEASE.json'
    values=dict(schema='WO009_CONDITIONAL_RELEASE/v1',phase=1,
        analysis_scientific_authority=read(OUT/'authority/IDENTITIES.json'),authority_limitation='analysis authorized exact design and conditional user procedure; no fabricated signature over new code',
        execution_verification=dict(runtime_seal=sha(OUT/'RUNTIME_SEAL.json'),protocol=sha(OUT/'FINAL_PROTOCOL.json'),registry=sha(OUT/'PHASE1_REGISTRY.json'),
            qualification=sha(OUT/'QUALIFICATION.json'),development=selected,diagnostic_manifests=diagnostics),
        financial_threshold=None,auto_dispatch_appendix=False)
    if path.exists():
        old=read(path);require({k:v for k,v in old.items() if k!='bound_utc'}==clean(values),'Release differs from current identities')
        return old
    values['bound_utc']=utc();immutable_json(path,values);return read(path)

def readiness():
    verify_inputs();selected=selected_development()
    from .diagnostics import verify_diagnostics
    d=verify_diagnostics()
    return dict(status='READY_FOR_MAIN' if len(d)==48 else 'PREPARED_AWAITING_USER_DIAGNOSTICS',
        selected_SAC_jobs=len(selected),diagnostics_complete=len(d),diagnostics_required=48,main_jobs=60,core_paths=296,
        appendix_required_for_phase1=False,actor_constructions=0,policy_calls=0,substantive_jobs_launched=0)
