"""Immutable scientific definitions, separate from mutable progress."""
from .common import *
from experiments.final_pre_campaign_20261027.inference import PLACEBO_LENGTHS

FEES=(0.,.0005,.001,.0025,.005)

def jobs(phase=1):
    result=[]
    for algorithm in (('SAC',) if phase==1 else ('PPO','TD3')):
        for seed in (SAC_SEEDS if phase==1 else APPENDIX_SEEDS):
            for arm in (ARMS+('Bp','BXp') if phase==1 else ARMS):
                result.append(dict(job_id=f'{algorithm}__s{seed}__{arm}',algorithm=algorithm,seed=seed,arm=arm,
                    placebo_length=PLACEBO_LENGTHS[seed] if arm.endswith('p') else None))
    return result

def policy_cases(job):
    cases=[(f,None) for f in FEES] if job['algorithm']=='SAC' and job['arm'] in ARMS else [(.001,None)]
    if job['algorithm']=='SAC' and job['arm'] in ARMS:cases.append((.001,.02))
    return [dict(case_id=f'fee{fee}_band{band}',fee=fee,band=band) for fee,band in cases]

def references():
    rows=[]
    for fee in FEES:
        for variant in ('C0','C1','Cmean','fully_invested_C0','restricted_C0','equal_weight'):
            for mix in ((.10,.25,.50) if variant in ('C1','Cmean') and fee==.001 else (.25,)):
                rows.append(dict(path_id=f'{variant}_fee{fee}_mix{mix}',kind='benchmark',variant=variant,fee=fee,mixture=mix))
    return rows+[dict(path_id=name,kind='published',series=col) for name,col in [('market','market_total_return'),('RF','risk_free_return')]]

def paths(phase=1):
    result=[dict(path_id=j['job_id']+'/'+c['case_id'],kind='policy',job_id=j['job_id'],**c) for j in jobs(phase) for c in policy_cases(j)]
    return result+references() if phase==1 else result

def check_arithmetic():
    assert len(jobs(1))==60 and len(jobs(2))==40
    assert len(paths(1))==296 and len(paths(2))==40 and len(references())==36
    assert len({x['path_id'] for x in paths(1)+paths(2)})==336
    assert all('archive' not in x['path_id'] for x in paths(1))
    return dict(phase1_jobs=60,full_jobs=100,phase1_paths=296,full_paths=336,archive_evaluations=0)

def path_folder(root,item):
    if item['kind']=='policy':return root/'jobs'/item['job_id']/'evaluation'/item['case_id']
    return root/('benchmarks' if item['kind']=='benchmark' else 'published')/item['path_id']
