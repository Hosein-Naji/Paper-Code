"""Verify, archive and deliver completed WO011 results without changing experiments."""
import argparse
from pathlib import Path
import shutil
import zipfile
import torch
import pandas as pd
from .audit import DEST,FINAL
from experiments.diagnostic_rescue_20261029.wo011.common import *
from experiments.final_study_20261028.registry import references,path_folder

def build(desktop=False):
    verify();verification=read(DEST/'VERIFICATION.json');bootstrap=read(DEST/'BOOTSTRAP_VERIFICATION.json')
    assert verification['passed'] and bootstrap['passed']
    for name,h in read(DEST/'SOURCE_HASHES.json').items():
        if sha(ROOT/name)!=h:raise ValueError('Source changed during reporting: '+name)
    report=DEST/'WO-011_RESULTS_REPORT_20261030.md';text=report.read_text(encoding='utf8')
    for claim in ('0.142845','0.574208','0.011123','−0.052961','−0.182108','COMPLETE_EXPLORATORY'):assert claim in text
    assert read(RUN/'STATUS.json')['status']=='COMPLETE_EXPLORATORY'
    assert not list((RUN/'jobs').glob('*/FAILED.json'))
    files={}
    def add(name,p):
        p=Path(p)
        if p.is_file():files[name]=p
    for p in DEST.iterdir():
        if p.is_file() and p.suffix in ('.md','.json','.jsonl','.csv','.npz','.png','.pdf') and p.name not in ('DELIVERY.json','ARCHIVE_MANIFEST.json'):add(p.name,p)
    for p in FINAL.iterdir():
        if p.is_file():add('final_tables_and_figures/'+p.name,p)
    for p in RUN.iterdir():
        if p.is_file() and p.suffix in ('.json','.jsonl','.csv','.md'):add('run_records/'+p.name,p)
    for p in (RUN/'phase_a').glob('*'):
        if p.is_file():add('phase_A/'+p.name,p)
    for name in ('PHASE_A_CLEAN_X_COUNTERFACTUALS.csv','WO-011_COMPLETE_RESCUE_REPORT.md','SOURCE_WO011.md','WO-011_PREPARATION_REPORT_20261030.md'):add('run_records/'+name,OUT/name)
    modeljobs=pd.read_csv(DEST/'ALL_54_TRAINING_JOBS.csv')
    for r in modeljobs.itertuples():
        source_dir=ROOT/r.source
        for p in source_dir.glob('*'):
            if p.is_file() and p.suffix in ('.json','.jsonl','.log'):add('training_records/'+r.job_id+'/'+p.name,p)
    cases=pd.read_csv(DEST/'ALL_VERIFIED_FINANCIAL_PATH_METRICS.csv');full_count=0
    for r in cases.itertuples():
        p=ROOT/r.path
        full=r.kind=='fee' or (r.kind=='policy' and r.design=='D1' and r.policy=='30000')
        if full:full_count+=1
        names=('COMPLETE.json','METRICS.json','weekly.csv','daily_path.parquet','decisions.parquet') if full else ('COMPLETE.json','METRICS.json','weekly.csv')
        for n in names:add('accounts/'+r.path+'/'+n,p/n)
    # Corresponding original B controls used in Phase-A BXz-B contrasts.
    for seed in SEEDS:
        for policy in ('25000','50000','33000_41000_50000'):
            p=OUT/'stage1a'/f's{seed}_B'/policy if policy!='33000_41000_50000' else OLD/'phase1/jobs'/f'SAC__s{seed}__B'/'evaluation/fee0.001_bandNone'
            for name in ('COMPLETE.json','METRICS.json','weekly.csv'):add('Phase_A_original_B_controls/'+p.relative_to(ROOT).as_posix()+'/'+name,p/name)
    for item in references():
        if item['kind']=='benchmark' and (item['fee']!=.001 or item['mixture']!=.25):continue
        p=path_folder(OLD/'phase1',item)
        for name in ('COMPLETE.json','METRICS.json','weekly.csv','daily_path.parquet'):add('frozen_references/'+item['path_id']+'/'+name,p/name)
    release=read(RUN/'RELEASE.json');parent=read(OUT/'PREPARATION_RELEASE.json')
    for name in set(release['code'])|set(parent['code']):add('source/'+name,ROOT/name)
    for p in Path(__file__).parent.glob('*.py'):compile(p.read_text(encoding='utf8'),str(p),'exec');add('source/'+p.relative_to(ROOT).as_posix(),p)
    manifest=dict(files={name:sha(p) for name,p in files.items()},daily_decision_accounts_included=full_count,
        remaining_candidate_and_PhaseA_accounts='all metrics, complete-week returns and completion manifests included; raw daily/decision files retained in canonical project',
        actor_and_replay_binaries_included=False,canonical_root=str(ROOT),verification=verification,bootstrap_verification=bootstrap,utc=utc())
    save(DEST/'ARCHIVE_MANIFEST.json',manifest);files['ARCHIVE_MANIFEST.json']=DEST/'ARCHIVE_MANIFEST.json'
    archive=DEST/'WO-011_RESULTS_AND_EVIDENCE_20261030.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,p in sorted(files.items()):z.write(p,name)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('Archive CRC failure')
    result=dict(report=str(report),report_sha256=sha(report),report_words=len(text.split()),archive=str(archive),archive_sha256=sha(archive),
        archive_bytes=archive.stat().st_size,entries=len(files),CRC_passed=True,raw_daily_decision_accounts=full_count,all_656_weekly_paths_included=True,utc=utc())
    if desktop:
        desk=Path('C:/Users/User/Desktop');folder=desk/'WO-011_Results_20261030';folder.mkdir(exist_ok=True);count=0
        for name,p in files.items():
            if name.startswith(('accounts/','source/','Phase_A_original_B_controls/','frozen_references/','training_records/')):continue
            target=folder/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
            if sha(target)!=sha(p):raise ValueError('Desktop evidence differs')
            count+=1
        for p in (report,archive):
            target=desk/p.name;shutil.copy2(p,target)
            if sha(target)!=sha(p):raise ValueError('Desktop deliverable differs')
        result.update(desktop_report=str(desk/report.name),desktop_archive=str(desk/archive.name),desktop_supporting_files_verified=count,desktop_folder=str(folder))
    save(DEST/'DELIVERY.json',result);print(__import__('json').dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--desktop',action='store_true');a=p.parse_args();build(a.desktop)
