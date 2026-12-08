"""Verify and deliver the post-run report and saved-evidence archive."""
import argparse
from pathlib import Path
import shutil
import zipfile
from experiments.diagnostic_rescue_20261029.common import ROOT,OUT,CODE,read,save,sha,utc,verify_release
from .report import DEST

def build(desktop=False):
    release=verify_release();verification=read(DEST/'VERIFICATION.json')
    if not verification['passed']:raise ValueError('Readback did not pass')
    for name,h in read(DEST/'SOURCE_HASHES.json').items():
        if sha(ROOT/name)!=h:raise ValueError('Run artifact changed during reporting: '+name)
    for p in Path(__file__).parent.glob('*.py'):compile(p.read_text(encoding='utf8'),str(p),'exec')
    report=DEST/'WO-010_RESULTS_REPORT_20261030.md';text=report.read_text(encoding='utf8')
    assert '15/24' in text and '120/192' in text and '0.578565' in text and '0.129096' in text
    assert not (OUT/'PROMOTION.json').exists() and not (OUT/'FINAL_POLICY.json').exists()
    assert not list((OUT/'jobs').glob('*/FAILED.json'))
    files={}
    for p in DEST.iterdir():
        if p.is_file() and p.suffix in ('.md','.csv','.json','.png','.pdf') and p.name not in ('DELIVERY.json','ARCHIVE_MANIFEST.json'):files[p.name]=p
    for p in OUT.iterdir():
        if p.is_file() and p.suffix in ('.md','.csv','.json','.jsonl','.png','.pdf','.log'):
            files['prior_and_run_records/'+p.name]=p
    # All newly evaluated financial accounts, exactly as saved by the user run.
    for p in (OUT/'jobs').glob('*/evaluation/*/*'):
        if p.is_file() and p.name in ('daily_path.parquet','decisions.parquet','weekly.csv','METRICS.json','COMPLETE.json'):
            files['canonical_run/'+p.relative_to(OUT).as_posix()]=p
    for p in (OUT/'jobs').glob('*/*'):
        if p.is_file() and p.suffix in ('.json','.jsonl','.log'):files['canonical_run/'+p.relative_to(OUT).as_posix()]=p
    for folder in ('benchmark','qualification'):
        for p in (OUT/folder).glob('*'):
            if p.is_file() and p.suffix in ('.json','.log'):files['prior_and_run_records/'+p.relative_to(OUT).as_posix()]=p
    for name in release['code']:files['source/'+name]=ROOT/name
    for p in Path(__file__).parent.glob('*.py'):files['source/'+p.relative_to(ROOT).as_posix()]=p
    manifest=dict(files={name:sha(p) for name,p in files.items()},raw_new_financial_paths=120,
        actor_and_full_replay_binaries_included=False,stage1_raw_paths_included=False,
        source_root=str(ROOT),canonical_new_run=str(OUT/'jobs'),report_source=sha(Path(__file__).parent/'report.py'),
        note='All candidate daily paths are unchanged originals. Missing training/seed/cost/placebo results are absent, not imputed.',utc=utc())
    save(DEST/'ARCHIVE_MANIFEST.json',manifest);files['ARCHIVE_MANIFEST.json']=DEST/'ARCHIVE_MANIFEST.json'
    archive=DEST/'WO-010_RESULTS_AND_EVIDENCE_20261030.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,p in sorted(files.items()):z.write(p,name)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('Zip CRC failure')
    result=dict(report=str(report),report_sha256=sha(report),report_words=len(text.split()),archive=str(archive),archive_sha256=sha(archive),
        archive_bytes=archive.stat().st_size,archive_entries=len(files),crc_passed=True,source_hashes_rechecked=True,utc=utc())
    if desktop:
        desk=Path('C:/Users/User/Desktop');folder=desk/'WO-010_Results_20261030';folder.mkdir(exist_ok=True)
        # Supporting tables/figures alongside the report; complete raw paths
        # and source evidence are available in the zip and canonical project.
        count=0
        for name,p in files.items():
            if name.startswith(('canonical_run/','source/')):continue
            target=folder/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
            if sha(target)!=sha(p):raise ValueError('Desktop evidence copy mismatch')
            count+=1
        for p in (report,archive):
            target=desk/p.name;shutil.copy2(p,target)
            if sha(target)!=sha(p):raise ValueError('Desktop deliverable mismatch')
        result.update(desktop_report=str(desk/report.name),desktop_archive=str(desk/archive.name),desktop_folder=str(folder),desktop_supporting_files_verified=count)
    save(DEST/'DELIVERY.json',result);print(__import__('json').dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--desktop',action='store_true');a=p.parse_args();build(a.desktop)
