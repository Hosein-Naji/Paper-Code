"""Package the technical handoff; no training/evaluation dispatch."""
import argparse
import re
import shutil
import zipfile
from .common import *

def build(desktop=False):
    verify_release()
    from .verification import verify_protected
    protection=verify_protected()
    release=read(OUT/'PREPARATION_RELEASE.json')
    files={}
    for p in OUT.iterdir():
        if p.is_file() and p.suffix in ('.md','.csv','.json','.png','.pdf','.ps1','.jsonl','.log'):files[p.name]=p
    for folder in ('benchmark','qualification'):
        for p in (OUT/folder).rglob('*'):
            if p.is_file() and p.suffix in ('.md','.csv','.json','.png','.pdf','.log') and 'states' not in p.parts:
                files[p.relative_to(OUT).as_posix()]=p
    for root in ('stage1a','stage1b','stage1c'):
        for p in (OUT/root).glob('*/*/COMPLETE.json'):files[p.relative_to(OUT).as_posix()]=p
    for n in release['code']:files['source/'+n]=ROOT/n
    for p in CODE.glob('*.ps1'):files['source/'+p.relative_to(ROOT).as_posix()]=p
    for p in OUT.glob('*.pending'):files['preserved_failed_pending/'+p.name]=p
    manifest=dict(files={n:sha(p) for n,p in files.items()},original_protection=protection,
        raw_path_location=str(OUT),raw_daily_paths_included=False,source_actor_and_replay_binaries_included=False,
        note='All1696 daily financial paths remain in the canonical output tree; archive includes summaries, checks, manifests and code, not the large underlying path/replay binaries.',utc=utc())
    save(OUT/'HANDOFF_MANIFEST.json',manifest);files['HANDOFF_MANIFEST.json']=OUT/'HANDOFF_MANIFEST.json'
    archive=OUT/'WO-010_DIAGNOSTIC_AND_LAUNCH_PACKAGE_20261030.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n,p in sorted(files.items()):z.write(p,n)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('Handoff archive CRC failed')
    result=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),entries=len(files),crc_passed=True,utc=utc())
    if desktop:
        desk=Path('C:/Users/User/Desktop');folder=desk/'WO-010_Diagnostic_Handoff_20261030';folder.mkdir(exist_ok=True)
        for n,p in files.items():
            target=folder/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
            if sha(p)!=sha(target):raise ValueError('Desktop copy differs: '+n)
        shutil.copy2(archive,desk/archive.name)
        if sha(desk/archive.name)!=sha(archive):raise ValueError('Desktop archive differs')
        for name in ('WO-010_PREPARATION_REPORT_20261030.md','WO-010_RESCUE_RESULTS_REPORT.md'):
            content=(OUT/name).read_text(encoding='utf8')
            content=re.sub(r'\]\((?!https?://)([^)]+)\)',lambda m:'](WO-010_Diagnostic_Handoff_20261030/'+m.group(1)+')',content)
            (desk/name).write_text(content,encoding='utf8')
        result.update(desktop_report=str(desk/'WO-010_PREPARATION_REPORT_20261030.md'),desktop_results=str(desk/'WO-010_RESCUE_RESULTS_REPORT.md'),
            desktop_archive=str(desk/archive.name),desktop_files_verified=len(files),desktop_root_report_links='rewritten to companion directory; companion copies preserve canonical bytes')
    save(OUT/'DELIVERY_VERIFIED.json',result);print(__import__('json').dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--desktop',action='store_true');a=p.parse_args();build(a.desktop)
