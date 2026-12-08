"""Read-only preservation verification and package inventory."""
from .common import *
def run():
 before=read(OUT/'SOURCE_HASHES_BEFORE.json');mismatch=[p for p,h in before.items() if not (ROOT/p).exists() or sha(ROOT/p)!=h];assert not mismatch,mismatch
 manifest=read(OUT/'WO005_MANIFEST.json');data_mismatch=[p for p,h in manifest['inherited_data'].items() if sha(OLD/'data/C2004'/p)!=h];model_mismatch=[p for p,h in manifest['inherited_models'].items() if sha(OLD/'hmm'/p/'model.npz')!=h];assert not data_mismatch and not model_mismatch
 save(OUT/'PRESERVATION_CHECK.json',{'passed':True,'protected_files':len(before),'protected_mismatches':mismatch,'inherited_data_mismatches':data_mismatch,'inherited_model_mismatches':model_mismatch,'final_code_hashes':code_hashes(),'manifest_sha256':sha(OUT/'WO005_MANIFEST.json'),'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
 hashes={str(p.relative_to(OUT)).replace('\\','/'):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='PACKAGE_INVENTORY.json'};save(OUT/'PACKAGE_INVENTORY.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'hashes':hashes,'file_count':len(hashes)});print('Preserved',len(before),'files; inventoried',len(hashes),'new evidence files')
