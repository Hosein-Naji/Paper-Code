import sys,os,pathlib,argparse
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
sys.path.append(r'C:/Users/User/AppData/Roaming/Python/Python312/site-packages')
p=argparse.ArgumentParser(description='WO004 engineering-only versioned foundation');p.add_argument('command',choices=['prepare','build-data','tests','hmm','verify','smoke','campaign']);p.add_argument('--root',default=str(pathlib.Path.cwd()));p.add_argument('--out',default=None);a=p.parse_args();root=pathlib.Path(a.root);out=pathlib.Path(a.out) if a.out else root/'outputs/foundation_revision_20261024'
if a.command=='prepare':
 from .prepare import prepare
 prepare(root,out)
elif a.command=='build-data':
 from .pipeline import build_data
 build_data(root,out)
elif a.command=='tests':
 from .tests_acceptance import run
 run(out)
elif a.command=='hmm':
 from .pipeline import run_hmm
 run_hmm(root,out)
elif a.command=='verify':
 from .verification import verify
 verify(root,out)
elif a.command=='smoke':
 from .smoke import run_smokes
 run_smokes(root,out)
else:
 from .contracts import require_final_protocol
 require_final_protocol()
