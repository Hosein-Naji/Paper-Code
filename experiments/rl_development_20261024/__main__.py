"""Help/default/prepare never train. Only explicit run-pilot/resume dispatch long jobs."""
import os,sys,argparse
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE';sys.path.append(r'C:/Users/User/AppData/Roaming/Python/Python312/site-packages')
p=argparse.ArgumentParser(description='WO006 user-run development; no automatic final fitting/test.');p.add_argument('command',nargs='?',default='help',choices=['help','prepare','preflight','preflight-review','tests','status','run-pilot','resume','summarize','preservation']);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
if a.command=='help':p.print_help()
elif a.command=='status':
 from .common import *
 print(json.dumps({'preparation':read(OUT/'PREPARATION_STATE.json') if (OUT/'PREPARATION_STATE.json').exists() else 'NOT PREPARED','pilot':read(OUT/'pilot/QUEUE_STATUS.json') if (OUT/'pilot/QUEUE_STATUS.json').exists() else 'NOT RUN','budget':read(OUT/'pilot/BUDGET.json') if (OUT/'pilot/BUDGET.json').exists() else 'NO ACTIVE TIME USED'},indent=2))
else:
 import torch # installed Windows runtime requires Torch before NumPy
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 if a.command=='prepare':
  from .prepare import prepare
  prepare()
 elif a.command=='preflight':
  from .preflight import run
  run()
 elif a.command=='tests':
  from .tests import run
  run()
 elif a.command=='preflight-review':
  from .verification import finalize_preflight_review
  finalize_preflight_review()
 elif a.command in ['run-pilot','resume']:
  from .runner import run_pilot
  run_pilot(resume=a.command=='resume',dry=a.dry_run)
 elif a.command=='summarize':
  from .summarize import summarize
  print(summarize())
 elif a.command=='preservation':
  from .common import *
  before=read(OUT/'SOURCE_HASHES_BEFORE.json');bad=[n for n,h in before.items() if sha(ROOT/n)!=h];save(OUT/'PRESERVATION_CHECK.json',{'passed':not bad,'protected_files':len(before),'mismatches':bad,'final_code_hashes':code_hashes(),'utc':utc()});assert not bad;print('Preserved',len(before),'files')
