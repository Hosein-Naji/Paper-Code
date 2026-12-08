"""Default/help and preparation never launch the substantive queue."""
import argparse
import os
import sys
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
sys.path.append('C:/Users/User/AppData/Roaming/Python/Python312/site-packages')
p=argparse.ArgumentParser(description='WO007 bounded calibration; long queue must be explicitly user-launched')
p.add_argument('command',nargs='?',default='help',choices=['help','diagnose','tests','prepare','preflight','status','run-calibration','resume','summarize','continue-preflight','worker-preflight'])
p.add_argument('--case',choices=['density','family','policies','sensitivity','readback'])
p.add_argument('--dry-run',action='store_true')
p.add_argument('--path')
p.add_argument('--recipe',choices=['R0','R25','R30','T25'])
p.add_argument('--arm',choices=['B','Bz','BX','BXz'])
a=p.parse_args()
if a.command=='help':
    p.print_help()
elif a.command=='status':
    from .common import OUT,read
    import json
    print(json.dumps({'preparation':read(OUT/'PREPARATION_STATE.json') if (OUT/'PREPARATION_STATE.json').exists() else 'NOT PREPARED',
                      'queue':read(OUT/'calibration/QUEUE_STATUS.json') if (OUT/'calibration/QUEUE_STATUS.json').exists() else 'NOT RUN'},indent=2))
else:
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.command=='diagnose':
        if not a.case:p.error('--case is required for diagnose')
        from .diagnostics import run
        run(a.case)
    elif a.command=='tests':
        from .tests import run
        run()
    elif a.command=='prepare':
        from .prepare import prepare
        prepare()
    elif a.command=='preflight':
        from .preflight import run
        run()
    elif a.command=='continue-preflight':
        from .preflight import continuation
        continuation(a.path)
    elif a.command=='worker-preflight':
        from .preflight import worker
        worker(a.path,a.recipe,a.arm)
    elif a.command=='summarize':
        from .summarize import summarize
        print(summarize())
    elif a.command in ('run-calibration','resume'):
        from .runner import run
        run(resume=a.command=='resume',dry=a.dry_run)
