import argparse
import json
import torch  # Windows c10 DLL loading must precede NumPy/pandas imports.
from .common import *
def main():
    p=argparse.ArgumentParser(description='WO011 isolated user-run completion and hybrid rescue')
    p.add_argument('command',choices=['phase-a','preflight','benchmark','run','resume','status','verify-stop','report','worker','qual-child','bench-child','prepare','deliver'])
    p.add_argument('--dry-run',action='store_true');p.add_argument('--job');p.add_argument('--device',default='cpu');p.add_argument('--deadline',type=float);p.add_argument('--desktop',action='store_true')
    a=p.parse_args()
    if a.command=='phase-a':
        from .phase_a import run
        run()
    elif a.command=='worker':
        from .training import worker
        worker(read(RUN/'dispatch'/f'{a.job}.json'),a.device,a.deadline)
    elif a.command in ('run','resume'):
        from .campaign import run,dry_run
        if a.dry_run:print(json.dumps(dry_run(),indent=2))
        else:run(a.command=='resume')
    elif a.command in ('preflight','qual-child','benchmark','bench-child'):
        from . import qualification as q
        if a.command=='preflight':q.preflight()
        elif a.command=='qual-child':q.child(a.job,a.device)
        elif a.command=='benchmark':q.benchmark()
        else:q.bench_child(a.job,a.device)
    elif a.command in ('status','verify-stop'):
        from .campaign import status
        print(json.dumps(status(a.command=='verify-stop'),indent=2))
    elif a.command=='report':
        from .reporting import report
        report()
    elif a.command=='prepare':
        from .prepare import prepare
        prepare()
    elif a.command=='deliver':
        from .prepare import deliver
        deliver(a.desktop)
if __name__=='__main__':main()
