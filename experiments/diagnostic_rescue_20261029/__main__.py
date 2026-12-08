import argparse
import json
from .common import *

def main():
    p=argparse.ArgumentParser(description='WO010 exploratory rescue; training dispatch is explicit')
    p.add_argument('command',choices=['stage1','preflight','benchmark','run','resume','report','status','verify-stop','worker','bench-worker','qual-worker'])
    p.add_argument('--seconds',type=float,default=1200)
    p.add_argument('--job')
    p.add_argument('--device',default='cpu')
    p.add_argument('--deadline',type=float)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if a.command=='stage1':
        from .stage1 import run
        run(a.seconds)
    elif a.command=='preflight':
        from .qualification import preflight
        preflight()
    elif a.command=='benchmark':
        from .qualification import benchmark
        benchmark()
    elif a.command=='bench-worker':
        from .qualification import bench_worker
        bench_worker(a.device,a.seconds,a.job)
    elif a.command=='qual-worker':
        from .qualification import recovery_child
        recovery_child(a.job,a.device)
    elif a.command=='worker':
        from .training import worker
        worker(read(OUT/'dispatch'/f'{a.job}.json'),a.device,a.deadline)
    elif a.command in ('run','resume'):
        from .campaign import run,dry_run
        if a.dry_run:print(json.dumps(dry_run(),indent=2))
        else:run(a.command=='resume')
    elif a.command=='report':
        from .reporting import report
        report()
    elif a.command in ('status','verify-stop'):
        from .campaign import status
        print(json.dumps(status(verify=a.command=='verify-stop'),indent=2))

if __name__=='__main__':main()
