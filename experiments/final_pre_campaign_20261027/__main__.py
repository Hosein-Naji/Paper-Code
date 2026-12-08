import argparse
import json
from .common import *

def main():
    p=argparse.ArgumentParser(description='WO008 preparation and explicit user-run development; no automatic main release')
    p.add_argument('command',nargs='?',default='help',choices=['help','engineering','prepare','run-development','resume','status','report','verify-stop','main','main-status','main-report'])
    p.add_argument('--dry-run',action='store_true');p.add_argument('--case',choices=['interfaces','smoke','resume-stage','resume-child','resume-stage-deep','resume-child-deep','closure','teacher','final'])
    p.add_argument('--algorithm',choices=['SAC','PPO','TD3']);p.add_argument('--arm',choices=ARMS);p.add_argument('--device',choices=['cuda:0','cpu'],default='cuda:0')
    p.add_argument('--real-training-slice',action='store_true');p.add_argument('--cycles',type=int,default=16);p.add_argument('--freeze');p.add_argument('--resume',action='store_true')
    p.add_argument('--profile',choices=['balanced'],default='balanced');p.add_argument('--chunk-pause',type=float)
    p.add_argument('--main-phase',action='store_true')
    a=p.parse_args()
    if a.command=='help':p.print_help()
    elif a.command=='engineering':
        from .preflight import run_case
        print(json.dumps(clean(run_case(a.case,a.algorithm,a.arm,a.device,a.real_training_slice,a.cycles)),indent=2))
    elif a.command=='prepare':
        from .prepare import prepare
        prepare()
    elif a.command in ('run-development','resume'):
        from .runner import run
        run(resume=a.command=='resume',dry=a.dry_run,chunk_pause=a.chunk_pause)
    elif a.command in ('status','main-status'):
        path=OUT/('development' if a.command=='status' else 'main')/'QUEUE_STATUS.json';print(json.dumps(read(path) if path.exists() else {'status':'NOT_RUN'},indent=2))
    elif a.command=='report':
        from .reporting import development_report
        development_report()
    elif a.command=='verify-stop':
        from .prepare import verify_stop
        verify_stop(a.main_phase)
    elif a.command in ('main','main-report'):
        from .campaign import launch,main_report
        if a.command=='main-report':main_report()
        else:launch(a.freeze,resume=a.resume,dry=a.dry_run,chunk_pause=a.chunk_pause)

if __name__=='__main__':main()
