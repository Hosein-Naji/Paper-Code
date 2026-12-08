import argparse
import json
from pathlib import Path
import sys

def main():
    # The sandbox account has a different profile; append the qualified user
    # site without shadowing the standard library (in particular asyncio).
    site=Path('C:/Users/User/AppData/Roaming/Python/Python312/site-packages')
    if site.is_dir() and str(site) not in sys.path:sys.path.append(str(site))
    p=argparse.ArgumentParser(description='WO012: final original PPO/TD3 appendix, handoff barrier, then one fixed masked SAC pair.')
    sub=p.add_subparsers(dest='command')
    for name in ('prepare','qualify','dry-run','status','verify-stop','run','resume','report'):sub.add_parser(name)
    w=sub.add_parser('worker');w.add_argument('--seed',type=int,required=True);w.add_argument('--device',required=True);w.add_argument('--deadline',type=float,required=True)
    q=sub.add_parser('fixture');q.add_argument('--kind',choices=('full','prefix','suffix'),required=True);q.add_argument('--device',required=True)
    b=sub.add_parser('bench-child');b.add_argument('--label',required=True);b.add_argument('--device',required=True)
    a=p.parse_args()
    if not a.command:p.print_help();return
    import torch  # must precede NumPy/pandas on the qualified Windows runtime
    torch.set_num_threads(1)
    if a.command=='prepare':
        from .prepare import prepare
        prepare();return
    if a.command=='qualify':
        from .qualification import qualify
        qualify();return
    if a.command in ('fixture','bench-child'):
        from .qualification import fixture,bench_child
        if a.command=='fixture':fixture(a.kind,a.device)
        else:bench_child(a.label,a.device)
        return
    if a.command=='worker':
        from .training import worker
        from .common import Stop
        try:worker(a.seed,a.device,a.deadline)
        except Stop as e:print(str(e),flush=True)
        return
    from .campaign import status,verify_stop,dry_run,run,report_only
    if a.command in ('status','verify-stop','dry-run'):
        print(json.dumps({'status':status,'verify-stop':verify_stop,'dry-run':dry_run}[a.command](),indent=2));return
    if a.command=='report':report_only();return
    run(resume=a.command=='resume')

if __name__=='__main__':main()
