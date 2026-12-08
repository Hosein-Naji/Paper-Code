"""All financial execution requires an explicit user terminal subcommand."""
import argparse
import json

def main():
    p=argparse.ArgumentParser(description='WO009: Phase1 SAC first; mandatory appendix is separate. No implicit execution.')
    sub=p.add_subparsers(dest='command')
    for name in ('status','readiness','verify-stop','report','appendix-report','prepare-inputs','qualify','seal'):
        sub.add_parser(name)
    for name in ('diagnostics','phase1','resume','appendix'):
        c=sub.add_parser(name);c.add_argument('--chunk-pause',type=float,default=None,help='0..5 seconds per training chunk; default balanced .05; .5 gentler')
    a=p.parse_args()
    if not a.command:p.print_help();return
    if a.command in ('status','verify-stop'):
        from .status import status,verify_stop
        print(json.dumps(status() if a.command=='status' else verify_stop(),indent=2));return
    # Torch first on this Windows install, before any NumPy/SciPy import.
    import torch
    if a.command=='readiness':
        from .release import readiness
        print(json.dumps(readiness(),indent=2));return
    if a.command=='prepare-inputs':
        from .prepare import prepare
        prepare();return
    if a.command=='qualify':
        from .qualification import run
        run();return
    if a.command=='seal':
        from .prepare import seal
        seal();return
    if a.command in ('report','appendix-report'):
        from .common import QueueLock,OUT,install_handler
        install_handler()
        with QueueLock(OUT/'sequence/QUEUE.lock'):
            if a.command=='report':
                from .reporting import report
                report()
                from .common import read
                print(json.dumps(read(OUT/'phase1/REPORT_STATUS.json'),indent=2))
            else:
                from .appendix import report
                report()
        return
    if a.command=='appendix':
        from .appendix import run
        run(chunk_pause=a.chunk_pause);return
    from .campaign import sequence
    sequence(resume=True,diagnostics_only=a.command=='diagnostics',chunk_pause=a.chunk_pause)

if __name__=='__main__':main()
