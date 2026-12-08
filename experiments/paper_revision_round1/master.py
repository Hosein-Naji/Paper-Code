"""Serial, resumable 15-job revision matrix; never shortens full job budgets."""
from __future__ import annotations
import argparse, subprocess, sys
from datetime import datetime, timezone
from .core import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--export-desktop',action='store_true');a=p.parse_args()
    if not a.run:raise SystemExit('--run is required')
    for path in ('R0_reuse_gate.json','smoke/technical_smoke.json'):
        check=json.loads((OUT/path).read_text(encoding='utf-8'))
        if not (check.get('passed') or check.get('status')=='PASS'):raise RuntimeError('training gate not passed: '+path)
    state=dict(identity='paper_revision_round1_20261002_v1',status='RUNNING',started_utc=datetime.now(timezone.utc).isoformat(),safe_workers=1,registered_new_jobs=15,updates_per_job=100000,completed=[])
    write_json(OUT/'master_state.json',state)
    try:
        for seed in SEEDS:
            for cell in ('R1','RX0','RX1'):
                command=[sys.executable,'-m','experiments.paper_revision_round1.training','--cell',cell,'--seed',str(seed)]
                print('RUN',command,flush=True);subprocess.run(command,cwd=ROOT,check=True)
                state['completed'].append(f'{cell}__seed{seed}');write_json(OUT/'master_state.json',state)
        subprocess.run([sys.executable,'-m','experiments.paper_revision_round1.evaluation','--corrected'],cwd=ROOT,check=True)
        subprocess.run([sys.executable,'-m','experiments.paper_revision_round1.authority','--phase','final_integrity'],cwd=ROOT,check=True)
        state.update(status='TRAINING_AND_RL_EVALUATION_COMPLETE',completed_utc=datetime.now(timezone.utc).isoformat());write_json(OUT/'master_state.json',state)
    except BaseException as e:
        state.update(status='FAILED_RESUMABLE',error=str(e));write_json(OUT/'master_state.json',state);raise
    finally:
        command=[sys.executable,'-m','experiments.paper_revision_round1.report']
        if a.export_desktop:command.append('--export-desktop')
        subprocess.run(command,cwd=ROOT,check=False)

if __name__=='__main__':main()
