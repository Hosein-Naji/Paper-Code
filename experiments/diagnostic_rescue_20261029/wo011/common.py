import datetime
import json
import os
from pathlib import Path
import signal
import time
from experiments.diagnostic_rescue_20261029.common import (
    ROOT,OUT,OLD,PRE,ARMS,SEEDS,POINTS,POLICIES,Config,read,save,csv,sha,digest,clean,utc,atomic,note,
    verify_release as verify_parent)
CODE=Path(__file__).parent
RUN=OUT/'wo011_20261030'
DESIGNS=('D1','D3','D4_CORE')
FIVE=(11,23,47,59,71)
STOP=False
class Stop(Exception):pass
class BudgetStop(Stop):pass

def handler():
    global STOP
    STOP=False
    def request(*_):
        global STOP
        STOP=True
        print('WO011 stop requested. Waiting for all workers to save; keep this terminal open.',flush=True)
    signal.signal(signal.SIGINT,request)

def check(deadline=None):
    if STOP or (RUN/'STOP_REQUEST.json').exists():raise Stop('WO011 graceful stop requested')
    if deadline is not None and time.time()>=deadline:
        global_end=read(RUN/'BUDGET.json')['deadline_epoch'] if (RUN/'BUDGET.json').exists() else deadline
        label='global campaign deadline' if deadline==global_end else 'training boundary for the reserved reporting period'
        raise BudgetStop(f'WO011 {label} reached; overall remaining seconds={max(0,global_end-time.time()):.1f}')

def verify():
    verify_parent();r=read(RUN/'RELEASE.json')
    actual={p.relative_to(ROOT).as_posix():sha(p) for p in CODE.glob('*.py')}
    if actual!=r['code']:raise ValueError('WO011 code differs from qualified release')
    for n,h in r['inputs'].items():
        if sha(ROOT/n)!=h:raise ValueError('WO011 input changed: '+n)
    return r

def folder(job):
    return RUN/'jobs'/job['job_id']

def job(design,seed,arm):return dict(job_id=f'{design}__s{seed}__{arm}',design=design,seed=int(seed),arm=arm)

def source(job):
    new=folder(job)
    if (new/'TRAINING_COMPLETE.json').exists() or (new/'LATEST.json').exists():return new
    old=OUT/'jobs'/job['job_id']
    return old if (old/'TRAINING_COMPLETE.json').exists() else new

def path(job,policy):
    name='_'.join(map(str,policy));new=folder(job)/'evaluation'/name;old=OUT/'jobs'/job['job_id']/'evaluation'/name
    return old if (old/'COMPLETE.json').exists() else new

def complete(dest):
    r=read(dest/'COMPLETE.json')
    for n,h in r['files'].items():
        if sha(dest/n)!=h:raise ValueError('Completed financial artifact differs: '+str(dest/n))
    return r

def campaign_budget(path,resume,now=None):
    if path.exists():
        if not resume:raise RuntimeError('Existing WO011 budget: use resume; deadline never resets')
        return read(path)
    start=time.time() if now is None else now
    budget=dict(start_utc=utc(),deadline_epoch=start+12600,wall_cap_seconds=12600,reserved_report_seconds=900,
        training_deadline_epoch=start+12600-900,downtime_counts=True)
    save(path,budget);return budget
