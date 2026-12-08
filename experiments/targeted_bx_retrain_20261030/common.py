import dataclasses
import os
from pathlib import Path
import signal
import time
from experiments.rl_calibration_20261026.common import (
    sha, read, save, clean, object_hash, append, utc, QueueLock, atomic_bytes, csv_save)
from experiments.final_study_20261028.common import Config as OriginalConfig

ROOT = Path(__file__).resolve().parents[2]
CODE = Path(__file__).parent
OUT = ROOT / 'outputs/targeted_bx_retrain_20261030'
OLD = ROOT / 'outputs/final_study_20261028'
PRE = ROOT / 'outputs/final_pre_campaign_20261027'
SEEDS = (11, 23, 47, 59, 71)
ARMS = ('BX_M', 'BXz_M')
POINTS = (33000, 41000, 50000)
MASK = (1, 14, 15, 16)
STOP = False
DEADLINE = None

class Stop(Exception): pass
class BudgetStop(Stop): pass

def check(deadline=None):
    if STOP or (OUT/'STOP_REQUEST.json').exists():
        raise Stop('WO012 graceful stop requested')
    end = DEADLINE if deadline is None else deadline
    if end is not None and time.time() >= end:
        raise BudgetStop('Persisted Stage B boundary reached; clock is never reset')

def handler():
    global STOP
    STOP = False
    def request(*_):
        global STOP
        STOP = True
        print('WO012 stop requested. Wait for safe checkpoints and the terminal prompt.', flush=True)
    signal.signal(signal.SIGINT, request)

def immutable(path, value):
    if path.exists():
        if read(path) != clean(value): raise ValueError('Immutable identity differs: '+str(path))
    else: save(path, value)

@dataclasses.dataclass(frozen=True)
class Config(OriginalConfig):
    phase: str = 'WO012_targeted_masked_R0'
    checkpoint_counts: tuple = (0,) + POINTS
    def __post_init__(self):
        # A separate explicitly qualified production configuration. Never set
        # engineering=True to defeat WO009's original CUDA-only check.
        if self.engineering: raise ValueError('WO012 production never uses the engineering bypass')
        if self.device not in ('cpu', 'cuda:0'): raise ValueError('Undeclared backend')
        values = dataclasses.asdict(self)
        values['device'] = 'cuda:0'
        OriginalConfig(**values)  # retain every original scientific predicate
        if self.algorithm != 'SAC' or self.recipe != 'R0_GPU':
            raise ValueError('Only the original unregularized R0 SAC is authorized')

def jobs():
    return [dict(job_id=f'SAC_M__s{s}__{a}', seed=s, arm=a, algorithm='SAC')
            for s in SEEDS for a in ARMS]

def folder(j): return OUT/'jobs'/j['job_id']
def eval_folder(j): return folder(j)/'evaluation/33000_41000_50000_fee0.001'

def backend(seed):
    return read(OUT/'DESIGN.json')['backend_map'][str(seed)]

def stage_budget(path, charged_seconds, now=None):
    if path.exists(): return read(path)
    start = time.time() if now is None else now
    remaining = max(0., 10800. - charged_seconds)
    b = dict(stage='B', start_epoch=start, start_utc=utc(), total_budget_seconds=10800,
             preparation_seconds_charged=charged_seconds, deadline_epoch=start+remaining,
             training_deadline_epoch=start+max(0., remaining-1200),
             reporting_reserve_seconds=1200, downtime_counts=True, reset_permitted=False)
    save(path,b)
    return b

def verify():
    from experiments.final_study_20261028.release import verify_inputs
    verify_inputs()
    r=read(OUT/'RELEASE.json')
    actual={p.relative_to(ROOT).as_posix():sha(p) for p in CODE.glob('*.py')}
    if actual != r['code']: raise ValueError('WO012 code differs from its tested release')
    for n,h in r['inputs'].items():
        if sha(ROOT/n) != h: raise ValueError('WO012 input changed: '+n)
    if not read(OUT/'qualification/RESULT.json')['passed']:
        raise ValueError('Exact original-R0 masked-input qualification has not passed')
    return r

def protected_check():
    baseline=read(OUT/'PROTECTED_BASELINE.json')
    bad=[n for n,h in baseline.items() if sha(ROOT/n)!=h]
    if bad: raise ValueError('Protected historical content changed: '+str(bad[:5]))
    return len(baseline)
