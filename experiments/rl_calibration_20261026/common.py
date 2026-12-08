import copy
import dataclasses
import datetime
import hashlib
import json
import os
import pathlib
import signal
import time

from experiments.rl_development_20261024.common import atomic_bytes, atomic_replace

ROOT = pathlib.Path(__file__).resolve().parents[2]
CODE = pathlib.Path(__file__).parent
OUT = ROOT / 'outputs/rl_calibration_20261026'
OLD = ROOT / 'outputs/rl_development_20261024'
SCHEMA = 'WO007_calibration/v1'
ARMS = ('B', 'Bz', 'BX', 'BXz')
SEEDS = (11, 23)
RECIPES = {'R0': ('RANDOM', -20.), 'R25': ('RANDOM', -25.),
           'R30': ('RANDOM', -30.), 'T25': ('COMMON_TEACHER', -25.)}
CHECKPOINTS = (0, 5000, 10000, 25000, 50000)
STOP = False

class Interrupted(Exception):
    pass

class BudgetExceeded(Exception):
    pass

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def sha(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()

def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, 'tolist'):
        return clean(value.tolist())
    if isinstance(value, float) and not __import__('math').isfinite(value):
        return None
    return value

def save(path, value):
    atomic_bytes(path, json.dumps(clean(value), indent=2, allow_nan=False).encode())

def read(path):
    return json.loads(pathlib.Path(path).read_text(encoding='utf-8-sig'))

def object_hash(value):
    return hashlib.sha256(json.dumps(clean(value), sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def append(path, value):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(clean(value), allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())

def csv_save(path, frame):
    atomic_bytes(path, frame.to_csv(index=False).encode())

def install_stop_handler():
    global STOP
    STOP = False
    def handler(*_):
        global STOP
        STOP = True
        print('Stop requested; committing the current operation and resumable state.', flush=True)
    signal.signal(signal.SIGINT, handler)

def check_stop():
    if STOP:
        raise Interrupted('User requested graceful interruption')

@dataclasses.dataclass(frozen=True)
class Config:
    recipe: str = 'R0'
    gamma: float = .99
    actor_lr: float = .0003
    critic_lr: float = .0003
    alpha_lr: float = .00003
    tau: float = .005
    init_alpha: float = .001
    hidden: tuple = (128, 128)
    batch_size: int = 256
    capacity: int = 105000
    warmup: int = 5000
    max_updates: int = 50000
    chunk: int = 52
    reward_multiplier: float = 1.
    device: str = 'cpu'

    @property
    def target_entropy(self):
        return RECIPES[self.recipe][1]

    @property
    def initialization(self):
        return RECIPES[self.recipe][0]

    def dictionary(self):
        return {**clean(dataclasses.asdict(self)), 'target_entropy': self.target_entropy,
                'initialization': self.initialization}

    def __post_init__(self):
        if self.recipe not in RECIPES or self.device != 'cpu' or not 0 < self.gamma < 1:
            raise ValueError('Declared CPU calibration recipe required')
        if self.reward_multiplier != 1 or not 0 < self.max_updates <= 50000:
            raise ValueError('Reward and bounded-update contract')
        if min(self.batch_size, self.capacity, self.warmup, self.chunk) <= 0:
            raise ValueError('Positive allocation/sampling settings required')

def engineering_config(recipe='R0', updates=100):
    return dataclasses.replace(Config(recipe), capacity=2048, warmup=64, max_updates=updates)

def job_id(recipe, seed, arm):
    return f'{recipe}__seed{seed}__{arm}'

def jobs():
    return [{'job_id': job_id(r, s, a), 'recipe': r, 'seed': s, 'arm': a,
             'max_updates': 50000, 'checkpoints': list(CHECKPOINTS), 'status': 'NOT_RUN'}
            for r in RECIPES for s in SEEDS for a in ARMS]

def code_hashes():
    files = list(CODE.glob('*.py')) + list(CODE.glob('*.ps1'))
    dependencies = read(OLD / 'IO_REPAIR.json')['effective_code_hashes']
    files.extend(ROOT / p for p in dependencies)
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(files))}

class Ledger:
    """Persistent reserve-before-work accounting, with enforced physical quota.

    Normal close refunds unused leases; an abrupt exit retains conservative
    upper charges. All instances sharing one file must be serialized by lock.
    A lease is refreshed only with <=5s left, rather than fsync on every date.
    """
    def __init__(self, path, key, *, seconds_limit, job_seconds=None,
                 update_limit=None, transition_limit=None,
                 key_update_limit=None, key_transition_limit=None):
        self.path = pathlib.Path(path)
        self.key = key
        self.seconds_limit = seconds_limit
        self.job_seconds = job_seconds or seconds_limit
        self.update_limit = update_limit
        self.transition_limit = transition_limit
        self.key_update_limit = key_update_limit
        self.key_transition_limit = key_transition_limit
        self.state = read(path) if self.path.exists() else {'schema': SCHEMA, 'jobs': {}, 'sessions': []}
        self.base = copy.deepcopy(self.state['jobs'].get(key, {
            'charged_seconds': 0., 'physical_updates_upper': 0,
            'physical_transitions_upper': 0, 'logical_saved_updates': 0,
            'logical_saved_transitions': 0}))
        self.start = time.perf_counter()
        self.wall_reserved = 0.
        self.updates = self.transitions = self.update_reserved = self.transition_reserved = 0
        self.session = {'key': key, 'utc': utc(), 'status': 'ACTIVE', 'base': copy.deepcopy(self.base)}
        self.state['sessions'].append(self.session)
        self.closed = False
        self.wall(force=True)

    def _store(self):
        row = {**self.base,
               'charged_seconds': self.base['charged_seconds'] + self.wall_reserved,
               'physical_updates_upper': self.base['physical_updates_upper'] + self.update_reserved,
               'physical_transitions_upper': self.base['physical_transitions_upper'] + self.transition_reserved}
        self.state['jobs'][self.key] = row
        save(self.path, self.state)

    def wall(self, *, force=False):
        elapsed = time.perf_counter() - self.start
        if not force and elapsed + 5 < self.wall_reserved:
            return
        other = sum(r['charged_seconds'] for k, r in self.state['jobs'].items() if k != self.key)
        available = min(self.job_seconds - self.base['charged_seconds'],
                        self.seconds_limit - other - self.base['charged_seconds'])
        if elapsed + .01 >= available:
            raise BudgetExceeded('Persistent active-time ceiling; no extension')
        self.wall_reserved = min(available, max(self.wall_reserved, elapsed + 30.))
        self._store()

    def _reservation(self, count, reserved, request, field, global_limit, key_limit):
        if count + request <= reserved:
            return reserved
        existing = sum(r[field] for k, r in self.state['jobs'].items() if k != self.key)
        maximum = float('inf')
        if global_limit is not None:
            maximum = min(maximum, global_limit - existing - self.base[field])
        if key_limit is not None:
            maximum = min(maximum, key_limit - self.base[field])
        if count + request > maximum:
            raise BudgetExceeded('Persistent physical-work ceiling; no uncharged work')
        return min(maximum, max(count + request, reserved + 100))

    def before(self, *, updates=0, transitions=0):
        self.wall()
        ur = self._reservation(self.updates, self.update_reserved, updates,
                               'physical_updates_upper', self.update_limit, self.key_update_limit)
        tr = self._reservation(self.transitions, self.transition_reserved, transitions,
                               'physical_transitions_upper', self.transition_limit, self.key_transition_limit)
        if (ur, tr) != (self.update_reserved, self.transition_reserved):
            self.update_reserved, self.transition_reserved = int(ur), int(tr)
            self._store()
        self.updates += updates
        self.transitions += transitions

    def saved(self, updates, transitions):
        self.base['logical_saved_updates'] = updates
        self.base['logical_saved_transitions'] = transitions
        self._store()

    def close(self, status):
        if self.closed:
            return
        self.wall_reserved = time.perf_counter() - self.start
        self.update_reserved, self.transition_reserved = self.updates, self.transitions
        self.session.update(status=status, actual_seconds=self.wall_reserved,
                            attempted_updates=self.updates, attempted_transitions=self.transitions)
        self._store()
        self.closed = True

def user_budget(key):
    return Ledger(OUT/'calibration/BUDGET.json', key, seconds_limit=36000,
                  job_seconds=5400, update_limit=1600000)

def preflight_budget(key):
    return Ledger(OUT/'preflight/BUDGET.json', key, seconds_limit=1200,
                  update_limit=3600, transition_limit=12000,
                  key_update_limit=300, key_transition_limit=1200)

class DiagnosticBudget:
    def __init__(self, key):
        self.ledger = Ledger(OUT/'diagnostics/BUDGET.json', key, seconds_limit=1800)
    def tick(self):
        self.ledger.wall()
    def __enter__(self):
        return self
    def __exit__(self, kind, *_):
        self.ledger.close('COMPLETE' if kind is None else 'FAILED')

class QueueLock:
    def __init__(self, path):
        self.path = pathlib.Path(path)
    def __enter__(self):
        import psutil
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            old = read(self.path)
            try:
                alive = psutil.Process(old['pid']).create_time() == old['created']
            except psutil.Error:
                alive = False
            if alive:
                raise RuntimeError('Queue already running; no concurrent writer')
            append(self.path.with_suffix('.history.jsonl'), {'stale_lock': old, 'utc': utc()})
            self.path.unlink()
        self.token = {'pid': os.getpid(), 'created': psutil.Process().create_time(), 'utc': utc()}
        with self.path.open('x', encoding='utf-8') as f:
            json.dump(self.token, f)
        return self
    def __exit__(self, *_):
        try:
            if self.path.exists() and read(self.path) == self.token:
                self.path.unlink()
        except OSError as error:
            print(f'Lock cleanup deferred: {error}', flush=True)
