import copy
import numpy as np
from experiments.foundation_revision_20261024.environment import SignalEnvironment as PreviousEnvironment
from experiments.rl_development_20261024.data import Panel as PreviousPanel

class SignalEnvironment(PreviousEnvironment):
    """Same forward ledger; exact-copy restore after independent validation."""
    def restore(self, state):
        h = np.asarray(state['h'])
        if h.dtype not in (np.dtype('float32'), np.dtype('float64')) or h.shape != (14,):
            raise ValueError('Stored floating holdings shape/dtype invalid')
        if not np.isfinite(h).all() or (h < 0).any() or abs(float(h.sum(dtype=np.float64))-1) > 1e-8:
            raise ValueError('Stored holdings invalid; never silently normalize')
        ptr, steps = state['ptr'], state['steps']
        if not isinstance(ptr, (int, np.integer)) or not 0 <= ptr <= self.last:
            raise ValueError('Stored date pointer invalid')
        if not isinstance(steps, (int, np.integer)) or not 0 <= steps <= self.chunk:
            raise ValueError('Stored chunk counter invalid')
        if not np.isfinite(state['wealth']) or state['wealth'] <= 0:
            raise ValueError('Stored wealth invalid')
        # Validate RNG state in temporary generators before mutating this env.
        dr, hr = np.random.default_rng(), np.random.default_rng()
        dr.bit_generator.state = copy.deepcopy(state['date_rng'])
        hr.bit_generator.state = copy.deepcopy(state['hold_rng'])
        self.ptr, self.steps = int(ptr), int(steps)
        self.h, self.wealth = h.copy(), state['wealth']
        self.date_rng.bit_generator.state = copy.deepcopy(state['date_rng'])
        self.hold_rng.bit_generator.state = copy.deepcopy(state['hold_rng'])

class Panel(PreviousPanel):
    def environment(self, arm, seed, chunk=52):
        u = self.u.loc[:'2013-12-31']
        f = self.f.loc[u.index]
        return SignalEnvironment(u.index, u.to_numpy(), f.risk_free_return.to_numpy(),
                                 self.dates[self.train], self.B[self.train], self.X[self.train],
                                 self.z[self.train], cutoff='2013-12-31', arm=arm,
                                 seed=seed, training=True, chunk=chunk, config=self.config)
