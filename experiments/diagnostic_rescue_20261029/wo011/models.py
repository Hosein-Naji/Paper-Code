import dataclasses
import torch
import numpy as np
from .common import *
from experiments.diagnostic_rescue_20261029.learner import Learner as OriginalLearner
from experiments.diagnostic_rescue_20261029.data import Panel as OriginalPanel,Env,placebo

class CoreLearner(OriginalLearner):
    def __init__(self,seed,c):
        super().__init__(seed,dataclasses.replace(c,design='D4'))
        self.c=c
    def extra_penalty(self,net):
        w=net.trunk[0].weight if hasattr(net,'trunk') else net.net[0][0].weight
        return .5e-4*w[:,17:34].square().sum()

def learner(seed,c):
    return CoreLearner(seed,c) if c.design=='D4_CORE' else OriginalLearner(seed,c)

class CorePanel(OriginalPanel):
    def __init__(self):
        # Original frozen z, never D4's previously gated smoothed score.
        super().__init__('legacy');self.design='D4_CORE'
        self.signature=digest(dict(parent=self.signature,design='D4_CORE',z='original_frozen_WO009',features='exact_D1',L2_X=1e-4))
    def environment(self,arm,seed,chunk=52):
        u=self.u.loc[:'2019-12-31'];f=self.f.loc[u.index]
        z=placebo(self.z,self.train,seed) if arm in ('Bp','BXp') else self.z
        return Env(u.index,u.to_numpy(),f.risk_free_return.to_numpy(),self.dates[self.train],self.B[self.train],self.X[self.train],z[self.train],
            cutoff='2019-12-31',arm={'Bp':'Bz','BXp':'BXz'}.get(arm,arm),seed=seed,training=True,chunk=chunk,design='D4')

def panel(design):return CorePanel() if design=='D4_CORE' else OriginalPanel(design)
def effective_design(design):return 'D4' if design=='D4_CORE' else design
