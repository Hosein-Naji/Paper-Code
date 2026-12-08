"""Explicit synthetic panels for evaluator/queue fixtures, never user runs."""
import numpy as np
import pandas as pd
from .common import object_hash
from .environment import SignalEnvironment
from experiments.foundation_revision_20261024.contracts import LearningConfig

class SyntheticPanel:
    synthetic=True
    def __init__(self):
        tr=pd.bdate_range('2010-01-04',periods=600)
        va=pd.bdate_range('2014-01-02',periods=22)
        calendar=tr.append(va)
        rng=np.random.default_rng(70707)
        self.u=pd.DataFrame(rng.normal(.0002,.003,(len(calendar),13)),index=calendar)
        self.f=pd.DataFrame({'risk_free_return':.0001},index=calendar)
        self.dates=calendar[calendar.weekday==4]
        self.train=np.asarray(self.dates<'2014-01-01')
        self.valid=~self.train
        self.B=rng.normal(size=(len(self.dates),17))
        self.X=rng.normal(size=(len(self.dates),17))
        self.z=np.sin(np.arange(len(self.dates))*.1)
        self.config=LearningConfig()
        self.signature=object_hash({'fixture':'synthetic/v1','seed':70707,'dates':len(calendar)})
    def environment(self,arm,seed,chunk=52):
        u=self.u.loc[:'2013-12-31'];f=self.f.loc[u.index]
        return SignalEnvironment(u.index,u.to_numpy(),f.risk_free_return.to_numpy(),
            self.dates[self.train],self.B[self.train],self.X[self.train],self.z[self.train],
            cutoff='2013-12-31',arm=arm,seed=seed,chunk=chunk,training=True,config=self.config)
