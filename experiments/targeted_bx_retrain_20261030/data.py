import copy
import numpy as np
from .common import *
from experiments.final_study_20261028.final_data import FinalPanel
from experiments.foundation_revision_20261024.contracts import FEATURES, OBS_NAMES

def check_schema():
    assert tuple(FEATURES[i] for i in MASK)==('market_mean21','vix','credit','term')
    assert tuple(17+i for i in MASK)==(18,31,32,33)
    assert OBS_NAMES[45]=='standardized_filtered_p_high' and len(OBS_NAMES)==60

class MaskedPanel(FinalPanel):
    def __init__(self,deploy=False):
        check_schema()
        super().__init__(deploy=deploy)
        original=self.signature
        self.X=self.X.copy()
        self.X[:,MASK]=0.
        self.signature=object_hash(dict(parent=original,mask_X=MASK,mask_after_standardization=True,
                                      experiment='WO012',HMM_unchanged=True))
    def environment(self,arm,seed,chunk=52):
        return super().environment({'BX_M':'BX','BXz_M':'BXz'}[arm],seed,chunk)

def map_arm(arm): return {'BX_M':'BX','BXz_M':'BXz'}[arm]

def identity(j,c,p):
    return clean(dict(schema='WO012/v1',job=j,config=c.dictionary(),panel=p.signature,
                      release=sha(OUT/'RELEASE.json'),mask_X=MASK,initialization='fresh random'))
