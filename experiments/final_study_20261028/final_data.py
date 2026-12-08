"""Reuse the qualified fixed fit/source/filter implementation without refitting."""
import pandas as pd
from .common import PARENT
from experiments.final_pre_campaign_20261027.final_data import FinalPanel as InheritedPanel

class FinalPanel(InheritedPanel):
    def __init__(self,deploy=False):
        super().__init__(deploy=deploy)
        if not deploy:
            self.p_high=pd.read_parquet(PARENT/'final_hmm/training_signals.parquet').p_high.to_numpy()
