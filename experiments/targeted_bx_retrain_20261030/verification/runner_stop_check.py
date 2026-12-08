"""Actual SIGINT through the new production loop, synthetic accounts only."""
from pathlib import Path
import signal
import sys
from unittest.mock import patch
sys.path.append('C:/Users/User/AppData/Roaming/Python/Python312/site-packages')
import torch
from experiments.targeted_bx_retrain_20261030 import common as c,training as t
from experiments.targeted_bx_retrain_20261030.qualification import synthetic
from experiments.final_study_20261028.storage import restore
from experiments.final_study_20261028.algorithms import Learner
from experiments.targeted_bx_retrain_20261030.data import identity

def run():
    root=c.OUT/'qualification/actual_runner_stop'/__import__('uuid').uuid4().hex
    root.mkdir(parents=True)
    results=[]
    class Panel:
        signature='synthetic-only-WO012-SIGINT'
        def environment(self,arm,seed,chunk):return synthetic(arm='BXz' if arm=='BXz_M' else 'BX')
    panel=Panel()
    for device in ('cpu','cuda:0'):
        base=root/device.replace(':','_');base.mkdir()
        j=dict(job_id='synthetic_stop',algorithm='SAC',seed=11,arm='BXz_M')
        calls=[0];original=t.train_operation
        def stopping(*a,**kw):
            result=original(*a,**kw);calls[0]+=1
            if calls[0]==5010:signal.raise_signal(signal.SIGINT)
            return result
        c.handler();c.DEADLINE=None
        with patch.object(c,'OUT',base),patch.object(t,'train_operation',stopping):
            try:t.train(j,panel,device)
            except c.Stop:pass
            else:raise AssertionError('Actual SIGINT did not stop the new runner')
            dest=c.folder(j);status=c.read(dest/'JOB_STATUS.json')
            assert status['status']=='PAUSED' and status['cycles']==10 and status['transitions']==5010
            assert not (dest/'FAILED.json').exists()
            learner=Learner(11,c.Config(device=device));env=panel.environment(j['arm'],j['seed'],52)
            obs,loop=restore(dest,identity(j,learner.c,panel),learner,env)
            assert learner.cycles==10 and learner.optimizer_steps==30 and loop['transitions']==5010
            import numpy as np
            np.testing.assert_array_equal(obs,env.obs())
            physical=c.read(dest/'WORK.json')['sessions'][0]
            assert physical['transitions']==5010 and physical['optimizer_steps']==30
            results.append(dict(device=device,actual_SIGINT=True,restored=True,synthetic_transitions=5010,synthetic_optimizer_steps=30))
            del learner,env
        c.STOP=False
    result=dict(passed=True,checks=results,real_training_updates=0,real_actor_financial_rollouts=0,fixture_root=str(root))
    c.save(c.OUT/'qualification/ACTUAL_RUNNER_SIGINT_CHECK.json',result)
    print(result)

if __name__=='__main__':run()
