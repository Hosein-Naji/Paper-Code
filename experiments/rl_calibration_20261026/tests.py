"""Targeted repair/contract fixtures; no SAC learning or real validation rollout."""
import copy
import dataclasses
import io
import tempfile
import unittest
from unittest import mock
import numpy as np
import pandas as pd
import torch

from . import common, runner
from .common import *
from .agent import Agent, Actor, Replay, checkpoint, load_checkpoint, atomic_torch, tensor_hash
from .diagnostics import equal
from .environment import Panel
from .fixtures import SyntheticPanel
from .evaluate import evaluate

class Targeted(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel=Panel();cls.synthetic=SyntheticPanel()

    def test_exact_holdings_restore_diverse_states(self):
        env=self.panel.environment('B',11)
        for dtype in (np.float32,np.float64):
            # Dyadic float32 fixtures are genuinely valid under the unchanged
            # 1e-8 holdings contract; an arbitrary float64->float32 cast need
            # not be and must not be silently normalized by restore.
            cases=[np.r_[np.zeros(13),1.],np.r_[1.,np.zeros(13)],
                   np.r_[np.full(13,1/16),3/16],
                   np.random.default_rng(17).multinomial(65536,np.full(14,1/14))/65536]
            for holdings in cases:
                state=env.state();state['h']=holdings.astype(dtype);state['steps']=51
                env.restore(state);equal(env.state()['h'],state['h'])
                self.assertEqual(env.h.dtype,np.dtype(dtype))
                for _ in range(5):
                    previous=env.state();env.restore(previous);equal(env.state(),previous)
        for h in (np.full(14,np.nan),np.r_[-.1,np.zeros(12),1.1],np.zeros(14)):
            s=env.state();s['h']=h
            with self.assertRaises(ValueError):env.restore(s)
        state=env.state();state['h']=np.r_[np.zeros(12),.5,.5+5e-9]
        env.restore(state);equal(env.h,state['h'])

    def test_exact_restore_real_trained_and_drifted_checkpoint(self):
        root=OLD/'pilot/jobs/RANDOM__seed11__B';p=read(root/'LATEST.json')
        old=torch.load(root/p['path'],map_location='cpu',weights_only=False)
        env=self.panel.environment('B',11);env.restore(old['env']);equal(env.state(),old['env'])
        self.assertEqual(old['agent']['updates'],50000)

    def test_unique_commits_keep_old_pointer_valid_after_crash(self):
        with tempfile.TemporaryDirectory(dir=OUT) as folder:
            dest=pathlib.Path(folder);agent=type('Dummy',(),{'updates':0})()
            count=[0]
            def fake(path,*args):count[0]+=1;path.write_bytes(str(count[0]).encode())
            with mock.patch.object(runner,'checkpoint',side_effect=fake):
                for _ in range(4):runner.commit_latest(dest,{},agent,None,None,{'transitions':0},'engineering_preflight')
                old=read(dest/'LATEST.json');before=sha(dest/old['path'])
                with self.assertRaises(Interrupted):
                    runner.commit_latest(dest,{},agent,None,None,{'transitions':0},'engineering_preflight',fault='after_state')
                equal(read(dest/'LATEST.json'),old);self.assertEqual(sha(dest/old['path']),before)
                self.assertEqual(len({v['path'] for v in old['history']}),2)

    def test_checkpoint_identity_and_engineering_rejection(self):
        cfg=engineering_config();a=Agent(11,cfg);env=self.panel.environment('B',11);obs=env.reset()
        ident={'purpose':'engineering_preflight','arm':'B','config':cfg.dictionary()}
        with tempfile.TemporaryDirectory(dir=OUT) as folder:
            file=pathlib.Path(folder)/'s.pt';checkpoint(file,ident,a,env,obs,{},'engineering_preflight')
            for wrong in ({**ident,'arm':'BX'}, {**ident,'seed':23}, {**ident,'data':'wrong'}):
                with self.assertRaises(ValueError):load_checkpoint(file,wrong,a,env,'engineering_preflight')
            with self.assertRaises(ValueError):load_checkpoint(file,ident,a,env,'user_calibration')

    def test_replay_wrap_exact_and_invalid_schema(self):
        r=Replay(7,11);o=self.panel.environment('B',11).reset();a=np.r_[np.full(13,1/13),.5]
        for i in range(19):r.add(o,a,i,o,False,i%5==0,True)
        state=r.state();r2=Replay(7,23);r2.restore(state);equal(r.state(),r2.state());equal(r.sample(256),r2.sample(256))
        broken=copy.deepcopy(state);broken['size']=-1
        with self.assertRaises(ValueError):r2.restore(broken)
        broken=copy.deepcopy(state);del broken['arrays']['obs']
        with self.assertRaises(ValueError):r2.restore(broken)

    def test_aggregate_physical_quota_persists(self):
        with tempfile.TemporaryDirectory(dir=OUT) as folder:
            p=pathlib.Path(folder)/'b.json'
            b=Ledger(p,'a',seconds_limit=100,update_limit=3)
            b.before(updates=1)
            self.assertEqual(read(p)['jobs']['a']['physical_updates_upper'],3)
            # Model abrupt loss: do not close/refund the first lease.
            again=Ledger(p,'b',seconds_limit=100,update_limit=3)
            with self.assertRaises(BudgetExceeded):again.before(updates=1)
            self.assertEqual(again.updates,0);again.close('BUDGET_EXHAUSTED')

    def test_failed_reservation_cannot_advance_work(self):
        with tempfile.TemporaryDirectory(dir=OUT) as folder:
            b=Ledger(pathlib.Path(folder)/'b.json','a',seconds_limit=100,update_limit=3)
            with mock.patch.object(common,'save',side_effect=PermissionError('injected store failure')):
                with self.assertRaises(PermissionError):b.before(updates=1)
            self.assertEqual(b.updates,0)

    def test_wall_lease_avoids_per_date_fsync(self):
        with tempfile.TemporaryDirectory(dir=OUT) as folder:
            b=Ledger(pathlib.Path(folder)/'b.json','a',seconds_limit=100)
            with mock.patch.object(b,'_store',wraps=b._store) as store:
                for _ in range(100):b.wall()
                self.assertEqual(store.call_count,0)
            b.close('COMPLETE')

    def test_masked_inputs_and_active_feature_parameter_gradients(self):
        ids=np.flatnonzero(self.panel.train)[100:108];h=np.r_[np.full(13,.5/13),.5]
        from experiments.foundation_revision_20261024.contracts import observation
        for arm in ARMS:
            obs=np.stack([observation(self.panel.B[i],self.panel.X[i],self.panel.z[i],h,arm) for i in ids])
            a=Agent(11,engineering_config('R25'))
            x=torch.tensor(obs);epsilon=torch.ones((len(obs),13))*.2
            from .diagnostics import latent_sample
            action,lp,*_=latent_sample(a.actor,x,epsilon)
            loss=lp.mean()+action[:,-1].mean();loss.backward()
            g=a.actor.trunk[0].weight.grad
            self.assertTrue(a.actor.trunk[0].weight.requires_grad)
            if arm in ('BX','BXz'):self.assertGreater(float(g[:,17:34].abs().sum()),0)
            else:self.assertEqual(float(g[:,17:34].abs().sum()),0)
            if arm in ('Bz','BXz'):self.assertGreater(float(g[:,45].abs().sum()),0)
            else:self.assertEqual(float(g[:,45].abs().sum()),0)
            self.assertGreater(float(a.q1.net[0][0].weight[:,60:74].abs().sum()),0)

    def test_agent_instances_and_optimizers_are_independent(self):
        a,b=Agent(11,engineering_config()),Agent(11,engineering_config())
        equal(a.state(),b.state())
        for p,q in zip(a.actor.parameters(),b.actor.parameters()):self.assertNotEqual(p.data_ptr(),q.data_ptr())
        self.assertIsNot(a.actor_opt,b.actor_opt);self.assertIsNot(a.alpha_opt,b.alpha_opt)

    def test_synthetic_evaluation_isolation_and_real_data_preflight_guard(self):
        a=Agent(11,engineering_config());before=a.state();rng=torch.get_rng_state().clone()
        daily,weekly,m=evaluate(self.synthetic,a.actor.state_dict(),'B',purpose='engineering_preflight')
        equal(before,a.state());equal(rng,torch.get_rng_state())
        self.assertAlmostEqual(daily.net_return.iloc[0],daily.RF.iloc[0],places=14)
        self.assertLessEqual(pd.Timestamp(daily.date.max()),pd.Timestamp('2018-12-31'))
        with self.assertRaises(ValueError):evaluate(self.panel,a.actor.state_dict(),'B',purpose='engineering_preflight')

    def test_production_replay_allocation(self):
        r=Replay(105000,11)
        self.assertEqual(sum(x.nbytes for x in r.arrays.values()),57645000)

    def test_forward_transform_unchanged_density_saturation_repaired(self):
        from experiments.final_rl_bakeoff.sac_runtime import Actor as OldActor
        a,b=Actor(60,13),OldActor(60,13);z=torch.zeros((3,13));z[:,12]=torch.tensor([0.,20.,-80.])
        new,lp=a.transform(z);old,previous=b.transform(z);equal(new,old)
        self.assertGreater(float(abs(lp-previous).max()),10)
        self.assertTrue(torch.isfinite(lp).all())

def replay_plumbing():
    p=Panel();rows=[];trainB=p.B[p.train].astype(np.float32)
    trainX=p.X[p.train].astype(np.float32);trainz=p.z[p.train].astype(np.float32)
    for folder in sorted((OLD/'pilot/jobs').iterdir()):
        arm=folder.name.split('__')[-1];pointer=read(folder/'LATEST.json')
        s=torch.load(folder/pointer['path'],map_location='cpu',weights_only=False)['agent']['replay']
        ids=np.linspace(0,s['size']-1,96).astype(int)
        for field in ('obs','next_obs'):
            data=s['arrays'][field][ids]
            nearest=np.argmin(((data[:,None,:17]-trainB[None,:,:])**2).sum(2),axis=1)
            np.testing.assert_array_equal(data[:,:17],trainB[nearest])
            np.testing.assert_array_equal(data[:,17:34],trainX[nearest] if arm in ('BX','BXz') else np.zeros_like(data[:,17:34]))
            np.testing.assert_array_equal(data[:,45],trainz[nearest] if arm in ('Bz','BXz') else np.zeros(len(data),np.float32))
            np.testing.assert_allclose(data[:,46:].sum(1),1,atol=2e-7,rtol=0)
        rows.append({'job_id':folder.name,'training_replay_rows_checked':96,'obs_and_next_obs_named_inputs_exact':True})
    save(OUT/'diagnostics/FEATURE_PLUMBING_CHECKS.json',{'passed':True,'rows':rows,'no_updates':True})

def run():
    with DiagnosticBudget('targeted_tests'):
        stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Targeted))
        folder=OUT/'tests';folder.mkdir(exist_ok=True);number=len(list(folder.glob('attempt_*.json')))+1
        (folder/f'attempt_{number:02d}.log').write_text(stream.getvalue(),encoding='utf-8')
        record={'passed':result.wasSuccessful(),'tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
                'attempt':number,'SAC_updates':0,'environment_transitions':0,'real_validation_rollouts':0}
        save(folder/f'attempt_{number:02d}.json',record);save(OUT/'TEST_RESULTS.json',record)
        print(stream.getvalue())
        if not result.wasSuccessful():raise AssertionError('Targeted tests failed; stop')
        replay_plumbing()
        print('Targeted repairs and saved replay plumbing verified; no SAC updates.')
